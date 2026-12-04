"""Sorting task: pick every object out of the source bin and put it into the bin of its class.

    ./run.sh python task/sorter.py [--max-cycles 20] [--no-precheck]

Needs the running cell (launch/sim.launch.py: MoveIt, suction node, perception node).

First a scan: one detection over the whole source bin from the overview pose, every part listed with its class and
estimated mass (the detection panel shows it, parts too heavy are marked), before anything is touched.

One cycle
  1. look     overview pose -> /perception/detect; the detections become MoveIt collision objects (the first
              cycle uses the scan);
  2. choose   highest object first (tall cans are taken before the camera passes over them), skipping parts
              that were rejected or failed twice;
  3. weight   before anything is touched: mass = class density x measured volume; over the design limit
              (0.89 kg: lifting at 2 m/s^2 + 1 m/s^2 sideways, SF 2.5) the part is flagged and left in the bin;
  4. close-up the camera moves over the part (cup 0.25 m above the base frame), detects again: refined grasp point,
              yaw and height;
  5. pick     OMPL to 0.10 m above the grasp point (cup turned to the part's long side) blended into a Pilz LIN down
              until the cup presses on the top (one motion, no stop above the part), pump on (0.4 s pump-down, vacuum confirmed before lifting), 5 mm test lift:
              the wrist payload reading is the second weight check (over the limit: set down, vent, flag);
  6. carry    the part is attached to the tcp in MoveIt (collision-checked with it); lift clear of the walls (LIN),
              OMPL to above a free slot of its bin (the cup turned so the long side lies along the bin), LIN down:
              all three planned first and run as one blended motion (task/motion.py, chain);
              from the seal to the vent every trajectory is smoothed and slowed down in time until its
              peak cup acceleration stays below 97 % of 1.0 m/s^2 sideways and 2.0 m/s^2 vertical (exact:
              task/motion.py); the arm controller's state is recorded, and the commanded peak cup
              acceleration and the cup tracking error are logged as a cross-check;
  7. place    the LIN down ends with the part 8 mm above the bin floor; vent (only once the part is supported);
              the way back (LIN up, then to the overview pose) is planned before the vent and runs right after it.
The arm stops only where it has to: to take a picture, to seal, to weigh the part, to vent.
At the end every object's final Gazebo pose is checked against its true class (the steel block counts as correct when
it stayed in the source bin) -> out/sort_run.json: accuracy, per-cycle log, cycle times (sim and wall time);
with --no-precheck: out/sort_run_no_precheck.json.
"""
import argparse, json, os, sys, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, RobotState
from moveit_msgs.srv import GetStateValidity
from control_msgs.msg import JointTrajectoryControllerState
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation as Rot
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Float32, String
from std_srvs.srv import SetBool, Trigger

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "perception")]
import camera as C  # noqa: E402
import gzcli  # noqa: E402
import scene as S  # noqa: E402
from kinematics import JOINTS, SEED, fk, gripper_yaw, ik_top_down, tool_yaw  # noqa: E402
from motion import HOLD_MARGIN, MOUNT_Z, Motion  # noqa: E402

CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
OBJ = {o["name"]: o for o in CELL["objects"]}
LOOK = np.array(json.load(open(os.path.join(ROOT, "perception", "look_pose.json")))["q"])
FLOOR_Z = CELL["source_bin"]["center"][2]                                   # bin floors, world z
WALL_TOP = max(s["pos"][2] + s["size"][2] / 2 for s in CELL["statics"] if "_w" in s["name"])

LIMIT_KG = 0.89            # design study: lifting at 2 m/s^2 with 1 m/s^2 sideways, SF 2.5
ACC_H, ACC_V = 1.0, 2.0    # cup acceleration limits while a part is held (m/s^2)
DENSITY = {"box": 450, "can": 840, "bottle": 370, "fruit": 750, "steel": 7850}     # kg/m^3, per class (upper side)
SYMMETRY = {"box": np.pi, "steel": np.pi, "bottle": np.pi, "can": None, "fruit": None}
SLOTS = {c: [(sx * 0.085, sy * 0.075) for sy in (1, -1) for sx in (-1, 1)] for c in ("box", "can", "fruit")}
SLOTS["bottle"] = [(0.0, 0.075), (0.0, -0.075)]
CLOSE_Z = 0.25             # cup height (base frame) of the close-up view
PRE = 0.10                 # pre-grasp height above the top
PRESS = 0.001              # cup goes this far below the measured top (cup face 1.5 mm proud of the hull)
SAME_PART = 0.030          # detections within 30 mm are the same part


def est_shape(o):
    """(size for scene.object_collision, volume) from a detection; height = top above the bin floor."""
    L, W = o["top_size"]; h = max(o["height"], 0.01); cls = o["cls"]
    if cls == "can":
        d = (L + W) / 2
        return [d, d, h], np.pi / 4 * d * d * h
    if cls == "bottle":                         # lying cylinder: diameter = height, length = top line
        return [L, h, h], np.pi / 4 * h * h * L
    if cls == "fruit":
        return [h, h, h], np.pi / 6 * h ** 3
    return [L, W, h], L * W * h                 # box, steel


def est_mass(o):
    return DENSITY[o["cls"]] * est_shape(o)[1]


def _pose(xyz, R):
    p = Pose()
    p.position.x, p.position.y, p.position.z = map(float, xyz)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, Rot.from_matrix(R).as_quat())
    return p


class Sorter(Node):
    def __init__(self, precheck=True):
        super().__init__("sorter", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.m = Motion(self)
        self.precheck = precheck
        self.det_cli = self.create_client(Trigger, "/perception/detect")
        self.suck_cli = self.create_client(SetBool, "/suction/set")
        self.valid_cli = self.create_client(GetStateValidity, "/check_state_validity")
        self.p_status = self.create_publisher(String, "/sorter/status", 20)
        self.ctl, self.capture = [], False                   # arm controller state while a part is on the cup
        self.hold_exec = None                                # executed_peaks over the last hold (seal -> vent)
        self.create_subscription(JointTrajectoryControllerState, "/arm_controller/controller_state", self._ctl, 50)
        self.cyc = 0
        self.payload, self.suction_state = [], ""
        self.create_subscription(Float32, "/suction/payload", lambda m: self.payload.append(m.data), 20)
        self.create_subscription(String, "/suction/state", lambda m: setattr(self, "suction_state", m.data), 10)
        self.scene_ids = []                      # detection obstacles in the MoveIt scene
        self.flagged = []                        # [(xy, reason)] parts left in the source bin on purpose
        self.fails = []                          # [xy] failed attempts
        self.slot_used = {c: 0 for c in SLOTS}
        self.placed = 0
        self.log = []
        self.scanned = None                      # the scan's detections, used by the first cycle
        self.pending = []                        # executed_peaks still to work out (later())
        while self.sim_now() == 0.0:                         # wait for /clock
            rclpy.spin_once(self, timeout_sec=0.1)

    # --- helpers ------------------------------------------------------------------------------------------------
    def status(self, phase, **kw):
        """Task phase on /sorter/status (JSON), for the recorder and the video."""
        self.p_status.publish(String(data=json.dumps(dict(cycle=self.cyc, phase=phase, **kw), default=float)))

    def clean_scene(self):
        """Nothing left over in MoveIt from an earlier run or a test: no held part, no placed parts, no detections,
        no object shapes added under their Gazebo names (task/motion_test.py, task/scene.py --objects)."""
        co = CollisionObject(id="held", operation=CollisionObject.REMOVE)
        co.header.frame_id = "tcp"
        S.apply(self, attached=[AttachedCollisionObject(link_name="tcp", object=co)])
        S.apply(self, [S.remove(f"{p}_{k}") for p in ("placed", "det") for k in range(40)] + [S.remove("held")]
                + [S.remove(n) for n in OBJ])

    def sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, sim_s):
        t0, w0 = self.sim_now(), time.time()
        while self.sim_now() - t0 < sim_s:
            rclpy.spin_once(self, timeout_sec=0.02)
            if time.time() - w0 > 30 + 10 * sim_s:
                raise TimeoutError("sim time does not advance (no /clock)")

    def call(self, cli, req, timeout=60.0):
        """Service call that never waits forever: a node that stops answering ends the run (TimeoutError)."""
        if not cli.wait_for_service(timeout_sec=30):
            raise TimeoutError(f"{cli.srv_name} not available")
        f = cli.call_async(req)
        rclpy.spin_until_future_complete(self, f, timeout_sec=timeout)
        if not f.done():
            raise TimeoutError(f"{cli.srv_name} did not answer within {timeout:.0f} s")
        return f.result()

    def valid(self, q, contacts=False):
        """MoveIt state check of q (self-collision, the cell, the scene objects and the held part); with
        contacts=True: (valid, [(body 1, body 2)])."""
        rs = RobotState(is_diff=True, joint_state=JointState(name=JOINTS, position=list(map(float, q))))
        r = self.call(self.valid_cli, GetStateValidity.Request(robot_state=rs, group_name="arm_gripper"))
        return (r.valid, [(c.contact_body_1, c.contact_body_2) for c in r.contacts]) if contacts else r.valid

    def clear_around_held(self, rec):
        """The neighbours' collision shapes are approximations (a lying bottle is its bounding box): right after the
        attach they can overlap the part on the cup, and MoveIt then refuses to plan the lift (start state in
        collision). The lift is a straight line up, away from them: remove the detection shapes the held part
        overlaps (they are replaced at the next look)."""
        ok, cs = self.valid(self.m.current(), contacts=True)
        hit = sorted({b for a, b_ in cs for b in (a, b_) if b.startswith("det_") and "held" in (a, b_)})
        if hit:
            S.apply(self, [S.remove(i) for i in hit])
            self.scene_ids = [i for i in self.scene_ids if i not in hit]
            rec["cleared_neighbours"] = hit

    def ik(self, p, stage=None):
        """Tool-down IK for the cup at p (base frame) that MoveIt accepts as collision-free. The solver follows its
        seed, and a seed from a folded pose (picks close to the base) can give a folded, self-colliding solution,
        so several seeds are tried: the current joints, the standard elbow-up pose, the look pose.
        stage(q) -> rotary-stage angle for the solution (default: keep the current one)."""
        cur = self.m.current()
        for seed in (cur, SEED, LOOK):
            q = ik_top_down(p, seed=seed)
            if q is None:
                continue
            q[6] = stage(q) if stage else cur[6]
            if self.valid(q):
                return q
        return None

    def detect(self):
        self.spin_for(0.2)                                   # arm at rest
        r = self.call(self.det_cli, Trigger.Request())
        return json.loads(r.message) if r.success else []

    def suction(self, on):
        """Pump on (returns once sealed or not) / vent. From the seal until the vent a part is on the cup: every move
        is slowed to the holding limits (Motion.hold) and the arm controller's state is recorded (executed_peaks)."""
        if not on and self.m.hold is not None:
            self.hold_exec = self.later(self.ctl)
        r = self.call(self.suck_cli, SetBool.Request(data=on))
        held = bool(on and r.success)
        self.m.hold = (ACC_H, ACC_V) if held else None
        if held:
            self.ctl = []
        self.capture = held
        return r

    def read_payload(self, sim_s=0.3):
        self.payload = []
        self.spin_for(sim_s)
        return float(np.mean(self.payload)) if self.payload else 0.0

    @staticmethod
    def near(xy, items, gate=SAME_PART):
        return any(np.hypot(*(np.asarray(xy) - p)) < gate for p in items)

    def scene_detections(self, dets, skip=None):
        """Replace the detection obstacles in MoveIt with the current ones (skip: the part about to be picked)."""
        objs = [S.remove(i) for i in self.scene_ids]
        self.scene_ids = []
        for k, o in enumerate(dets):
            if o is skip:
                continue
            size, _ = est_shape(o)
            pose = [o["xyz"][0], o["xyz"][1], FLOOR_Z + size[2] / 2, o["yaw"]]
            objs.append(S.object_collision(f"det_{k}", o["cls"], size, pose))
            self.scene_ids.append(f"det_{k}")
        S.apply(self, objs)

    def remove_det(self, o, dets):
        k = dets.index(o)
        if f"det_{k}" in self.scene_ids:
            self.scene_ids.remove(f"det_{k}")
            S.apply(self, [S.remove(f"det_{k}")])

    def attach(self, o, q):
        """The held part as a collision object on the tcp link (slightly smaller than measured)."""
        size, _ = est_shape(o)
        size = [max(s - 0.008, 0.01) for s in size]
        T = fk(q)["tcp"]; T[2, 3] += MOUNT_Z
        c = np.array([o["xyz"][0], o["xyz"][1], o["xyz"][2] - est_shape(o)[0][2] / 2])
        R_obj = Rot.from_euler("z", o["yaw"]).as_matrix()
        co = S.object_collision("held", o["cls"], size, [0, 0, 0, 0])
        co.header.frame_id = "tcp"
        co.primitive_poses = [_pose(T[:3, :3].T @ (c - T[:3, 3]), T[:3, :3].T @ R_obj)]
        a = AttachedCollisionObject(link_name="tcp", object=co, touch_links=["tcp", "gripper_link"])
        return S.apply(self, attached=[a])

    def detach(self, placed=None):
        co = CollisionObject(id="held", operation=CollisionObject.REMOVE)
        co.header.frame_id = "tcp"
        S.apply(self, attached=[AttachedCollisionObject(link_name="tcp", object=co)])
        S.apply(self, [S.remove("held")] + ([placed] if placed is not None else []))  # MoveIt re-adds it to the world

    # --- acceleration check -------------------------------------------------------------------------------------
    def _ctl(self, m):
        if self.capture:
            self.ctl.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, list(m.joint_names),
                             m.reference.positions, m.reference.velocities, m.reference.accelerations,
                             m.feedback.positions, m.feedback.velocities))

    def later(self, ctl):
        """executed_peaks(ctl), worked out at the end of the run: it takes FK of thousands of controller samples, and
        the arm would stand still meanwhile. Returns a dict that is filled in then."""
        d = {}
        self.pending.append((d, ctl, self.m.current()))
        return d

    def finish_peaks(self):
        for d, ctl, q0 in self.pending:
            d.update(self.executed_peaks(ctl, q0) or dict(cmd_h=None, cmd_v=None, track_mm=None))
        self.pending = []

    def executed_peaks(self, ctl, q0=None):
        """What ran, from the arm controller's state samples ctl: the commanded peak cup acceleration (h, v) and the
        largest cup position tracking error (FK of the feedback vs the reference, mm).
        Commanded cup acceleration at a sample = second difference of the FK along the reference's own Taylor
        expansion, q(+-h) = q +- v h + a h^2 / 2 (exact up to O(h^2), no time derivative of the data: the controller
        runs on the wall clock and stamps its state with sim time, so about a third of the samples share a stamp)."""
        S = [c for c in ctl if len(c[2]) == 6 and len(c[4]) == 6 and len(c[5]) == 6]
        if len(S) < 10:
            return None
        q0 = self.m.current() if q0 is None else q0
        idx = [JOINTS.index(n) for n in S[0][1]]
        h, ch, cv, err = 0.01, 0.0, 0.0, 0.0
        for t, _, rp, rv, ra, fp, fv in S[::2]:
            q, v, a = q0.copy(), np.zeros(7), np.zeros(7)
            q[idx], v[idx], a[idx] = rp, rv, ra
            P = [fk(q + k * v * h + 0.5 * a * (k * h) ** 2)["tcp"][:3, 3] for k in (-1, 0, 1)]
            acc = (P[0] - 2 * P[1] + P[2]) / (h * h)
            ch, cv = max(ch, np.hypot(acc[0], acc[1])), max(cv, abs(acc[2]))
            qf = q0.copy(); qf[idx] = fp
            err = max(err, np.linalg.norm(fk(qf)["tcp"][:3, 3] - P[1]))
        return dict(cmd_h=round(ch, 2), cmd_v=round(cv, 2), track_mm=round(1000 * err, 1))

    def checked(self, run, rec, **info):
        """Run run() -> Result (it plans and executes) with a part on the cup: Motion slows the trajectory down until
        its peak cup acceleration is within HOLD_MARGIN of the holding limits (exact, see motion.py); what ran is
        recorded: peaks before and after slowing down, the commanded peaks and the tracking error."""
        n0, last0 = len(self.ctl), self.m.last
        r = run()
        if self.m.last is not last0:                      # something ran
            rec.setdefault("acc_checks", []).append(dict(**info, **self.m.last,
                                                         overlaps=getattr(r, "overlaps", None),
                                                         executed=self.later(self.ctl[n0:])))
        return r

    # --- the task -----------------------------------------------------------------------------------------------
    def scan(self):
        """Before anything is touched: one detection over the whole source bin from the overview pose; every part
        listed with its class and estimated mass (status 'scan': the detection panel marks the parts too heavy).
        The arm holds still for a moment so the scan can be seen; the first cycle uses these detections."""
        self.status("look")
        dets = self.detect()
        parts = [dict(cls=o["cls"], est_kg=round(est_mass(o), 2), heavy=bool(est_mass(o) > LIMIT_KG),
                      xy=np.round(o["xyz"][:2], 4).tolist()) for o in dets]
        counts = {}
        for p in parts:
            counts[p["cls"]] = counts.get(p["cls"], 0) + 1
        print(f"scan: {len(dets)} parts in the source bin: "
              + ", ".join(f"{n} {c}" for c, n in sorted(counts.items())), flush=True)
        for p in parts:
            print(f"  {p['cls']:<7} at {p['xy']}  ~{p['est_kg']:.2f} kg" + ("  too heavy: stays in the bin"
                                                                            if p["heavy"] else ""), flush=True)
        self.status("scan", n=len(dets), counts=counts, parts=parts)
        self.spin_for(1.5)
        self.scanned = dets
        return dets

    def choose(self, dets, rec_skip):
        cand = []
        for o in dets:
            xy = o["xyz"][:2]
            if self.near(xy, [p for p, _ in self.flagged]):
                continue
            if sum(np.hypot(*(np.asarray(xy) - p)) < SAME_PART for p in self.fails) >= 2:
                continue
            if self.precheck and est_mass(o) > LIMIT_KG:
                self.flagged.append((np.asarray(xy), f"vision: {o['cls']} ~{est_mass(o):.2f} kg > {LIMIT_KG} kg"))
                rec_skip.append(dict(cls=o["cls"], xy=np.round(xy, 3).tolist(), est_kg=round(est_mass(o), 2),
                                     reason="too heavy (vision estimate), not touched"))
                print(f"  flagged {o['cls']} at {np.round(xy, 3)}: estimated {est_mass(o):.2f} kg > {LIMIT_KG} kg, "
                      "left in the bin", flush=True)
                continue
            cand.append(o)
        return max(cand, key=lambda o: (o["xyz"][2], o["complete"], o["seal_ok"]), default=None)

    def cycle(self, n):
        rec = dict(cycle=n, t_sim0=self.sim_now(), t_wall0=time.time(), skipped=[])
        T = {}
        mark = lambda k: T.__setitem__(k, self.sim_now())                     # noqa: E731
        mark("start")
        self.cyc = n
        self.status("look")
        if np.abs(self.m.current() - LOOK).max() > 0.01:       # the last cycle's way back ends at the look pose
            r = self.m.joints(LOOK)
            if not r.ok:
                rec["result"] = f"look pose: {r.code}"
                return rec, False
        dets, self.scanned = (self.scanned, None) if self.scanned is not None else (self.detect(), None)
        self.scene_detections(dets)
        o = self.choose(dets, rec["skipped"])
        mark("look")
        for sk in rec["skipped"]:
            self.status("flagged", cls=sk["cls"], est_kg=sk["est_kg"], reason=sk["reason"])
        if o is None:
            rec["result"] = "nothing left to pick"
            self.status("done", result=rec["result"])
            return rec, False
        rec.update(cls_overview=o["cls"], xy_overview=np.round(o["xyz"][:2], 4).tolist())
        print(f"cycle {n}: {o['cls']} at {np.round(o['xyz'], 3)} (est. {est_mass(o):.2f} kg)", flush=True)

        self.status("closeup", cls=o["cls"], est_kg=round(est_mass(o), 3), n_det=len(dets),
                    xy=np.round(o["xyz"][:2], 4).tolist(), flagged=[np.round(p, 4).tolist() for p, _ in self.flagged])

        def fail(why, xy):
            rec["result"] = why
            self.status("result", result=why, ok=False)
            self.fails.append(np.asarray(xy))
            print(f"  failed: {why}", flush=True)
            return rec, True

        # close-up
        q = C.closeup(o["xyz"][:2], CLOSE_Z, LOOK)
        if q is None or not self.m.joints(q).ok:
            return fail("close-up pose not reachable", o["xyz"][:2])
        dets2 = self.detect()
        cl = [d for d in dets2 if np.hypot(*(np.array(d["xyz"][:2]) - o["xyz"][:2])) < 0.04]
        if not cl:
            return fail("part not seen in the close-up", o["xyz"][:2])
        o = min(cl, key=lambda d: np.hypot(*(np.array(d["xyz"][:2]) - o["xyz"][:2])))
        self.scene_detections(dets2)
        mark("closeup")
        rec.update(cls=o["cls"], grasp=np.round(o["xyz"], 4).tolist(), yaw=round(o["yaw"], 3),
                   flatness_mm=round(o["flatness_mm"], 2), est_kg=round(est_mass(o), 3))
        if self.precheck and est_mass(o) > LIMIT_KG:
            self.flagged.append((np.asarray(o["xyz"][:2]), "vision (close-up)"))
            rec["result"] = "too heavy (vision estimate, close-up), not touched"
            self.status("result", result=rec["result"], ok=False)
            return rec, True

        # pick
        top = np.array(o["xyz"]) - [0, 0, MOUNT_Z]                       # base frame
        pre = top + [0, 0, PRE]
        sym = SYMMETRY[o["cls"]]
        q_pre = self.ik(pre, (lambda q: gripper_yaw(q, o["yaw"], sym)) if sym is not None else None)
        if q_pre is None:
            return fail("no valid IK above the part", o["xyz"][:2])
        self.status("pick", cls=o["cls"], est_kg=round(est_mass(o), 3), flatness_mm=round(o["flatness_mm"], 2))

        def down(st):
            self.remove_det(o, dets2)                                    # the part itself is no obstacle now
            return self.m.lin(top - [0, 0, PRESS], vel=0.1, acc=0.1, start=st, plan_only=True)
        r = self.m.chain([lambda st: self.m.joints(q_pre, start=st, plan_only=True), down], valid=self.valid)
        rec["approach_overlap_s"] = getattr(r, "overlaps", None)
        if not r.ok:
            if r.failed < 0:                                             # it moved: back up before trying again
                self.m.lin(pre, vel=0.3, acc=0.3)
            return fail(f"approach: {r.code}", o["xyz"][:2])
        s = self.suction(True)
        rec["suction"] = s.message
        self.status("seal", ok=bool(s.success), msg=s.message)
        if not s.success:
            self.suction(False)
            self.m.lin(pre, vel=0.3, acc=0.3)
            return fail(f"no seal ({s.message})", o["xyz"][:2])
        q_pick = self.m.current()
        r = self.m.lin(top + [0, 0, 0.005], vel=0.05, acc=0.1)            # test lift
        kg = self.read_payload()
        rec["payload_kg"] = round(kg, 3)
        self.status("payload", kg=round(kg, 3), limit=LIMIT_KG, ok=kg <= LIMIT_KG)
        if not r.ok or kg > LIMIT_KG:
            self.m.lin(top - [0, 0, PRESS], vel=0.05, acc=0.1)             # set it down, then vent
            self.suction(False)
            self.m.lin(pre, vel=0.3, acc=0.3)
            if kg > LIMIT_KG:
                self.flagged.append((np.asarray(o["xyz"][:2]), f"payload {kg:.2f} kg"))
                rec["result"] = f"too heavy (payload {kg:.2f} kg > {LIMIT_KG} kg), set down"
                self.status("result", result=rec["result"], ok=False)
                print(f"  {rec['result']}", flush=True)
                return rec, True
            return fail(f"test lift: {r.code}", o["xyz"][:2])
        self.attach(o, self.m.current())
        self.clear_around_held(rec)
        h = est_shape(o)[0][2]
        lift_z = max(top[2] + PRE, WALL_TOP + 0.04 + h - MOUNT_Z)

        # carry and place: lift, over to the bin, down to the release height, one blended motion
        b = CELL["bins"][o["cls"]]
        k = self.slot_used[o["cls"]]
        dx, dy = SLOTS[o["cls"]][k % len(SLOTS[o["cls"]])]
        self.slot_used[o["cls"]] += 1
        slot = np.array([b["center"][0] + dx, b["center"][1] + dy])
        above = np.array([slot[0], slot[1], WALL_TOP + 0.04 + h - MOUNT_Z])
        phi = o["yaw"] - tool_yaw(q_pick)                                 # part yaw relative to the cup
        q_above = self.ik(above, (lambda q: gripper_yaw(q, 0.0 - phi, sym)) if sym is not None else None)
        if q_above is None:                                               # long side along the bin's x ^
            return self.abort(rec, o, "no valid IK above the bin")
        gap_used = []

        def lower(st):                                   # part 8 mm above the bin floor (higher if that fails)
            for gap in (0.008, 0.04, 0.08):
                r = self.m.lin([slot[0], slot[1], FLOOR_Z + h + gap - MOUNT_Z], vel=0.15, acc=0.2, start=st,
                               plan_only=True)
                if r.ok:
                    gap_used.append(gap)
                    return r
            return r
        moves = [lambda st: self.m.lin([top[0], top[1], lift_z], vel=0.3, acc=0.3, start=st, plan_only=True),
                 lambda st: self.m.joints(q_above, vel=0.6, acc=0.4, start=st, plan_only=True), lower]
        marks = {1: lambda: (mark("pick"), self.status("carry", cls=o["cls"], bin=o["cls"], slot=slot.round(3).tolist())),
                 2: lambda: (mark("carry"), self.status("place", cls=o["cls"]))}
        back = {}

        def plan_back(q_end):                            # the way back after the vent, planned while the part moves
            back["r"] = self.m.chain([lambda st: self.m.lin(above, vel=0.3, acc=0.3, start=st, plan_only=True),
                                      lambda st: self.m.joints(LOOK, start=st, plan_only=True)], valid=self.valid,
                                     plan_only=True, start=q_end)
        r = self.checked(lambda: self.m.chain(moves, valid=self.valid, marks=marks, during=plan_back), rec,
                         moves="lift, carry, lower")
        if not r.ok and r.failed == 2:                   # no way down: release from above the bin, as before
            r = self.checked(lambda: self.m.chain(moves[:2], valid=self.valid, marks=marks), rec, moves="lift, carry")
            mark("carry")
        if not r.ok:
            return self.abort(rec, o, f"carry: {r.code}")
        rec.update(bin=o["cls"], slot=[round(dx, 3), round(dy, 3)], slot_world=slot.round(4).tolist())
        rec["release_gap_m"] = gap_used[0] if gap_used else round(above[2] + MOUNT_Z - h - FLOOR_Z, 3)
        back = back.get("r") or self.m.chain([lambda st: self.m.lin(above, vel=0.3, acc=0.3, start=st, plan_only=True),
                                              lambda st: self.m.joints(LOOK, start=st, plan_only=True)],
                                             valid=self.valid, plan_only=True)
        self.suction(False)
        rec["hold_exec"] = self.hold_exec                 # every move with the part on the cup (test lift ... place)
        self.status("vent", gap_mm=round(1000 * rec["release_gap_m"], 1))
        size, _ = est_shape(o)
        yaw_placed = tool_yaw(self.m.current()) + phi
        placed = S.object_collision(f"placed_{self.placed}", o["cls"], [max(s - 0.004, 0.01) for s in size],
                                    [slot[0], slot[1], FLOOR_Z + (size[2] - 0.004) / 2, yaw_placed])
        self.placed += 1
        self.detach(placed)
        rec["result"] = "placed"
        self.status("result", result="placed", ok=True, cls=o["cls"])
        if not (back.ok and self.m.run(back).ok):
            self.m.lin(above, vel=0.3, acc=0.3)                       # the next cycle goes to the look pose
        mark("place")
        rec["times_s"] = {k: round(T[k] - T[p], 2) for p, k in zip(list(T)[:-1], list(T)[1:])}
        return rec, True

    def abort(self, rec, o, why):
        """A held part could not be carried: put it back where it was and vent."""
        rec["result"] = why
        self.status("result", result=why, ok=False)
        print(f"  failed with the part on the cup: {why}; putting it back", flush=True)
        top = np.array(o["xyz"]) - [0, 0, MOUNT_Z]
        q = self.ik(top + [0, 0, PRE])
        if q is not None:
            self.m.joints(q)
        self.m.lin(top + [0, 0, 0.003], vel=0.05, acc=0.1)
        self.suction(False)
        self.detach()
        self.m.lin(top + [0, 0, PRE], vel=0.3, acc=0.3)
        self.fails.append(np.asarray(o["xyz"][:2]))
        return rec, True


def where(p):
    """Bin that contains world point p: a class name, 'source' or 'outside'."""
    for name, b in [("source", CELL["source_bin"])] + list(CELL["bins"].items()):
        if (np.abs(np.array(p[:2]) - b["center"][:2]) < np.array(b["inner"]) / 2 + 0.01).all() and \
                p[2] > CELL["table_z"]:
            return name
    return "outside"


def evaluate():
    P = gzcli.poses()
    out = {}
    for n, o in OBJ.items():
        b = where(P[n][1]) if n in P else "missing"
        target = "source" if o["class"] == "steel" else o["class"]
        out[n] = dict(cls=o["class"], mass=o["mass"], ended_in=b, correct=b == target)
        if n in P and o["class"] in ("box", "bottle") and b == o["class"]:
            s = o["size"]
            yaw = P[n][2] if s[0] >= s[1] else P[n][2] + np.pi / 2               # long side of the part
            per = np.pi / 2 if abs(s[0] - s[1]) < 1e-3 else np.pi                 # a square box: any quarter turn
            out[n]["long_side_vs_bin_x_deg"] = round(float(np.rad2deg(abs((yaw + per / 2) % per - per / 2))), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cycles", type=int, default=20)
    ap.add_argument("--no-precheck", action="store_true",
                    help="skip the vision weight estimate (tests the payload check after the test lift)")
    ap.add_argument("--out", default=None, help="result file (default out/sort_run[_no_precheck].json)")
    a = ap.parse_args()
    rclpy.init()
    s = Sorter(precheck=not a.no_precheck)
    s.clean_scene()
    t0 = time.time()                                     # the controllers may still be starting
    while not s.m.joints(LOOK).ok:
        assert time.time() - t0 < 90, "the arm does not move (controllers not active?)"
        time.sleep(2.0)
    t_sim, t_wall = s.sim_now(), time.time()
    s.status("start")
    s.scan()
    for n in range(1, a.max_cycles + 1):
        try:
            rec, go_on = s.cycle(n)
        except TimeoutError as e:                        # a node stopped answering: stop, keep what was done
            rec, go_on = dict(cycle=n, t_sim0=s.sim_now(), t_wall0=time.time(), result=f"error: {e}"), False
            print(f"  stopped: {e}", flush=True)
        rec["cycle_sim_s"] = round(s.sim_now() - rec.pop("t_sim0"), 2)
        rec["cycle_wall_s"] = round(time.time() - rec.pop("t_wall0"), 1)
        s.log.append(rec)
        print(f"  -> {rec['result']}  ({rec['cycle_sim_s']} s sim, {rec['cycle_wall_s']} s wall)", flush=True)
        if not go_on:
            break
    if np.abs(s.m.current() - LOOK).max() > 0.01:
        s.m.joints(LOOK)
    ev = evaluate()
    correct = sum(e["correct"] for e in ev.values())
    picks = [r for r in s.log if r["result"] == "placed"]
    s.finish_peaks()                                     # the commanded cup accelerations of every hold
    s.status("end", correct=correct, objects=len(ev), placed=len(picks),
             final={n: dict(cls=e["cls"], bin=e["ended_in"], ok=e["correct"]) for n, e in ev.items()})
    s.spin_for(0.5)                                      # deliver the last status
    res = dict(precheck=not a.no_precheck, accuracy=correct / len(ev), correct=correct, objects=len(ev),
               placed=len(picks), cycles=len(s.log), total_sim_s=round(s.sim_now() - t_sim, 1),
               total_wall_s=round(time.time() - t_wall, 1),
               pick_cycle_sim_s=dict(median=float(np.median([r["cycle_sim_s"] for r in picks])),
                                     max=float(max(r["cycle_sim_s"] for r in picks))) if picks else None,
               flagged=[dict(xy=np.round(p, 3).tolist(), reason=w) for p, w in s.flagged],
               objects_final=ev, log=s.log)
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    out = a.out or os.path.join(ROOT, "out", "sort_run.json" if not a.no_precheck else "sort_run_no_precheck.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("\nfinal check (Gazebo poses):")
    for n, e in ev.items():
        al = e.get("long_side_vs_bin_x_deg")
        print(f"  {n:<14} {e['cls']:<7} {e['mass']:.2f} kg -> {e['ended_in']:<8} {'ok' if e['correct'] else 'WRONG'}"
              + (f"   long side {al:.1f} deg off the bin's x" if al is not None else ""))
    print(f"sorting accuracy {correct}/{len(ev)}, {len(picks)} parts placed in {len(s.log)} cycles, "
          f"{res['total_sim_s']} s sim ({res['total_wall_s']} s wall)")
    if picks:
        print(f"pick-and-place cycle (sim time): median {res['pick_cycle_sim_s']['median']:.1f} s, "
              f"max {res['pick_cycle_sim_s']['max']:.1f} s")
    s.destroy_node(); rclpy.shutdown()
    sys.exit(0 if correct == len(ev) else 1)


if __name__ == "__main__":
    main()
