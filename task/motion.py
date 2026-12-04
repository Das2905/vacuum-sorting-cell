"""Motion client for the sorting task: MoveIt 2 move_group (planning + execution through ros2_control).

    m = Motion(node)
    m.joints(q7, pipeline="ompl")                # collision-free joint-space move (OMPL RRTConnect, time-optimal)
    m.joints(q7, pipeline="pilz", planner="PTP") # fast point-to-point move when the way is known to be free
    m.lin(tcp_xyz, gripper=None)                 # straight tool-down line to a cup-face position (Pilz LIN)
Each call plans with move_group, then executes with /execute_trajectory; it returns
Result(ok, code, plan_s, motion_s, traj). plan_only=True plans without moving (the task can check the plan first);
start=q7 plans from that joint state instead of the current one.

    m.chain([lambda q: m.joints(q_pre, start=q, plan_only=True),
             lambda q: m.lin(p_down, start=q, plan_only=True)], valid=node.valid)
plans every move of a sequence first (each from the end of the one before), then runs them as ONE motion without
stopping in between (blend()): no standstill while the next move is planned, no stop at the corners.

Before it runs, every trajectory gets the velocities and accelerations of ONE C2 cubic spline through its waypoints
(smooth()). The arm controller interpolates waypoints that carry position, velocity and acceleration with quintic
splines, and a quintic through the values of a cubic is that cubic: the motion that runs is exactly this spline, so
its cup acceleration can be checked exactly (cup_peaks()). The planners' own waypoint velocities and accelerations
do not fit together (Pilz LIN samples every 0.1 s): the controller's splines through them rippled by +-2 m/s^2.
While a part is on the cup (Motion.hold = (sideways, vertical) limits), every trajectory is slowed down in time until
its peak cup acceleration stays within HOLD_MARGIN of the limits: stretching time by s divides every acceleration by
s^2 (both the J*qdd and the velocity terms), so one stretch is exact and nothing is planned again.

Blending (blend()) is the approximate positioning of industrial robot controllers: the next move starts while the one
before it slows down, and the two joint motions add up. The corner between them is rounded; the end of a straight
approach stays straight because a blend never reaches past the first part of a move (BLEND_FRAC). The rounded part
of the path was not planned, so its states are checked with MoveIt (valid) and the overlap is halved until they are
free (no overlap = the moves run back to back, still without a pause).

Wrist 3 stays at 0 (the fixed vacuum hose); joint goals come from task/kinematics.ik_top_down, LIN goals are the
tool0 pose of that IK solution, so the planner never needs to choose another wrist configuration.
"""
import json, os, sys, time
from dataclasses import dataclass, field
import numpy as np
import rclpy
from rclpy.action import ActionClient
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (BoundingVolume, Constraints, JointConstraint, MoveItErrorCodes, OrientationConstraint,
                             PositionConstraint, RobotTrajectory)
from sensor_msgs.msg import JointState
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from shape_msgs.msg import SolidPrimitive

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kinematics import JOINTS, fk, ik_top_down  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOUNT_Z = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))["mount"][2]   # base height in the world frame
HOLD_MARGIN = 0.97                                         # held part: peaks below 97 % of the limits
BLEND_FRAC, BLEND_MAX = 0.4, 0.8      # overlap of two blended moves: at most 40 % of either move, at most 0.8 s
CODES = {v: k for k, v in vars(MoveItErrorCodes).items() if k.isupper() and isinstance(v, int)}


def _times(jt):
    return np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points])


def _spline(traj):
    """C2 cubic spline through the waypoint positions, zero velocity at both ends."""
    jt = traj.joint_trajectory
    t, P = _times(jt), np.array([p.positions for p in jt.points])
    keep = np.r_[True, np.diff(t) > 1e-4]
    return CubicSpline(t[keep], P[keep], bc_type="clamped")


def smooth(traj, stretch=1.0):
    """The trajectory with positions, velocities and accelerations of one cubic spline through its waypoints, time
    multiplied by stretch (>= 1 slows it down)."""
    jt = traj.joint_trajectory
    if len(jt.points) < 2:
        return traj
    cs = _spline(traj)
    out = RobotTrajectory()
    out.joint_trajectory = JointTrajectory(header=jt.header, joint_names=list(jt.joint_names))
    for t in cs.x:
        ns = int(round(t * stretch * 1e9))
        out.joint_trajectory.points.append(JointTrajectoryPoint(
            positions=[float(x) for x in cs(t)], velocities=[float(x) for x in cs(t, 1) / stretch],
            accelerations=[float(x) for x in cs(t, 2) / stretch ** 2],
            time_from_start=Duration(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)))
    return out


def cup_peaks(traj, q0, dt=0.01):
    """Peak cup (tcp) acceleration of the spline through the trajectory: (sideways, vertical) in m/s^2, from the cup
    position (forward kinematics) every dt along the spline (second difference). Joints the trajectory does not move
    are taken from q0."""
    jt = traj.joint_trajectory
    if len(jt.points) < 2:
        return 0.0, 0.0
    cs = _spline(traj)
    idx = [JOINTS.index(n) for n in jt.joint_names]
    tg = np.arange(cs.x[0] - dt, cs.x[-1] + 2 * dt, dt)                  # one step of standstill at both ends
    Q = np.tile(np.asarray(q0, float), (len(tg), 1))
    Q[:, idx] = cs(np.clip(tg, cs.x[0], cs.x[-1]))
    X = np.array([fk(q)["tcp"][:3, 3] for q in Q])
    A = (X[2:] - 2 * X[1:-1] + X[:-2]) / dt ** 2
    return float(np.hypot(A[:, 0], A[:, 1]).max()), float(np.abs(A[:, 2]).max())


def blend(trajs, q0, overlaps, dt=0.02):
    """One trajectory (all JOINTS) through the moves trajs, each planned from the end of the one before: move k+1
    starts overlaps[k] s before move k ends, and the joint motions (each the spline through its waypoints, at rest at
    both ends) add up. Returns (trajectory, start time of every move)."""
    segs, t = [], 0.0
    for k, tr in enumerate(trajs):
        cs = _spline(tr)
        T = float(cs.x[-1] - cs.x[0])
        segs.append((t, T, cs, [JOINTS.index(n) for n in tr.joint_trajectory.joint_names]))
        t += T - (overlaps[k] if k < len(overlaps) else 0.0)
    total = max(s + T for s, T, _, _ in segs)
    tg = np.append(np.arange(0.0, total - 1e-6, dt), total)
    Q = np.tile(np.asarray(q0, float), (len(tg), 1))
    for s, T, cs, idx in segs:
        Q[:, idx] += cs(np.clip(tg - s, 0.0, T) + cs.x[0]) - cs(cs.x[0])
    out = RobotTrajectory()
    out.joint_trajectory = JointTrajectory(joint_names=list(JOINTS))
    for ti, q in zip(tg, Q):
        ns = int(round(ti * 1e9))
        out.joint_trajectory.points.append(JointTrajectoryPoint(
            positions=[float(x) for x in q], time_from_start=Duration(sec=ns // 1_000_000_000,
                                                                      nanosec=ns % 1_000_000_000)))
    return out, [s for s, _, _, _ in segs], Q, tg


@dataclass
class Result:
    ok: bool
    code: str
    plan_s: float = 0.0
    motion_s: float = 0.0
    traj: RobotTrajectory = field(default=None, repr=False)
    starts: list = field(default=None, repr=False)     # chain(): start time of every move in traj
    failed: int = -1                                   # chain(): index of the move that could not be planned


class Motion:
    def __init__(self, node, vel=0.6, acc=0.4):
        self.node, self.vel, self.acc = node, vel, acc
        self.hold = None        # (sideways, vertical) cup acceleration limits while a part is on the cup, m/s^2
        self.last = None        # the last executed trajectory: peaks before / after slowing down, stretch, duration
        self.q = {}
        node.create_subscription(JointState, "/joint_states", lambda m: self.q.update(zip(m.name, m.position)), 20)
        self.client = ActionClient(node, MoveGroup, "/move_action")
        self.exec_client = ActionClient(node, ExecuteTrajectory, "/execute_trajectory")

    # --- state --------------------------------------------------------------------------------------------------
    def current(self):
        while len(self.q) < len(JOINTS):
            rclpy.spin_once(self.node, timeout_sec=0.05)
        return np.array([self.q[j] for j in JOINTS])

    def tcp(self):
        """Cup-face position in the base frame (from the measured joints)."""
        return fk(self.current())["tcp"][:3, 3]

    # --- requests -----------------------------------------------------------------------------------------------
    def _request(self, group, pipeline, planner, vel, acc, constraints, plan_time=5.0, start=None):
        g = MoveGroup.Goal()
        r = g.request
        r.group_name = group
        r.pipeline_id = "pilz_industrial_motion_planner" if pipeline == "pilz" else pipeline
        r.planner_id = planner or ("RRTConnectkConfigDefault" if pipeline == "ompl" else "PTP")
        r.num_planning_attempts = 1
        r.allowed_planning_time = plan_time
        r.max_velocity_scaling_factor = float(vel if vel is not None else self.vel)
        r.max_acceleration_scaling_factor = float(acc if acc is not None else self.acc)
        r.start_state.is_diff = True
        if start is not None:                                # plan from this joint state (chain)
            r.start_state.joint_state = JointState(name=list(JOINTS), position=[float(x) for x in start])
        r.goal_constraints = [constraints]
        r.workspace_parameters.header.frame_id = "world"
        r.workspace_parameters.min_corner.x, r.workspace_parameters.min_corner.y = -2.0, -2.0
        r.workspace_parameters.min_corner.z = 0.0
        r.workspace_parameters.max_corner.x, r.workspace_parameters.max_corner.y = 2.0, 2.0
        r.workspace_parameters.max_corner.z = 3.0
        return g

    @staticmethod
    def _wait(node, future, timeout=120.0):
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
        if not future.done():
            raise TimeoutError(f"move_group did not answer within {timeout:.0f} s")
        return future.result()

    def _send(self, goal, plan_only):
        """Plan with move_group (plan only), then run the trajectory with /execute_trajectory."""
        goal.planning_options.plan_only = True
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        assert self.client.wait_for_server(timeout_sec=30), "/move_action not available"
        t0 = time.time()
        h = self._wait(self.node, self.client.send_goal_async(goal))
        if not h.accepted:
            return Result(False, "REJECTED")
        res = self._wait(self.node, h.get_result_async()).result
        plan_s = time.time() - t0
        code = CODES.get(res.error_code.val, str(res.error_code.val))
        pts = res.planned_trajectory.joint_trajectory.points
        dur = pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9 if pts else 0.0
        out = Result(res.error_code.val == MoveItErrorCodes.SUCCESS, code, plan_s, dur, res.planned_trajectory)
        if out.ok and not plan_only:
            out.ok, out.code = self.execute(res.planned_trajectory)
        return out

    def prepare(self, traj):
        """The trajectory that will run: smoothed, and slowed down while a part is on the cup (see the module doc)."""
        q0 = self.current()
        traj = smooth(traj)
        h0, v0 = cup_peaks(traj, q0)
        stretch, h, v, base = 1.0, h0, v0, traj
        for _ in range(5):                    # s^2 scaling is exact; the dt sampling of cup_peaks shifts it slightly
            if self.hold is None or max(h / self.hold[0], v / self.hold[1]) <= HOLD_MARGIN:
                break
            stretch *= float(np.sqrt(max(h / self.hold[0], v / self.hold[1]) / HOLD_MARGIN)) * 1.002
            traj = smooth(base, stretch)
            h, v = cup_peaks(traj, q0)
        pts = traj.joint_trajectory.points
        self.last = dict(first_h=round(h0, 3), first_v=round(v0, 3), peak_h=round(h, 3), peak_v=round(v, 3),
                         stretch=round(stretch, 3), motion_s=round(_times(traj.joint_trajectory)[-1], 3) if pts else 0.0)
        return traj

    def execute(self, traj, marks=None, during=None):
        """Run a planned RobotTrajectory (smoothed; slowed down while a part is held); returns (ok, code).
        marks: [(t, fn)]: fn() is called t seconds (trajectory time before slowing down) after the start;
        during(): called once while the arm moves (to plan the next move meanwhile)."""
        traj = self.prepare(traj)
        assert self.exec_client.wait_for_server(timeout_sec=30), "/execute_trajectory not available"
        h = self._wait(self.node, self.exec_client.send_goal_async(ExecuteTrajectory.Goal(trajectory=traj)))
        if not h.accepted:
            return False, "EXECUTION_REJECTED"
        fut = h.get_result_async()
        pending = sorted(marks or [], key=lambda m: m[0])
        now = lambda: self.node.get_clock().now().nanoseconds * 1e-9                 # noqa: E731
        t0, w0, stretch = now(), time.time(), self.last["stretch"]

        def fire():                                       # a timer: it also fires while during() waits for answers
            while pending and pending[0][0] * stretch <= now() - t0:
                pending.pop(0)[1]()
        timer = self.node.create_timer(0.02, fire)
        if during is not None:
            during()
        while not fut.done():
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if time.time() - w0 > 120:
                raise TimeoutError("the trajectory did not finish within 120 s")
        self.node.destroy_timer(timer)
        for _, fn in pending:
            fn()
        res = fut.result().result
        ok = res.error_code.val == MoveItErrorCodes.SUCCESS
        if ok:
            self.settle(traj)
        return ok, CODES.get(res.error_code.val, str(res.error_code.val))

    def settle(self, traj, tol=0.002, still=1e-4, near=0.01, timeout=1.5):
        """Wait until the measured joints reach the trajectory's last point. The controller reports success when the
        trajectory time is over; the position loop (velocity = gain x error) still trails by up to ~0.02 rad, and
        the next plan, which starts from the measured state, would then be refused (start deviates > 0.02 rad).
        Also done once the joints have stopped (moved < still rad in 0.1 s) within near rad of the goal: with the cup
        pressed on a part, or with a load on it, the last ~0.005 rad are never reached, and waiting for them stood
        the arm still for the whole timeout."""
        jt = traj.joint_trajectory
        idx = [JOINTS.index(n) for n in jt.joint_names]
        goal = np.array(jt.points[-1].positions)
        t0 = time.time()
        q_prev, t_prev = self.current()[idx], time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            q = self.current()[idx]
            err = np.abs(q - goal).max()
            if err < tol:
                return True
            if time.time() - t_prev >= 0.1:
                if np.abs(q - q_prev).max() < still and err < near:
                    return True
                q_prev, t_prev = q, time.time()
        return False

    def chain(self, plans, valid=None, marks=None, plan_only=False, start=None, during=None):
        """Plan a sequence of moves, then run it as one blended motion (see the module doc).
        plans: [f(start q7) -> Result (plan only)]; valid(q7) -> bool checks the rounded corners (None: no blending);
        marks: {move index: fn()} called when that move starts; start: plan from this joint state (default: the
        current one); during(q_end) is called while the arm moves, with the joint state the motion ends in (to plan
        the next motion meanwhile). Returns Result(ok, code, plan_s, motion_s, traj, starts, failed);
        plan_only=True returns the blended plan (run it with run())."""
        t0 = time.time()
        q = q0 = self.current() if start is None else np.asarray(start, float)
        trajs = []
        for k, f in enumerate(plans):
            r = f(q)
            if not r.ok:
                return Result(False, f"move {k + 1} of {len(plans)}: {r.code}", time.time() - t0, failed=k)
            trajs.append(r.traj)
            jt = r.traj.joint_trajectory
            q = q.copy()
            q[[JOINTS.index(n) for n in jt.joint_names]] = jt.points[-1].positions
        dur = [float(_spline(t).x[-1] - _spline(t).x[0]) for t in trajs]
        ov = [min(BLEND_FRAC * a, BLEND_FRAC * b, BLEND_MAX) if valid else 0.0 for a, b in zip(dur, dur[1:])]
        while True:
            traj, starts, Q, tg = blend(trajs, q0, ov)
            bad = [k for k in range(len(ov)) if ov[k] > 0 and not all(
                valid(Q[i]) for i in np.flatnonzero((tg >= starts[k + 1]) & (tg <= starts[k] + dur[k]))[::2])]
            if not bad:
                break
            for k in bad:
                ov[k] = ov[k] / 2 if ov[k] > 0.1 else 0.0
        out = Result(True, "SUCCESS", time.time() - t0, float(tg[-1]), traj, starts)
        out.marks = [(starts[k], fn) for k, fn in (marks or {}).items() if k < len(starts)]
        out.overlaps = [round(x, 3) for x in ov]
        out.during = (lambda: during(q)) if during else None
        return out if plan_only else self.run(out)

    def run(self, r):
        """Run a chain() plan."""
        r.ok, r.code = self.execute(r.traj, r.marks, getattr(r, "during", None))
        r.motion_s = self.last["motion_s"]
        return r

    def joints(self, q, pipeline="ompl", planner=None, vel=None, acc=None, plan_only=False, group="arm_gripper",
               start=None):
        """Joint-space move to q (7-vector or dict; for group 'arm' the first 6 values are used)."""
        q = np.array([q[j] for j in JOINTS]) if isinstance(q, dict) else np.asarray(q, float)
        names = JOINTS if group == "arm_gripper" else JOINTS[:6]
        c = Constraints(joint_constraints=[JointConstraint(joint_name=n, position=float(v), tolerance_above=1e-3,
                                                           tolerance_below=1e-3, weight=1.0)
                                           for n, v in zip(names, q)])
        return self._send(self._request(group, pipeline, planner, vel, acc, c, start=start), plan_only)

    def lin(self, tcp_xyz, vel=None, acc=None, plan_only=False, start=None):
        """Straight line of the cup face to tcp_xyz (base frame), tool pointing down, wrist 3 at 0 (Pilz LIN)."""
        q = ik_top_down(tcp_xyz, seed=self.current() if start is None else np.asarray(start, float))
        if q is None:
            return Result(False, "NO_IK_SOLUTION")
        T = fk(q)["tool0"]
        T[2, 3] += MOUNT_Z                                         # base frame -> world frame
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, T[:3, 3])
        qx, qy, qz, qw = Rot.from_matrix(T[:3, :3]).as_quat()
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, (qx, qy, qz, qw))
        pc = PositionConstraint(link_name="tool0", weight=1.0)
        pc.header.frame_id = "world"
        pc.constraint_region = BoundingVolume(primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE,
                                                                         dimensions=[1e-4])],
                                              primitive_poses=[pose])
        oc = OrientationConstraint(link_name="tool0", orientation=pose.orientation, weight=1.0,
                                   absolute_x_axis_tolerance=1e-3, absolute_y_axis_tolerance=1e-3,
                                   absolute_z_axis_tolerance=1e-3)
        oc.header.frame_id = "world"
        c = Constraints(position_constraints=[pc], orientation_constraints=[oc])
        return self._send(self._request("arm", "pilz", "LIN", vel, acc, c, start=start), plan_only)
