"""Evaluation of the sorting task over several bin layouts (needs the running cell, without record:=true).

    ./run.sh python task/evaluate.py [--layouts 10] [--seed 100]

Layout 0 is the cell's own layout (worlds/cell.json); the others are random: all 12 objects at new poses in the
source bin (the world builder's footprint test, no overlaps). For each layout the objects are teleported (all
parked first, then placed, then checked that none tipped over), task/sorter.py runs to the end and the result is
scored against the Gazebo ground truth:
  * sorting accuracy: every object in the bin of its class (the steel block: left in the source bin);
  * per pick: class at the pick vs the true class, close-up grasp point vs the true top centre, final position vs the
    slot the task chose, long side vs the bin's x axis (boxes, bottles);
  * cycle times (sim time) per phase, moves slowed by the acceleration check, peak cup accelerations commanded by
    the arm controller over the whole time a part is on the cup (test lift to vent).
Writes out/eval/layout_<k>.json (sorter result + truth + scores) and out/eval/summary.json;
task/eval_report.py draws the dashboard from them.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_srvs.srv import SetBool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "perception"), os.path.join(ROOT, "worlds")]
import gzcli  # noqa: E402
from build_world import footprint, overlap, place  # noqa: E402
from motion import Motion  # noqa: E402
from perception_test import truth_grasp  # noqa: E402

CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
OBJ = {o["name"]: o for o in CELL["objects"]}
SRC = CELL["source_bin"]
FLOOR_Z = SRC["center"][2]
LOOK = np.array(json.load(open(os.path.join(ROOT, "perception", "look_pose.json")))["q"])
OUT = os.path.join(ROOT, "out", "eval")


def random_layout(rng):
    """Poses (x, y, z, yaw) for all 12 objects in the source bin, no overlaps (12 mm gap), big footprints first."""
    names = sorted(OBJ, key=lambda k: -np.prod(OBJ[k]["size"][:2]))
    for _ in range(500):
        placed, poses = [], {}
        for k in names:
            o = OBJ[k]
            P0 = footprint(o["class"], o["size"])
            for _ in range(2000):
                yaw = float(rng.uniform(-np.pi, np.pi))
                x = SRC["center"][0] + rng.uniform(-SRC["inner"][0] / 2, SRC["inner"][0] / 2)
                y = SRC["center"][1] + rng.uniform(-SRC["inner"][1] / 2, SRC["inner"][1] / 2)
                P = place(P0, x, y, yaw)
                if ((np.abs(P[:, 0] - SRC["center"][0]) < SRC["inner"][0] / 2 - 0.01).all() and
                        (np.abs(P[:, 1] - SRC["center"][1]) < SRC["inner"][1] / 2 - 0.01).all() and
                        not any(overlap(P, Q, 0.012) for Q in placed)):
                    placed.append(P)
                    h = o["size"][1] / 2 if o["class"] == "bottle" else o["size"][2] / 2
                    poses[k] = (x, y, FLOOR_Z + h + 0.002, yaw)
                    break
            else:
                break
        if len(poses) == len(OBJ):
            return poses
    raise RuntimeError("no layout found")


def wait(node, s):
    t = node.get_clock().now().nanoseconds * 1e-9
    while node.get_clock().now().nanoseconds * 1e-9 < t + s:
        rclpy.spin_once(node, timeout_sec=0.02)


def set_layout(node, poses):
    """Teleport the objects (all parked first, else they tip each other over); settled truth poses or None."""
    for _ in range(5):
        gzcli.set_poses({n: (-2.5 + 0.3 * i, 2.5, OBJ[n]["size"][2] / 2 + 0.002, 0.0) for i, n in enumerate(OBJ)})
        wait(node, 0.5)
        gzcli.set_poses(poses)
        wait(node, 1.5)
        P = gzcli.poses()
        truth = {n: P[n][1] + [P[n][2]] for n in OBJ}
        if all(abs(truth[n][2] - poses[n][2]) < 0.01 and np.hypot(truth[n][0] - poses[n][0],
                                                                  truth[n][1] - poses[n][1]) < 0.01 for n in OBJ):
            return truth
        gzcli.detach_all()                               # a part still on a suction joint cannot be moved
    return None


def angle_mod(a, period):
    return abs((a + period / 2) % period - period / 2)


def score(res, truth, final):
    """Per-pick scores of one sorter run against the truth (start poses) and the final poses."""
    picks = []
    for c in res["log"]:
        if "grasp" not in c:
            continue
        g = np.array(c["grasp"])
        cand = [(np.hypot(*(truth_grasp(n, truth[n])[0][:2] - g[:2])), n) for n in OBJ]
        d, n = min(cand)
        tg, _, _ = truth_grasp(n, truth[n])
        p = dict(cycle=c["cycle"], object=n, true_cls=OBJ[n]["class"], cls=c["cls"], cls_ok=c["cls"] == OBJ[n]["class"],
                 grasp_xy_mm=round(1000 * d, 2), grasp_z_mm=round(1000 * (g[2] - tg[2]), 2), result=c["result"],
                 cycle_s=c["cycle_sim_s"], times_s=c.get("times_s"), payload_kg=c.get("payload_kg"),
                 true_kg=OBJ[n]["mass"], est_kg=c.get("est_kg"))
        if c["result"] == "placed" and n in final:
            f = final[n]
            p["place_xy_mm"] = round(1000 * np.hypot(f[0] - c["slot_world"][0], f[1] - c["slot_world"][1]), 1)
            s = OBJ[n]["size"]
            if OBJ[n]["class"] in ("box", "bottle"):
                per = np.pi / 2 if abs(s[0] - s[1]) < 1e-3 else np.pi
                yaw = f[3] if s[0] >= s[1] else f[3] + np.pi / 2
                p["long_side_deg"] = round(float(np.rad2deg(angle_mod(yaw, per))), 2)
        acc = c.get("acc_checks", [])                     # lift, carry, place: planned, then slowed if needed
        p["replanned"] = sum(x.get("stretch", 1.0) > 1.0 for x in acc)     # moves slowed down by the check
        p["peak_h"] = max((x["peak_h"] for x in acc), default=None)        # what ran (the spline after slowing)
        p["peak_v"] = max((x["peak_v"] for x in acc), default=None)
        p["peak_h_planned_first"] = max((x.get("first_h", x["peak_h"]) for x in acc), default=None)
        p["peak_v_planned_first"] = max((x.get("first_v", x["peak_v"]) for x in acc), default=None)
        ex = c.get("hold_exec")                            # the controller's state over the whole hold
        ex = [ex] if ex else [x["executed"] for x in acc if x.get("executed")]
        for key in ("cmd_h", "cmd_v", "track_mm"):
            p["exec_" + key] = max((e[key] for e in ex if e[key] is not None), default=None)
        picks.append(p)
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", type=int, default=10)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--start", type=int, default=0, help="first layout index (to resume)")
    ap.add_argument("--out", default=None, help="result folder (default out/eval)")
    a = ap.parse_args()
    global OUT
    OUT = os.path.abspath(a.out) if a.out else OUT
    os.makedirs(OUT, exist_ok=True)
    rclpy.init()
    node = Node("evaluate", parameter_overrides=[Parameter("use_sim_time", value=True)])
    m = Motion(node)
    t0 = time.time()
    while not m.joints(LOOK).ok:                         # controllers may still be starting
        assert time.time() - t0 < 90, "the arm does not move"
        time.sleep(2.0)
    vent = node.create_client(SetBool, "/suction/set")
    assert vent.wait_for_service(timeout_sec=30), "/suction/set missing"
    for k in range(a.start, a.layouts):
        poses = ({n: tuple(o["pose"]) for n, o in OBJ.items()} if k == 0
                 else random_layout(np.random.default_rng(a.seed + k)))
        f = vent.call_async(SetBool.Request(data=False))                # nothing left on the cup
        rclpy.spin_until_future_complete(node, f)
        m.joints(LOOK)
        truth = set_layout(node, poses)
        if truth is None:
            print(f"layout {k}: objects did not settle, skipped", flush=True)
            continue
        print(f"layout {k}: sorting ...", flush=True)
        path = os.path.join(OUT, f"layout_{k:02d}.json")
        t1 = time.time()
        p = subprocess.run([sys.executable, os.path.join(HERE, "sorter.py"), "--out", path],
                           capture_output=True, text=True, timeout=1200)
        if not os.path.exists(path) or os.path.getmtime(path) < t1:
            print(f"layout {k}: sorter failed\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}", flush=True)
            continue
        res = json.load(open(path))
        P = gzcli.poses()
        final = {n: P[n][1] + [P[n][2]] for n in OBJ if n in P}
        res.update(layout=k, seed=None if k == 0 else a.seed + k, truth=truth, final=final,
                   picks=score(res, truth, final))
        json.dump(res, open(path, "w"), indent=1, default=float)
        pk = res["picks"]
        print(f"layout {k}: {res['correct']}/{res['objects']} correct, {res['placed']} placed in {res['cycles']} "
              f"cycles, {res['total_sim_s']} s sim; grasp xy median "
              f"{np.median([q['grasp_xy_mm'] for q in pk]):.1f} mm; failures: "
              f"{[c['result'] for c in res['log'] if c['result'] not in ('placed', 'nothing left to pick')]}",
              flush=True)
    summarize()
    node.destroy_node(); rclpy.shutdown()


def summarize():
    runs = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.startswith("layout_")]
    runs = [r for r in runs if "picks" in r]
    picks = [p for r in runs for p in r["picks"]]
    placed = [p for p in picks if p["result"] == "placed"]
    by_cls = {}
    for r in runs:
        for n, e in r["objects_final"].items():
            d = by_cls.setdefault(e["cls"], [0, 0])
            d[0] += e["correct"]; d[1] += 1
    ph = {}
    for p in placed:
        for k, v in (p["times_s"] or {}).items():
            ph.setdefault(k, []).append(v)
    pct = lambda v, q: float(np.percentile(v, q)) if len(v) else None          # noqa: E731
    attempts = [c for r in runs for c in r["log"] if "grasp" in c]
    S = dict(
        layouts=len(runs), objects=sum(r["objects"] for r in runs), correct=sum(r["correct"] for r in runs),
        layouts_all_correct=sum(r["correct"] == r["objects"] for r in runs),
        accuracy=sum(r["correct"] for r in runs) / max(sum(r["objects"] for r in runs), 1),
        accuracy_by_class={c: dict(correct=v[0], objects=v[1]) for c, v in by_cls.items()},
        pick_attempts=len(attempts), placed=len(placed),
        first_attempt_success=len(placed) / max(len(attempts), 1),
        failures=[dict(layout=r["layout"], cycle=c["cycle"], result=c["result"]) for r in runs for c in r["log"]
                  if c["result"] not in ("placed", "nothing left to pick")],
        steel_flagged_by_vision=sum(any("steel" in f["reason"] or "vision" in f["reason"] for f in r["flagged"])
                                    for r in runs),
        class_at_pick_correct=sum(p["cls_ok"] for p in picks) / max(len(picks), 1),
        grasp_xy_mm=dict(median=pct([p["grasp_xy_mm"] for p in picks], 50), p95=pct([p["grasp_xy_mm"] for p in picks], 95)),
        grasp_z_mm=dict(median=pct([abs(p["grasp_z_mm"]) for p in picks], 50),
                        p95=pct([abs(p["grasp_z_mm"]) for p in picks], 95)),
        place_xy_mm=dict(median=pct([p["place_xy_mm"] for p in placed if "place_xy_mm" in p], 50),
                         p95=pct([p["place_xy_mm"] for p in placed if "place_xy_mm" in p], 95)),
        long_side_deg=dict(median=pct([p["long_side_deg"] for p in placed if "long_side_deg" in p], 50),
                           max=max((p["long_side_deg"] for p in placed if "long_side_deg" in p), default=None)),
        payload_kg_error=dict(max=max((abs(p["payload_kg"] - p["true_kg"]) for p in picks if p["payload_kg"]),
                                      default=None)),
        cycle_s=dict(median=pct([p["cycle_s"] for p in placed], 50), p95=pct([p["cycle_s"] for p in placed], 95),
                     max=max((p["cycle_s"] for p in placed), default=None)),
        phase_s={k: dict(median=pct(v, 50), p95=pct(v, 95)) for k, v in ph.items()},
        layout_total_s=dict(median=pct([r["total_sim_s"] for r in runs], 50),
                            max=max((r["total_sim_s"] for r in runs), default=None)),
        carries_replanned=sum(p["replanned"] > 0 for p in placed),
        peak_cup_acc_executed=dict(h_max=max((p["peak_h"] for p in placed if p["peak_h"] is not None), default=None),
                                   v_max=max((p["peak_v"] for p in placed if p["peak_v"] is not None), default=None)),
        peak_cup_acc_commanded=dict(h_max=max((p["exec_cmd_h"] for p in placed if p.get("exec_cmd_h") is not None), default=None),
                                    v_max=max((p["exec_cmd_v"] for p in placed if p.get("exec_cmd_v") is not None), default=None)),
        cup_tracking_error_mm=dict(median=pct([p["exec_track_mm"] for p in placed if p.get("exec_track_mm") is not None], 50),
                                   p95=pct([p["exec_track_mm"] for p in placed if p.get("exec_track_mm") is not None], 95),
                                   max=max((p["exec_track_mm"] for p in placed if p.get("exec_track_mm") is not None), default=None)),
        peak_cup_acc_first_plan_h_max=max((p["peak_h_planned_first"] for p in placed
                                           if p["peak_h_planned_first"] is not None), default=None),
        peak_cup_acc_first_plan_v_max=max((p["peak_v_planned_first"] for p in placed
                                           if p.get("peak_v_planned_first") is not None), default=None),
        moves_slowed=sum(p["replanned"] for p in placed),
    )
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in S.items() if k not in ("phase_s", "failures")}, indent=1, default=float))
    if S["failures"]:
        print("failures:", S["failures"])
    return S


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary"]:
        summarize()
    else:
        main()
