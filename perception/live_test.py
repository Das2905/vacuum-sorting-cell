"""Live perception test in the running cell (launch/sim.launch.py with perception/bin_yolo.onnx present).

    ./run.sh python perception/live_test.py [--closeups 3]

1. overview: look pose -> /perception/detect -> match to the Gazebo truth (class + nearest object within 40 mm):
   found / missed / wrong class / false detections, grasp-point error;
2. close-up refinement (the planned pick flow): for a few complete detections the camera moves over the object
   (cup face 0.25 m above the base frame), detects again and the error of the refined grasp point is reported.
"""
import argparse, json, os, sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_srvs.srv import Trigger

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, "task")):
    sys.path.insert(0, p)
import camera as C  # noqa: E402
import gzcli  # noqa: E402
from motion import Motion  # noqa: E402
from perception_test import OBJ, truth_grasp  # noqa: E402

LOOK = json.load(open(os.path.join(HERE, "look_pose.json")))


def detect(node, cli):
    f = cli.call_async(Trigger.Request()); rclpy.spin_until_future_complete(node, f)
    r = f.result()
    assert r.success, r.message
    return json.loads(r.message)


def match(objs, truth):
    """[(detection, truth name or None, xy error mm)] by nearest truth grasp point (40 mm gate)."""
    out = []
    for o in objs:
        best, bn = 0.040, None
        for n, pose in truth.items():
            d = np.hypot(*(np.array(o["xyz"][:2]) - truth_grasp(n, pose)[0][:2]))
            if d < best:
                best, bn = d, n
        out.append((o, bn, 1000 * best if bn else float("nan")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--closeups", type=int, default=3)
    a = ap.parse_args()
    rclpy.init()
    node = Node("perception_live_test", parameter_overrides=[Parameter("use_sim_time", value=True)])
    m = Motion(node)
    cli = node.create_client(Trigger, "/perception/detect")
    assert cli.wait_for_service(timeout_sec=60), "/perception/detect missing"
    P = gzcli.poses()
    truth = {n: P[n][1] + [P[n][2]] for n in OBJ if n in P and abs(P[n][1][0] - 0.72) < 0.35}

    look = np.array(LOOK["q"])
    assert m.joints(look).ok
    objs = detect(node, cli)
    M = match(objs, truth)
    found = {n for o, n, _ in M if n and OBJ[n]["class"] == o["cls"]}
    wrong = [(o["cls"], n) for o, n, _ in M if n and OBJ[n]["class"] != o["cls"]]
    false = [o["cls"] for o, n, _ in M if n is None]
    missed = sorted(set(truth) - {n for _, n, _ in M if n})
    errs = [e for o, n, e in M if n and o["complete"]]
    print(f"overview: {len(objs)} detections, {len(found)}/{len(truth)} objects found with the right class, "
          f"wrong class {wrong}, false {false}, missed {missed}")
    if errs:
        print(f"          grasp xy error (complete detections): median {np.median(errs):.1f} mm, max {max(errs):.1f} mm")
    ok = len(found) == len(truth) and not wrong and not false

    picks = [(o, n) for o, n, _ in M if n and o["complete"]][:a.closeups]
    for o, n in picks:
        q = C.closeup(o["xyz"][:2], 0.25, look)
        r = m.joints(q)
        if not r.ok:
            print(f"close-up over {n}: {r.code}")
            ok = False
            continue
        near = min(detect(node, cli), key=lambda d: np.hypot(*(np.array(d["xyz"][:2]) - o["xyz"][:2])), default=None)
        p_true = truth_grasp(n, truth[n])[0]
        e0 = 1000 * np.hypot(*(np.array(o["xyz"][:2]) - p_true[:2]))
        if near is None:
            print(f"close-up over {n}: nothing detected"); ok = False; continue
        e1 = 1000 * np.hypot(*(np.array(near["xyz"][:2]) - p_true[:2]))
        ez = 1000 * (near["xyz"][2] - p_true[2])
        print(f"close-up over {n:<14} {near['cls']:<7} xy error {e0:5.1f} -> {e1:4.1f} mm, z {ez:+5.1f} mm, "
              f"flatness {near['flatness_mm']:.1f} mm, seal_ok {near['seal_ok']}, complete {near['complete']}")
        ok &= near["cls"] == OBJ[n]["class"] and e1 < 8.0 and abs(ez) < 5.0
    m.joints(look)
    print("PERCEPTION LIVE TEST", "PASSED" if ok else "FAILED")
    node.destroy_node(); rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
