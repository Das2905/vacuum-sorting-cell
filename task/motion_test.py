"""Motion-planning test on the running cell (launch/sim.launch.py, moveit:=true).

    ./run.sh python task/motion_test.py

1. planning scene: statics + every object in the source bin (their Gazebo poses);
2. OMPL: HOME -> 0.15 m above each sorting bin (cup turned on the way) -> HOME; plan and motion time, final
   cup-face error (from the measured joints);
3. Pilz LIN: above an object -> straight down to 2 cm above its top -> back up; deviation of the planned path
   from the straight line;
4. a goal inside the source table must be refused.
"""
import json, os, sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task")); sys.path.insert(0, os.path.join(ROOT, "description"))
import gzcli, scene  # noqa: E402
from kinematics import JOINTS, fk, ik_top_down  # noqa: E402
from motion import Motion  # noqa: E402
from urdf import HOME  # noqa: E402

CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
MZ = CELL["mount"][2]


def main():
    rclpy.init()
    node = Node("motion_test", parameter_overrides=[Parameter("use_sim_time", value=True)])
    m = Motion(node)
    ok = True
    home = np.array([HOME[j] for j in JOINTS])

    P = gzcli.poses()
    objs = [scene.object_collision(o["name"], o["class"], o["size"], P[o["name"]][1] + [P[o["name"]][2]])
            for o in CELL["objects"] if o["name"] in P]
    print("scene:", "ok" if scene.apply(node, scene.static_objects() + objs) else "FAILED",
          f"({len(CELL['statics'])} statics + {len(objs)} objects)")

    print(f"\n{'move':<26}{'result':<22}{'plan s':>7}{'move s':>8}{'tcp err mm':>11}")
    for k, (cls, b) in enumerate(CELL["bins"].items()):
        tgt = np.array([b["center"][0], b["center"][1], b["center"][2] + b["depth"] + 0.15 - MZ])
        q = ik_top_down(tgt, seed=m.current())
        q[6] = [np.pi / 2, -np.pi / 2, np.pi / 4, 0.0][k]               # the cup turns during the move
        r = m.joints(q)
        err = 1000 * np.linalg.norm(m.tcp() - tgt) if r.ok else float("nan")
        print(f"{'HOME -> above ' + cls + ' bin':<26}{r.code:<22}{r.plan_s:7.2f}{r.motion_s:8.2f}{err:11.2f}")
        ok &= r.ok and err < 2.0
        r = m.joints(home)
        print(f"{'  -> HOME':<26}{r.code:<22}{r.plan_s:7.2f}{r.motion_s:8.2f}")
        ok &= r.ok

    # Pilz LIN straight down and up over the biggest box
    box = max((o for o in CELL["objects"] if o["class"] == "box"), key=lambda o: o["size"][0] * o["size"][1])
    p = np.array(P[box["name"]][1]); top = p[2] + box["size"][2] / 2 - MZ
    above, near = [p[0], p[1], top + 0.12], [p[0], p[1], top + 0.02]
    r = m.joints(ik_top_down(above, seed=m.current()))
    print(f"{'HOME -> above ' + box['name']:<26}{r.code:<22}{r.plan_s:7.2f}{r.motion_s:8.2f}")
    ok &= r.ok
    for name, tgt in (("LIN down 0.10 m", near), ("LIN up 0.10 m", above)):
        r = m.lin(tgt)
        dev = float("nan")
        if r.ok:
            pts = r.traj.joint_trajectory
            idx = [pts.joint_names.index(j) for j in JOINTS[:6]]
            xy = np.array([fk(np.r_[np.array(pt.positions)[idx], 0.0])["tcp"][:3, 3] for pt in pts.points])
            dev = 1000 * np.abs(xy[:, :2] - np.array(tgt[:2])).max()
        err = 1000 * np.linalg.norm(m.tcp() - tgt) if r.ok else float("nan")
        print(f"{name:<26}{r.code:<22}{r.plan_s:7.2f}{r.motion_s:8.2f}{err:11.2f}   off-line max {dev:.2f} mm")
        ok &= r.ok and err < 2.0 and dev < 1.0

    # an obstacle on the direct path: Pilz PTP (straight joint interpolation) must fail, OMPL must go around it
    r = m.joints(home); ok &= r.ok
    b = CELL["bins"]["box"]
    q_box = ik_top_down([b["center"][0], b["center"][1], b["center"][2] + b["depth"] + 0.15 - MZ], seed=home)
    rf = m.joints(q_box, pipeline="pilz", planner="PTP", plan_only=True)  # the direct path is fine without the block
    print(f"{'free: Pilz PTP':<26}{rf.code:<22}{rf.plan_s:7.2f}   (must succeed)")
    ok &= rf.ok
    mid = fk(0.5 * (home + q_box))["tcp"][:3, 3]                     # tcp half-way along the direct path
    blocker = scene.box("blocker", [mid[0], mid[1], mid[2] + MZ], [0.2, 0.2, 0.2])
    scene.apply(node, [blocker])
    rp = m.joints(q_box, pipeline="pilz", planner="PTP", plan_only=True)
    print(f"{'blocked: Pilz PTP':<26}{rp.code:<22}{rp.plan_s:7.2f}   (must fail)")
    ro = m.joints(q_box)
    clear = float("nan")
    if ro.ok:                                                         # closest approach of the cup to the block
        jt = ro.traj.joint_trajectory
        idx = [jt.joint_names.index(j) for j in JOINTS]
        tcp = np.array([fk(np.array(pt.positions)[idx])["tcp"][:3, 3] for pt in jt.points])
        clear = 1000 * (np.abs(tcp - mid).max(axis=1) - 0.1).min()
    print(f"{'blocked: OMPL':<26}{ro.code:<22}{ro.plan_s:7.2f}{ro.motion_s:8.2f}   cup clears block by {clear:.0f} mm")
    ok &= (not rp.ok) and ro.ok and clear > 0
    scene.apply(node, [scene.remove("blocker")])
    r = m.joints(home); ok &= r.ok

    # a goal inside the table must be refused
    q_bad = ik_top_down([0.72, 0.0, -0.05], seed=m.current())
    r = m.joints(q_bad, plan_only=True)
    print(f"{'goal inside the table':<26}{r.code:<22}  (must fail)")
    ok &= not r.ok

    r = m.joints(home)
    ok &= r.ok
    print("\nMOTION TEST", "PASSED" if ok else "FAILED")
    node.destroy_node(); rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
