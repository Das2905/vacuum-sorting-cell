"""The "look" pose: where the wrist camera sees the whole source bin, with the gripper out of the picture.

The camera sits 67.5 mm beside the tool axis, so the gripper always covers part of the image (bottom); the covered
pixels depend only on the rotary-stage angle, not on the arm pose.

    ./run.sh python perception/look_pose.py capture   # gripper masks at 8 stage angles (needs the running cell)
    ./run.sh python perception/look_pose.py search    # best look pose -> perception/look_pose.json

search: over cup-face positions above the bin (tool down, wrist 3 = 0) and the 8 stage angles, keep the poses where
the projected bin rim lies inside the image (8 px margin) and clear of the dilated gripper mask; pick the one with
the biggest bin in the image (best resolution).
"""
import json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "task")); sys.path.insert(0, os.path.join(ROOT, "description"))
import camera as C  # noqa: E402
from kinematics import JOINTS, ik_top_down  # noqa: E402

MASKS = os.path.join(HERE, "gripper_masks.npz")
LOOK = os.path.join(HERE, "look_pose.json")
CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
ANGLES = np.deg2rad([-135, -90, -45, 0, 45, 90, 135, 179])      # +-180 is just outside the joint limit


def bin_corners(margin=0.0):
    s = CELL["source_bin"]
    cx, cy, z0 = s["center"]
    ix, iy = np.array(s["inner"]) / 2 + margin
    return np.array([[cx + a * ix, cy + b * iy, z] for z in (z0, z0 + s["depth"])
                     for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def capture():
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from frames import Frames
    from motion import Motion
    from urdf import HOME
    rclpy.init()
    n = Node("look_capture", parameter_overrides=[Parameter("use_sim_time", value=True)])
    m, fr = Motion(n), Frames(n)
    home = np.array([HOME[j] for j in JOINTS])
    masks = []
    for a in ANGLES:
        q = home.copy(); q[6] = a
        r = m.joints(q, pipeline="pilz", planner="PTP")
        assert r.ok, r.code
        t = n.get_clock().now().nanoseconds * 1e-9
        f = fr.grab(after=t + 0.2)
        masks.append(~(f.depth > 0.30))                 # gripper parts: closer than 0.30 m or inside the near clip
        print(f"stage {np.rad2deg(a):6.0f} deg: gripper covers {100 * masks[-1].mean():5.1f} % of the image")
    m.joints(home, pipeline="pilz", planner="PTP")
    np.savez_compressed(MASKS, angles=ANGLES, masks=np.array(masks))
    print("wrote", MASKS)


def search():
    d = np.load(MASKS)
    kern = np.ones((17, 17), np.uint8)
    masks = [cv2.dilate(mk.astype(np.uint8), kern) > 0 for mk in d["masks"]]
    rim = bin_corners(margin=0.012)[4:]                 # outer edge of the rim (top of the walls)
    floor = bin_corners()[:4]
    best = None
    seed = None
    for x in np.arange(0.45, 1.00, 0.025):
        for y in np.arange(-0.30, 0.301, 0.025):
            for z in np.arange(0.40, 0.95, 0.025):
                q = ik_top_down([x, y, z], seed=seed)
                if q is None:
                    continue
                seed = q
                T = C.cam_pose(q)
                uv, depth = C.project(np.r_[rim, floor], T)
                if (depth <= 0.1).any() or (uv < 8).any() or (uv[:, 0] > C.W - 9).any() or (uv[:, 1] > C.H - 9).any():
                    continue
                poly = np.zeros((C.H, C.W), np.uint8)
                cv2.fillConvexPoly(poly, cv2.convexHull(uv.astype(np.int32)), 1)
                area = int(poly.sum())
                for a, mk in zip(d["angles"], masks):
                    if (poly.astype(bool) & mk).any():
                        continue
                    if best is None or area > best["area_px"]:
                        qq = q.copy(); qq[6] = a
                        best = dict(q=qq.tolist(), tcp=[float(x), float(y), float(z)], stage_deg=float(np.rad2deg(a)),
                                    area_px=area, cam=T[:3, 3].tolist())
    if best is None:
        sys.exit("no look pose found")
    best["joints"] = JOINTS
    best["bin_px_per_mm"] = float(np.sqrt(best["area_px"] / ((CELL["source_bin"]["inner"][0] + 0.024) *
                                                           (CELL["source_bin"]["inner"][1] + 0.024) * 1e6)))
    json.dump(best, open(LOOK, "w"), indent=1)
    print(f"look pose: cup face at {np.round(best['tcp'], 3)} (base), stage {best['stage_deg']:.0f} deg, camera at "
          f"{np.round(best['cam'], 3)} (world), bin {best['area_px']} px ({100 * best['area_px'] / (C.W * C.H):.0f} % of "
          f"the image, ~{best['bin_px_per_mm']:.2f} px/mm at the rim)")


if __name__ == "__main__":
    {"capture": capture, "search": search}[sys.argv[1]]()
