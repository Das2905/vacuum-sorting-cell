"""Auto-labelled YOLO dataset from the running cell (no hand labelling).

    ./run.sh python perception/capture_dataset.py [--layouts 100] [--views 4] [--out out/dataset]

For each layout: a random subset of the 12 objects (3-12) is teleported into a fresh, non-overlapping layout in
the source bin (the rest is parked out of sight); the arm takes the look pose (overview), a jittered overview
(cup face +-6 cm, height +-8 cm) and close-ups with the camera over a random object (cup face 0.22-0.40 m above the
robot base), with random stage angles, so some images show the gripper over the bin. Each image is labelled
from Gazebo's ground truth: points sampled on every object's surface are projected into the image and kept only
where the depth image agrees (+-1.5 cm), so hidden parts (other objects, the gripper, the bin wall, the image
border) do not count; the box is the extent of the visible points; objects with < 35 % of their full box visible
are dropped. Every 5th layout goes to the validation set.

Output (YOLO format): <out>/images/{train,val}/*.jpg, <out>/labels/{train,val}/*.txt, <out>/data.yaml, plus
<out>/depth/{train,val}/*.png (16-bit, mm) and <out>/meta.jsonl (joints, object poses, boxes) for the perception test.
"""
import argparse, json, os, sys
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, "task"), os.path.join(ROOT, "worlds")):
    sys.path.insert(0, p)
import camera as C  # noqa: E402
import gzcli  # noqa: E402
from build_world import BIN_WALL, SRC, TABLE_Z, footprint, overlap, place  # noqa: E402
from frames import Frames  # noqa: E402
from kinematics import ik_top_down  # noqa: E402
from motion import Motion  # noqa: E402

CLASSES = ["box", "can", "bottle", "fruit", "steel"]
CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
OBJ = {o["name"]: o for o in CELL["objects"]}
LOOK = json.load(open(os.path.join(HERE, "look_pose.json")))
STAGE = np.deg2rad([-135, -90, -45, 0, 45, 90, 135, 179])


# --- object surface points (object frame) -------------------------------------------------------------------------
def surface_points(cls, size, n=900, rng=np.random.default_rng(0)):
    s = np.array(size, float)
    if cls in ("box", "steel"):
        areas = np.array([s[1] * s[2], s[1] * s[2], s[0] * s[2], s[0] * s[2], s[0] * s[1], s[0] * s[1]])
        face = rng.choice(6, n, p=areas / areas.sum())
        P = rng.uniform(-0.5, 0.5, (n, 3)) * s
        ax = face // 2
        P[np.arange(n), ax] = np.where(face % 2, 0.5, -0.5) * s[ax]
        return P
    if cls == "fruit":
        v = rng.normal(size=(n, 3))
        return v / np.linalg.norm(v, axis=1, keepdims=True) * s[0] / 2
    if cls == "can":                                    # axis z
        r, h, axis = s[0] / 2, s[2], 2
    else:                                               # bottle lying: axis x
        r, h, axis = s[1] / 2, s[0], 0
    a = rng.uniform(0, 2 * np.pi, n)
    t = rng.uniform(-h / 2, h / 2, n)
    side = np.c_[r * np.cos(a), r * np.sin(a)]
    cap = rng.random(n) < (r / (r + h))                 # share of points on the two end caps
    rr = r * np.sqrt(rng.random(n))
    side[cap] = np.c_[rr * np.cos(a), rr * np.sin(a)][cap]
    t[cap] = np.where(rng.random(cap.sum()) < 0.5, -h / 2, h / 2)
    P = np.zeros((n, 3))
    other = [i for i in range(3) if i != axis]
    P[:, axis], P[:, other[0]], P[:, other[1]] = t, side[:, 0], side[:, 1]
    return P


PTS = {k: surface_points(o["class"], o["size"]) for k, o in OBJ.items()}


def world_points(name, pose):
    x, y, z, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return PTS[name] @ R.T + [x, y, z]


def label(depth, T_cam, poses, tol=0.015, min_frac=0.35):
    """YOLO labels [(cls, cx, cy, w, h)] (normalised) and pixel boxes from depth-tested surface points."""
    out = []
    for name, pose in poses.items():
        uv, z = C.project(world_points(name, pose), T_cam)
        front = z > 0.1
        allb = uv[front]
        if len(allb) == 0:
            continue
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inside = front & (u >= 0) & (u < C.W) & (v >= 0) & (v < C.H)
        vis = np.zeros(len(z), bool)
        d = depth[v[inside], u[inside]]
        vis[inside] = np.isfinite(d) & (np.abs(d - z[inside]) < tol)
        if vis.sum() < 15:
            continue
        x0, y0 = uv[vis].min(0); x1, y1 = uv[vis].max(0)
        fx0, fy0 = allb.min(0); fx1, fy1 = allb.max(0)
        if (x1 - x0) * (y1 - y0) < min_frac * (fx1 - fx0) * (fy1 - fy0):
            continue
        x0, y0, x1, y1 = max(x0 - 1, 0), max(y0 - 1, 0), min(x1 + 1, C.W - 1), min(y1 + 1, C.H - 1)
        out.append(dict(name=name, cls=CLASSES.index(OBJ[name]["class"]), box=[float(x0), float(y0), float(x1), float(y1)]))
    return out


# --- layouts --------------------------------------------------------------------------------------------------------
def random_layout(rng):
    names = list(OBJ)
    rng.shuffle(names)
    names = names[:rng.integers(3, len(names) + 1)]
    names.sort(key=lambda k: -np.prod(OBJ[k]["size"][:2]))          # big footprints first
    floor_z = TABLE_Z + BIN_WALL
    placed, poses = [], {}
    for k in names:
        o = OBJ[k]
        poly0 = footprint(o["class"], o["size"])
        for _ in range(500):
            yaw = float(rng.uniform(-np.pi, np.pi))
            x = SRC["center"][0] + rng.uniform(-SRC["inner"][0] / 2, SRC["inner"][0] / 2)
            y = SRC["center"][1] + rng.uniform(-SRC["inner"][1] / 2, SRC["inner"][1] / 2)
            P = place(poly0, x, y, yaw)
            if ((np.abs(P[:, 0] - SRC["center"][0]) < SRC["inner"][0] / 2 - 0.01).all() and
                    (np.abs(P[:, 1] - SRC["center"][1]) < SRC["inner"][1] / 2 - 0.01).all() and
                    not any(overlap(P, Q, 0.012) for Q in placed)):
                placed.append(P)
                poses[k] = (x, y, floor_z + o["size"][2] / 2 + 0.002, yaw)
                break
    parked = {k: (-2.5 + 0.3 * i, 2.5, OBJ[k]["size"][2] / 2 + 0.002, 0.0)
              for i, k in enumerate(n for n in OBJ if n not in poses)}
    return poses, parked


def wait(node, s):
    t = node.get_clock().now().nanoseconds * 1e-9
    while node.get_clock().now().nanoseconds * 1e-9 < t + s:
        rclpy.spin_once(node, timeout_sec=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", type=int, default=100)
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "dataset"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    for sub in ("images/train", "images/val", "labels/train", "labels/val", "depth/train", "depth/val"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    rclpy.init()
    node = Node("capture_dataset", parameter_overrides=[Parameter("use_sim_time", value=True)])
    m, fr = Motion(node, vel=0.8, acc=0.6), Frames(node)
    rng = np.random.default_rng(a.seed)
    look = np.array(LOOK["q"])
    meta = open(os.path.join(a.out, "meta.jsonl"), "w")
    import scene
    scene.apply(node, [scene.remove(n) for n in OBJ])                     # no stale object shapes in MoveIt
    n_img, n_box = 0, np.zeros(len(CLASSES), int)
    for k in range(a.layouts):
        m.joints(look, pipeline="pilz", planner="PTP")
        for attempt in range(5):
            poses, parked = random_layout(rng)
            # park everything first: placing objects one by one onto spots that others still occupy tips them over
            gzcli.set_poses({n: (-2.5 + 0.3 * i, 2.5, OBJ[n]["size"][2] / 2 + 0.002, 0.0) for i, n in enumerate(OBJ)})
            wait(node, 0.3)
            gzcli.set_poses(poses)
            wait(node, 1.0)                                                 # let them settle
            P = gzcli.poses()
            truth = {n: P[n][1] + [P[n][2]] for n in poses}                 # settled poses
            if all(abs(truth[n][2] - poses[n][2]) < 0.01 for n in poses):   # nothing tipped over or fell
                break
        else:
            continue
        split = "val" if k % 5 == 4 else "train"
        for v in range(a.views):
            if v == 0:
                q = look
            elif v == 1:                                                    # jittered overview
                tcp = np.array(LOOK["tcp"]) + [rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), rng.uniform(-0.08, 0.08)]
                q = ik_top_down(tcp, seed=look)
            else:                                                           # close-up over a random object
                tgt = truth[rng.choice(list(truth))]
                q = C.closeup(tgt[:2] + rng.uniform(-0.03, 0.03, 2), rng.uniform(0.22, 0.40), look)
            if q is None:
                continue
            if v > 0:
                q[6] = rng.choice(STAGE)
            r = m.joints(q, pipeline="pilz", planner="PTP")
            if not r.ok:
                continue
            f = fr.grab(after=node.get_clock().now().nanoseconds * 1e-9 + 0.15)
            labels = label(f.depth, C.cam_pose(f.q), truth)
            name = f"l{k:03d}_v{v}"
            cv2.imwrite(os.path.join(a.out, "images", split, name + ".jpg"), cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            dmm = np.where(np.isfinite(f.depth) & (f.depth > 0), np.clip(f.depth * 1000, 0, 65535), 0).astype(np.uint16)
            cv2.imwrite(os.path.join(a.out, "depth", split, name + ".png"), dmm)          # mm, 0 = no depth
            with open(os.path.join(a.out, "labels", split, name + ".txt"), "w") as fl:
                for L in labels:
                    x0, y0, x1, y1 = L["box"]
                    fl.write(f"{L['cls']} {(x0 + x1) / 2 / C.W:.6f} {(y0 + y1) / 2 / C.H:.6f} "
                             f"{(x1 - x0) / C.W:.6f} {(y1 - y0) / C.H:.6f}\n")
                    n_box[L["cls"]] += 1
            meta.write(json.dumps(dict(image=f"{split}/{name}.jpg", q=f.q.tolist(), truth=truth, labels=labels)) + "\n")
            meta.flush()
            n_img += 1
        print(f"layout {k + 1}/{a.layouts}: {len(poses)} objects, {n_img} images, boxes per class "
              f"{dict(zip(CLASSES, n_box.tolist()))}", flush=True)
    with open(os.path.join(a.out, "data.yaml"), "w") as fy:
        fy.write(f"path: {a.out}\ntrain: images/train\nval: images/val\nnames:\n" +
                 "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    # put the original layout back
    gzcli.set_poses({n: tuple(o["pose"]) for n, o in OBJ.items()})
    m.joints(look, pipeline="pilz", planner="PTP")
    print("done:", n_img, "images")
    node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
