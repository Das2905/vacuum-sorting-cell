"""Offline perception test on the validation images of the auto-labelled dataset (ground truth from Gazebo).

    ./run.sh python perception/perception_test.py [--data out/dataset_v2] [--gt-boxes] [--split val]

--gt-boxes: grasp estimation only, on the labelled boxes (tests the depth part alone).
default   : the full pipeline (YOLO + depth): precision / recall per class (IoU >= 0.5), then grasp errors of the
            matched detections. Grasp truth: the centre of the object's top (box/steel/can: top face; lying bottle:
            top line; fruit: top of the sphere); yaw truth: direction of the long side (mod 180 deg; square boxes
            mod 90 deg; cans and fruit have none).
Writes out/perception_test_<mode>.json and out/perception_examples.png (detections on 4 images).
"""
import argparse, json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import camera as C  # noqa: E402
from detector import CLASSES, Yolo, draw, grasp, in_source_bin  # noqa: E402

CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
OBJ = {o["name"]: o for o in CELL["objects"]}


def truth_grasp(name, pose):
    o = OBJ[name]; s = o["size"]; x, y, z, yaw = pose
    top = {"box": s[2] / 2, "steel": s[2] / 2, "can": s[2] / 2, "bottle": s[1] / 2, "fruit": s[0] / 2}[o["class"]]
    if o["class"] in ("can", "fruit"):
        tyaw, period = None, None
    else:
        tyaw = yaw if s[0] >= s[1] else yaw + np.pi / 2
        period = np.pi / 2 if abs(s[0] - s[1]) < 1e-3 else np.pi
    return np.array([x, y, z + top]), tyaw, period


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "out", "dataset_v2"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--gt-boxes", action="store_true")
    a = ap.parse_args()
    yolo = None if a.gt_boxes else Yolo()
    rows = [json.loads(l) for l in open(os.path.join(a.data, "meta.jsonl"))]
    rows = [r for r in rows if r["image"].startswith(a.split + "/")]
    tp, fp, fn = (dict.fromkeys(CLASSES, 0) for _ in range(3))
    err = []                                       # (class, xy mm, z mm, yaw deg or nan, view)
    examples = []
    for r in rows:
        rgb = cv2.cvtColor(cv2.imread(os.path.join(a.data, "images", r["image"])), cv2.COLOR_BGR2RGB)
        dmm = cv2.imread(os.path.join(a.data, "depth", r["image"].replace(".jpg", ".png")), cv2.IMREAD_UNCHANGED)
        depth = np.where(dmm > 0, dmm / 1000.0, np.nan).astype(np.float32)
        T = C.cam_pose(np.array(r["q"]))
        gts = r["labels"]
        view = "overview" if r["image"].endswith(("_v0.jpg", "_v1.jpg")) else "close-up"
        if a.gt_boxes:
            dets = [(*g["box"], CLASSES[g["cls"]], 1.0, g["name"]) for g in gts]
        else:
            dets, used = [], set()
            for x0, y0, x1, y1, cls, sc in yolo(rgb):
                best, bi = 0.5, None
                for k, g in enumerate(gts):
                    v = iou((x0, y0, x1, y1), g["box"])
                    if k not in used and CLASSES[g["cls"]] == cls and v >= best:
                        best, bi = v, k
                if bi is None:
                    fp[cls] += 1
                    dets.append((x0, y0, x1, y1, cls, sc, None))
                else:
                    used.add(bi); tp[cls] += 1
                    dets.append((x0, y0, x1, y1, cls, sc, gts[bi]["name"]))
            for k, g in enumerate(gts):
                if k not in used:
                    fn[CLASSES[g["cls"]]] += 1
        shown = []
        for x0, y0, x1, y1, cls, sc, name in dets:
            g = grasp((x0, y0, x1, y1), cls, depth, T)
            if g is None:
                continue
            uv, _ = C.project([g["xyz"]], T)
            shown.append(dict(cls=cls, score=sc, box=[x0, y0, x1, y1], uv=uv[0].tolist()))
            if name is None or not in_source_bin(g["xyz"]):
                continue
            p, tyaw, period = truth_grasp(name, r["truth"][name])
            e = np.array(g["xyz"]) - p
            ye = np.nan
            if tyaw is not None:
                ye = abs((g["yaw"] - tyaw + period / 2) % period - period / 2)
            err.append((cls, 1000 * np.hypot(e[0], e[1]), 1000 * e[2], np.rad2deg(ye),
                        view if g["complete"] else "incomplete"))
        if len(examples) < 4 and r["image"].endswith(("_v0.jpg", "_v2.jpg")):
            examples.append(draw(rgb, shown))
    res = {"images": len(rows), "mode": "gt_boxes" if a.gt_boxes else "yolo"}
    if not a.gt_boxes:
        res["detection"] = {c: dict(precision=tp[c] / max(tp[c] + fp[c], 1), recall=tp[c] / max(tp[c] + fn[c], 1),
                                    tp=tp[c], fp=fp[c], fn=fn[c]) for c in CLASSES}
        print(f"{'class':<8}{'precision':>10}{'recall':>8}{'tp':>6}{'fp':>5}{'fn':>5}")
        for c, d in res["detection"].items():
            print(f"{c:<8}{d['precision']:10.3f}{d['recall']:8.3f}{d['tp']:6d}{d['fp']:5d}{d['fn']:5d}")
    n_all = len(err)
    inc = [e for e in err if e[4] == "incomplete"]
    err = [e for e in err if e[4] != "incomplete"]                 # the task only picks complete detections
    if inc:
        I = np.array([e[1] for e in inc])
        print(f"incomplete detections (image border / gripper): {len(inc)} of {n_all}, xy error median "
              f"{np.median(I):.1f} mm (not used for picking)")
    res["incomplete"] = len(inc)
    E = np.array([e[1:4] for e in err], float)
    cls_ = np.array([e[0] for e in err]); views = np.array([e[4] for e in err])
    print(f"\ngrasp errors, complete detections ({len(err)} objects)          xy mm: median  p95 |  z mm: median  p95 | yaw deg: median  p95")
    res["grasp"] = {}
    for key, sel in [(c, cls_ == c) for c in CLASSES] + [("overview", views == "overview"),
                                                         ("close-up", views == "close-up"), ("all", cls_ != "")]:
        if not sel.any():
            continue
        xy, zz, yy = E[sel, 0], np.abs(E[sel, 1]), E[sel, 2]
        yy = yy[np.isfinite(yy)]
        row = dict(n=int(sel.sum()), xy_median=float(np.median(xy)), xy_p95=float(np.percentile(xy, 95)),
                   z_median=float(np.median(zz)), z_p95=float(np.percentile(zz, 95)),
                   yaw_median=float(np.median(yy)) if len(yy) else None,
                   yaw_p95=float(np.percentile(yy, 95)) if len(yy) else None)
        res["grasp"][key] = row
        ys = f"{row['yaw_median']:8.1f} {row['yaw_p95']:5.1f}" if len(yy) else f"{'-':>8} {'-':>5}"
        print(f"  {key:<10} n={row['n']:<4}{'':17}{row['xy_median']:6.1f} {row['xy_p95']:5.1f} |"
              f"{row['z_median']:13.1f} {row['z_p95']:5.1f} |{ys}")
    json.dump(res, open(os.path.join(ROOT, "out", f"perception_test_{res['mode']}.json"), "w"), indent=1)
    if examples:
        while len(examples) < 4:
            examples.append(np.zeros_like(examples[0]))
        grid = np.vstack([np.hstack(examples[:2]), np.hstack(examples[2:4])])
        cv2.imwrite(os.path.join(ROOT, "out", "perception_examples.png"), cv2.resize(grid, None, fx=0.6, fy=0.6))


if __name__ == "__main__":
    main()
