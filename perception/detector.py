"""Bin-object detection: YOLO (ONNX, OpenCV DNN) + depth -> 3D grasp point, surface normal, yaw, size, seal check.

    det = Detector()                         # loads perception/bin_yolo.onnx
    objs = det(rgb, depth, q)                # list of dicts, world frame (see grasp() for the fields)

Grasp from depth, per YOLO box:
  1. the depth pixels in the box -> 3D points (world); the bin floor (and anything below it) is dropped;
  2. pixels of the gripper (inside the near clip, or far above any object) are occluders, not object; the
     object's level = median height in the central part of the box; the top surface = the connected region of
     pixels near that level that touches the box centre (so a taller neighbour inside the same box is not taken);
  3. grasp point = centroid of the top surface (height: where the cup lip touches first); normal and flatness from a plane fit within the cup radius
     (20 mm) around it; yaw and top-face size from the minimum-area rectangle of the top surface;
  4. seal_ok: the plane fit residual under the cup is small enough for the Ø40 bellows (curved tops like fruit and
     lying bottles still seal on the bellows, flatness is reported so the task can rank picks).
"""
import json, os
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
import camera as C  # noqa: E402

CLASSES = ["box", "can", "bottle", "fruit", "steel"]
CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
SRC = CELL["source_bin"]
FLOOR_Z = SRC["center"][2]
CUP_R = 0.020
BAND = {"box": 0.008, "steel": 0.008, "can": 0.008, "bottle": 0.012, "fruit": 0.015}


class Yolo:
    def __init__(self, path=os.path.join(HERE, "bin_yolo.onnx"), imgsz=(480, 640), conf=0.35):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.h, self.w = imgsz
        self.conf = conf

    def __call__(self, rgb, iou=0.5):
        """[(x0, y0, x1, y1, class, score)] in image pixels."""
        H, W = rgb.shape[:2]
        s = min(self.w / W, self.h / H); nw, nh = int(round(W * s)), int(round(H * s))
        px, py = (self.w - nw) // 2, (self.h - nh) // 2
        canvas = np.full((self.h, self.w, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        self.net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=False))     # trained on RGB
        out = self.net.forward()[0]
        out = out.T if out.shape[0] < out.shape[1] else out                          # (N, 4 + classes)
        cls, score = out[:, 4:].argmax(1), out[:, 4:].max(1)
        k = score >= self.conf
        if not k.any():
            return []
        b, cls, score = out[k, :4], cls[k], score[k]
        x0, y0 = (b[:, 0] - b[:, 2] / 2 - px) / s, (b[:, 1] - b[:, 3] / 2 - py) / s
        boxes = np.stack([x0, y0, b[:, 2] / s, b[:, 3] / s], 1)
        keep = np.array(cv2.dnn.NMSBoxesBatched(boxes.tolist(), score.tolist(), cls.tolist(), 0.0, iou)).reshape(-1)
        return [(float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 0] + boxes[i, 2]),
                 float(boxes[i, 1] + boxes[i, 3]), CLASSES[int(cls[i])], float(score[i])) for i in keep]


def grasp(box, cls, depth, T_cam):
    """3D grasp of one detection, or None if the depth does not show an object there.

    Returns dict(xyz (world), normal, yaw (rad, long side of the top face), top_size (m, long, short),
                 height (top above the bin floor, m), flatness_mm, seal_ok, n_px,
                 complete (not cut by the image border, < 3 % hidden by the gripper), occluded (fraction))."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, C.W - 1), min(y1, C.H - 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    d = depth[y0:y1 + 1, x0:x1 + 1].astype(np.float64)
    vv, uu = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    ok = np.isfinite(d) & (d > 0.1)
    P = np.full(d.shape + (3,), np.nan)
    P[ok] = C.backproject(uu[ok], vv[ok], d[ok], T_cam)
    z = P[..., 2]
    # occluders: the gripper (inside the near clip: -inf, or far above any object), not the object itself
    occl = (np.isinf(d) & (d < 0)) | (ok & (z > FLOOR_Z + 0.20))
    ok &= ~occl & (z > FLOOR_Z + 0.006)                             # not the gripper, not the bin floor
    if ok.sum() < 10:
        return None
    hgt, wid = d.shape
    cy0, cy1, cx0, cx1 = int(0.35 * hgt), int(0.65 * hgt) + 1, int(0.35 * wid), int(0.65 * wid) + 1
    centre = ok[cy0:cy1, cx0:cx1]
    if centre.sum() < 3:
        return None
    zref = np.median(z[cy0:cy1, cx0:cx1][centre])                  # the object's level at the box centre
    top = ok & (z > zref - BAND[cls]) & (z < zref + 0.03)
    n, lab = cv2.connectedComponents(top.astype(np.uint8))
    if n < 2:
        return None
    ids = lab[cy0:cy1, cx0:cx1][top[cy0:cy1, cx0:cx1]]
    keep = np.bincount(ids).argmax() if len(ids) else np.bincount(lab[top]).argmax()
    S = P[lab == keep]
    if len(S) < 8:
        return None
    g = S.mean(0)
    near = S[np.linalg.norm(S[:, :2] - g[:2], axis=1) < CUP_R]
    if len(near) < 6:
        near = S
    g[2] = np.percentile(near[:, 2], 90)                           # where the cup lip touches first
    c = near.mean(0)
    _, sv, vt = np.linalg.svd(near - c)
    normal = vt[2] if vt[2, 2] > 0 else -vt[2]
    flat = float(np.sqrt(np.mean(((near - c) @ normal) ** 2)) * 1000)
    border = min(x0, y0, C.W - 1 - x1, C.H - 1 - y1) < 3
    occl_frac = float(occl.mean())
    (rx, ry), (rw, rh), ang = cv2.minAreaRect((S[:, :2] * 1000).astype(np.float32))
    yaw = np.deg2rad(ang) if rw >= rh else np.deg2rad(ang + 90)
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2                        # a rectangle's yaw is defined mod 180 deg
    return dict(xyz=g.tolist(), normal=normal.tolist(), yaw=float(yaw),
                top_size=[max(rw, rh) / 1000, min(rw, rh) / 1000], height=float(g[2] - FLOOR_Z),
                flatness_mm=flat, seal_ok=bool(flat < 3.0), n_px=int(len(S)),
                complete=bool(not border and occl_frac < 0.03), occluded=occl_frac)


def in_source_bin(xyz, margin=0.0):
    return (abs(xyz[0] - SRC["center"][0]) < SRC["inner"][0] / 2 + margin and
            abs(xyz[1] - SRC["center"][1]) < SRC["inner"][1] / 2 + margin)


class Detector:
    def __init__(self, path=os.path.join(HERE, "bin_yolo.onnx"), conf=0.35):
        self.yolo = Yolo(path, conf=conf)

    def __call__(self, rgb, depth, q):
        return self.all(rgb, depth, q)[0]

    def all(self, rgb, depth, q):
        """(objects in the source bin with their grasp, [other YOLO boxes: (box, cls, score)] e.g. parts already in
        the class bins)."""
        T = C.cam_pose(q)
        out, other = [], []
        for x0, y0, x1, y1, cls, score in self.yolo(rgb):
            g = grasp((x0, y0, x1, y1), cls, depth, T)
            if g is None or not in_source_bin(g["xyz"]):
                other.append(([x0, y0, x1, y1], cls, score))
                continue
            out.append(dict(cls=cls, score=score, box=[x0, y0, x1, y1], **g))
        return out, other


def draw(rgb, objs, tags=None, title=None, other=()):
    """Debug image (BGR): boxes, class, score, grasp point and yaw.
    tags {object index: (label, BGR colour)}: a thick frame and a label (the sorter's next pick, a part left in the
    bin); title: a line across the top (default: how many parts were detected); other: YOLO boxes outside the
    source bin or without a grasp [(box, cls, score)], drawn thin and grey (e.g. parts already sorted)."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    tags = tags or {}
    for (x0, y0, x1, y1), cls, score in other:
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (150, 150, 150), 1)
        cv2.putText(img, cls, (x0 + 2, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (190, 190, 190), 1, cv2.LINE_AA)
    col = {"box": (60, 140, 230), "can": (40, 40, 220), "bottle": (220, 120, 30), "fruit": (40, 180, 60),
           "steel": (170, 170, 170)}
    for o in objs:
        x0, y0, x1, y1 = (int(v) for v in o["box"])
        cv2.rectangle(img, (x0, y0), (x1, y1), col[o["cls"]], 2)
        cv2.putText(img, f'{o["cls"]} {o["score"]:.2f}', (x0 + 2, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    col[o["cls"]], 1, cv2.LINE_AA)
        if "uv" in o:
            u, v = o["uv"]
            cv2.drawMarker(img, (int(u), int(v)), (255, 255, 255), cv2.MARKER_CROSS, 10, 2)
    for i, (label, c) in tags.items():
        x0, y0, x1, y1 = (int(v) for v in objs[i]["box"])
        cv2.rectangle(img, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), c, 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y1 + 20 if y1 + 24 < img.shape[0] else y0 - 22
        lx = int(np.clip(x0, 8, img.shape[1] - tw - 8))                  # the label stays inside the image
        cv2.rectangle(img, (lx - 4, ty - th - 5), (lx + tw + 4, ty + 5), c, -1)
        cv2.putText(img, label, (lx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    title = title or f"YOLO: {len(objs)} part{'s' if len(objs) != 1 else ''} detected"
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (24, 24, 24), -1)
    cv2.putText(img, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    return img
