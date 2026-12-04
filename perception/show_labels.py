"""Draw YOLO labels on dataset images and tile them: python perception/show_labels.py <dataset> <out.png> [n] [split]"""
import glob, os, sys
import cv2, numpy as np

CLASSES = ["box", "can", "bottle", "fruit", "steel"]
COL = [(60, 140, 230), (40, 40, 220), (220, 120, 30), (40, 180, 60), (160, 160, 160)]


def draw(img_path, lbl_path):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    for line in open(lbl_path) if os.path.exists(lbl_path) else []:
        c, cx, cy, bw, bh = line.split(); c = int(c)
        x0, y0 = int((float(cx) - float(bw) / 2) * w), int((float(cy) - float(bh) / 2) * h)
        x1, y1 = int((float(cx) + float(bw) / 2) * w), int((float(cy) + float(bh) / 2) * h)
        cv2.rectangle(img, (x0, y0), (x1, y1), COL[c], 2)
        cv2.putText(img, CLASSES[c], (x0 + 2, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[c], 2)
    return img


if __name__ == "__main__":
    d, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    split = sys.argv[4] if len(sys.argv) > 4 else "train"
    imgs = sorted(glob.glob(f"{d}/images/{split}/*.jpg"))[:n]
    tiles = [draw(p, p.replace("/images/", "/labels/").replace(".jpg", ".txt")) for p in imgs]
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(out, cv2.resize(np.vstack(rows), None, fx=0.6, fy=0.6))
