"""Train the bin-object YOLO (box / can / bottle / fruit / steel) on the auto-labelled Gazebo images; export ONNX.

    <python with ultralytics> perception/train.py [--data out/dataset_v2/data.yaml] [--epochs 60]

(any Python with ultralytics + torch works; the ROS side only needs the ONNX file, run with OpenCV's DNN module)
Start weights: COCO-pretrained yolo11n (out/yolo_runs/yolo11n.pt). Writes perception/bin_yolo.onnx (input 480x640,
the camera image size) and perception/bin_yolo_metrics.json (validation precision / recall / mAP per class).
"""
import argparse, json, os, shutil
import torch
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(ROOT, "out/dataset_v2/data.yaml"))
ap.add_argument("--model", default=os.path.join(ROOT, "out/yolo_runs/yolo11n.pt"))
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--workers", type=int, default=0, help="data-loader processes (0 = in the main process, least memory)")
a = ap.parse_args()

dev = "mps" if torch.backends.mps.is_available() else "cpu"
YOLO(a.model).train(
    data=a.data, epochs=a.epochs, imgsz=640, batch=a.batch, device=dev, workers=a.workers,
    project=os.path.join(ROOT, "out/yolo_runs"), name="bin", exist_ok=True,
    # top-down views: objects at any yaw, both flips are valid; mild scale changes (overview vs close-up both in data)
    degrees=10.0, flipud=0.5, fliplr=0.5, scale=0.35, translate=0.1, mosaic=1.0, close_mosaic=10,
    hsv_h=0.01, hsv_s=0.4, hsv_v=0.35, plots=True, verbose=False,
    # no validation after every epoch: on Apple's MPS backend it took ~8 min per epoch (training: 12 s);
    # the model is validated once at the end
    val=False)
best = os.path.join(ROOT, "out/yolo_runs/bin/weights/last.pt")              # without per-epoch val: the last
m = YOLO(best)
r = m.val(data=a.data, imgsz=640, device=dev, plots=False, verbose=False)
metrics = {"mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
           "per_class": {r.names[i]: {"precision": float(r.box.p[k]), "recall": float(r.box.r[k]),
                                      "mAP50": float(r.box.ap50[k])} for k, i in enumerate(r.box.ap_class_index)}}
print(json.dumps(metrics, indent=1))
onnx = m.export(format="onnx", imgsz=[480, 640], opset=17, simplify=True, dynamic=False)
shutil.copy(onnx, os.path.join(HERE, "bin_yolo.onnx"))
json.dump(metrics, open(os.path.join(HERE, "bin_yolo_metrics.json"), "w"), indent=1)
print("exported", os.path.join(HERE, "bin_yolo.onnx"))
