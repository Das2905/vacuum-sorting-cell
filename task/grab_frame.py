"""Save one wrist-camera frame (colour + depth) from the running cell: out/wrist_rgb.png, out/wrist_depth.png.

    ./run.sh python task/grab_frame.py
"""
import os
import numpy as np, cv2, rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    rclpy.init()
    n = Node("grab_frame")
    got = {}
    n.create_subscription(Image, "/camera/image", lambda m: got.setdefault("rgb", m), 2)
    n.create_subscription(Image, "/camera/depth_image", lambda m: got.setdefault("depth", m), 2)
    while len(got) < 2:
        rclpy.spin_once(n, timeout_sec=0.1)
    m = got["rgb"]
    rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
    cv2.imwrite(os.path.join(ROOT, "out", "wrist_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    m = got["depth"]
    d = np.frombuffer(m.data, np.float32).reshape(m.height, m.width)
    fin = np.isfinite(d)
    print(f"depth {m.encoding}: {np.nanmin(d[fin]):.3f} .. {np.nanmax(d[fin]):.3f} m, centre {d[m.height // 2, m.width // 2]:.3f} m")
    v = np.clip((d - 0.3) / (0.9 - 0.3), 0, 1); v[~fin] = 1
    cv2.imwrite(os.path.join(ROOT, "out", "wrist_depth.png"), cv2.applyColorMap((255 * (1 - v)).astype(np.uint8), cv2.COLORMAP_TURBO))
    n.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
