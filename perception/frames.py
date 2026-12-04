"""Latest wrist-camera frames (colour, depth, camera_info) and joint angles, for capture and perception.

    fr = Frames(node); f = fr.grab(after=t)   # first colour + depth pair both stamped after sim time t
    f.rgb (H,W,3 uint8, RGB), f.depth (H,W float32, m, inf where nothing), f.q (7 joints), f.stamp (s)
"""
import os, sys
from dataclasses import dataclass
import numpy as np
import rclpy
from sensor_msgs.msg import CameraInfo, Image, JointState

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "task"))
from kinematics import JOINTS  # noqa: E402


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    q: np.ndarray
    stamp: float


def stamp_s(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


class Frames:
    def __init__(self, node):
        self.node, self.rgb, self.depth, self.info, self.q = node, None, None, None, {}
        node.create_subscription(Image, "/camera/image", lambda m: setattr(self, "rgb", m), 2)
        node.create_subscription(Image, "/camera/depth_image", lambda m: setattr(self, "depth", m), 2)
        node.create_subscription(CameraInfo, "/camera/camera_info", lambda m: setattr(self, "info", m), 2)
        node.create_subscription(JointState, "/joint_states", lambda m: self.q.update(zip(m.name, m.position)), 20)

    def grab(self, after=0.0, timeout=30.0):
        t0 = self.node.get_clock().now().nanoseconds * 1e-9
        while True:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if (self.rgb is not None and self.depth is not None and len(self.q) >= len(JOINTS)
                    and stamp_s(self.rgb.header) > after and stamp_s(self.depth.header) > after):
                break
            if self.node.get_clock().now().nanoseconds * 1e-9 - t0 > timeout:
                raise TimeoutError("no camera frames")
        m, d = self.rgb, self.depth
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy()
        depth = np.frombuffer(d.data, np.float32).reshape(d.height, d.width).copy()
        return Frame(rgb, depth, np.array([self.q[j] for j in JOINTS]), stamp_s(d.header))
