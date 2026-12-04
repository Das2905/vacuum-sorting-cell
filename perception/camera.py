"""Wrist RGB-D camera model: intrinsics and the camera pose from the joint angles (task/kinematics.fk).

Pinhole, 640 x 480, horizontal FOV 1.2043 rad (description/urdf.py); optical frame: z forward, x right, y down.
All 3D points here are in the WORLD frame (base frame + the mount height from worlds/cell.json).
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from kinematics import fk  # noqa: E402

W, H, HFOV = 640, 480, 1.2043
FX = FY = (W / 2) / np.tan(HFOV / 2)
CX, CY = W / 2, H / 2
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
MOUNT = np.array(json.load(open(os.path.join(ROOT, "worlds", "cell.json")))["mount"], float)


def cam_pose(q):
    """4x4 pose of camera_optical_frame in the world frame for joint vector q."""
    T = fk(q)["camera_optical_frame"].copy()
    T[:3, 3] += MOUNT
    return T


def project(P, T_cam):
    """World points (N,3) -> pixel coordinates (N,2) and depth along the optical axis (N,)."""
    Pc = (np.asarray(P, float) - T_cam[:3, 3]) @ T_cam[:3, :3]      # into the camera frame
    z = Pc[:, 2]
    uv = np.c_[FX * Pc[:, 0] / z + CX, FY * Pc[:, 1] / z + CY]
    return uv, z


def backproject(u, v, z, T_cam):
    """Pixels (u, v) with depth z -> world points (N,3)."""
    u, v, z = (np.asarray(a, float).ravel() for a in (u, v, z))
    Pc = np.c_[(u - CX) / FX * z, (v - CY) / FY * z, z]
    return Pc @ T_cam[:3, :3].T + T_cam[:3, 3]


def closeup(xy_world, tcp_z, seed):
    """Joints that put the camera axis over xy_world (tool down, wrist 3 = 0) with the cup face at tcp_z (base frame).
    The camera sits beside the tool axis, so the cup is shifted by that offset (3 iterations)."""
    from kinematics import ik_top_down
    tcp = np.array([xy_world[0], xy_world[1], tcp_z], float)
    q = None
    for _ in range(3):
        q = ik_top_down(tcp, seed=seed if q is None else q)
        if q is None:
            return None
        tcp[:2] += np.asarray(xy_world, float) - cam_pose(q)[:3, 3][:2]
    return ik_top_down(tcp, seed=q)
