"""Kinematics of the UR10 + rotary vacuum gripper, from cad/arm.json (the same data as the URDF).

* fk(q) -> 4x4 transforms of every link, tool0, tcp and camera_optical_frame in the robot base frame.
* ik_top_down(p, ...) -> joint angles that put the cup face (tcp) at p with the tool pointing straight down.
  Wrist 3 is held at 0 (the fixed vacuum hose allows only +-10 deg), so the five other UR joints meet the five
  constraints (3 position + 2 tool-axis); the yaw of the cup on the object comes from the rotary stage:
  gripper_yaw(q, object_yaw) gives that joint's angle.
q is a dict or a 7-vector in the order ARM_JOINTS + [GRIPPER_JOINT].
"""
import json, os
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARM = json.load(open(os.path.join(ROOT, "cad", "arm.json")))
JOINTS = [j["name"] for j in ARM["joints"]]                         # 6 UR joints + gripper_rotate_joint
LOWER = np.array([j["lower"] for j in ARM["joints"]]); UPPER = np.array([j["upper"] for j in ARM["joints"]])
R_TOOL = Rot.from_euler("x", -np.pi / 2).as_matrix()                 # link frame -> tool frame (z along the tool)


def _T(xyz, R=np.eye(3)):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = xyz
    return M


def as_vec(q):
    return np.array([q[n] for n in JOINTS], float) if isinstance(q, dict) else np.asarray(q, float)


def fk(q):
    q = as_vec(q)
    T = {"base_link": np.eye(4)}
    for k, j in enumerate(ARM["joints"]):
        T[j["child"]] = T[j["parent"]] @ _T(j["origin"]) @ _T([0, 0, 0], Rot.from_rotvec(np.array(j["axis"]) * q[k]).as_matrix())
    T["tool0"] = T["wrist_3_link"] @ _T(ARM["tool0"], R_TOOL)
    T["tcp"] = T["gripper_link"] @ _T(ARM["tcp"], R_TOOL)
    cam = ARM["camera"]
    T["camera_link"] = T[cam["parent"]] @ _T(cam["xyz"], Rot.from_euler("z", np.pi / 2).as_matrix())
    T["camera_optical_frame"] = T["camera_link"] @ _T([0, 0, 0], Rot.from_euler("xyz", [-np.pi / 2, 0, -np.pi / 2]).as_matrix())
    return T


# elbow-up, wrist-down seed for picks in front of the robot (found from the CAD pose)
SEED = np.array([-0.2, 0.2, 1.7, -0.35, -1.5708, 0.0, 0.0])


def ik_top_down(p, seed=None, wrist3=0.0, tol=1e-4):
    """Joint vector putting the tcp at p (base frame) with the tool axis pointing down (-z). None if unreachable."""
    seed = SEED.copy() if seed is None else as_vec(seed).copy()
    p = np.asarray(p, float)

    def res(x):
        q = seed.copy(); q[:5] = x; q[5] = wrist3
        T = fk(q)["tcp"]
        return np.r_[T[:3, 3] - p, 0.3 * (T[:3, 2] - [0, 0, -1])]

    best = None
    for k in range(6):
        x0 = seed[:5] if k == 0 else seed[:5] + np.random.default_rng(k).normal(0, 0.4, 5)
        r = least_squares(res, x0, bounds=(LOWER[:5], UPPER[:5]), xtol=1e-12, ftol=1e-12)
        if np.linalg.norm(r.fun) < tol:
            q = seed.copy(); q[:5] = r.x; q[5] = wrist3
            q[:5] = (q[:5] + np.pi) % (2 * np.pi) - np.pi              # wrap, keep the solution near the seed
            if best is None or np.linalg.norm(q - seed) < np.linalg.norm(best - seed):
                best = q
            if k == 0:
                break
    return best


def tool_yaw(q):
    """Yaw (about world z) of the cup's x axis when the tool points down."""
    T = fk(q)["tcp"]
    return float(np.arctan2(T[1, 0], T[0, 0]))


def gripper_yaw(q, object_yaw, symmetry=np.pi / 2):
    """Rotary-stage angle that aligns the cup frame with object_yaw (mod the object's symmetry), smallest turn."""
    q = as_vec(q).copy()
    base = q[6]
    d = (object_yaw - tool_yaw(q) + symmetry / 2) % symmetry - symmetry / 2
    # turning the stage by +a turns the cup by +a about the tool axis (tool points down: yaw changes by -a)
    g = base - d
    g = (g + np.pi) % (2 * np.pi) - np.pi
    return float(np.clip(g, LOWER[6], UPPER[6]))


if __name__ == "__main__":
    q0 = SEED
    T = fk(q0)
    print("seed tcp", T["tcp"][:3, 3].round(4), "tool z", T["tcp"][:3, 2].round(3))
    print("seed camera", T["camera_optical_frame"][:3, 3].round(4), "view", T["camera_optical_frame"][:3, 2].round(3))
    for p in ([0.75, 0.0, 0.10], [0.6, 0.5, 0.05], [0.0, -0.8, 0.05], [-0.6, 0.5, 0.05]):
        q = ik_top_down(p)
        print(p, None if q is None else q.round(3), None if q is None else np.abs(fk(q)["tcp"][:3, 3] - p).max())
