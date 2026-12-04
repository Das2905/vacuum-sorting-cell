"""Export the UR10 + rotary vacuum gripper + RGB-D camera STEP into robot-model data.

Reads cad/Arm_rotary_vacuum_gripper_RGBD.step (UR10 standing straight up, all joints at 0, millimetres, Y up) and
splits its 118 solids into the links of the kinematic chain:

    base_link -> shoulder_link -> upper_arm_link -> forearm_link -> wrist_1_link -> wrist_2_link -> wrist_3_link
              -> gripper_link (the rotary stage's output: tool changer, spring-loaded gripper, bellows cup)

Each joint's motor housing belongs to the link before it. The camera clamp and the vacuum pump grip the wrist-3
housing (wrist_2_link); the fixed motor + vacuum union is bolted to the UR flange (wrist_3_link); everything below the
rotary output face turns with the gripper (design study, p. 3-5).

Outputs (SI units, ROS frame: x = CAD x, y = -CAD z, z = CAD y, so the robot stands on z = 0 with its tool
pointing along +y in this pose):
  description/meshes/<link>__<colour>.stl   visual meshes, in each link's frame
  description/meshes/<link>__collision.stl  convex hull of the link, for collision checking
  cad/arm.json                              joints (origin, axis), link masses, CoG, inertia, colours, TCP, camera

The STEP file is not in the repository (its outputs above are). To run it again: a Python with CadQuery/OCP and a
STEP reader module common/stepx.py with read_parts(path) -> [(name, solid, colour)] on PORTFOLIO_MECH:
  PORTFOLIO_MECH=<folder with common/> python cad/export_arm.py [path/to/arm.step]
"""
import json, os, struct, sys
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.expanduser(os.environ.get("PORTFOLIO_MECH", "~/portfolio_mech")))
from common.stepx import read_parts  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STEP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Arm_rotary_vacuum_gripper_RGBD.step")
MESH_DIR = os.path.join(ROOT, "description", "meshes")
os.makedirs(MESH_DIR, exist_ok=True)

# ---------------------------------------------------------------- kinematics (UR10 / CB3: d1, a2, a3, d4, d5, d6)
D1, A2, A3, D4, D5, D6 = 0.1273, 0.612, 0.5723, 0.163941, 0.1157, 0.0922
FLANGE_Y = 0.25609          # design study: wrist mounting face A at CAD z = -256.09 mm
ROTARY_Y = 0.31809          # rotary output face B at CAD z = -318.09 mm
TCP_Y = 0.54520             # cup contact face C at CAD z = -545.20 mm (before compression): 289.11 mm from A
Z_W3 = D1 + A2 + A3 + D5    # 1.4273 m: height of the wrist-3 axis in this pose

# joint origin points (ROS world frame at zero pose) and axes
JOINTS = [  # name, parent, child, origin, axis, lower, upper, velocity (rad/s), effort (N m)
    ("shoulder_pan_joint", "base_link", "shoulder_link", (0, 0, D1), (0, 0, 1), -2 * np.pi, 2 * np.pi, 2.094, 330),
    ("shoulder_lift_joint", "shoulder_link", "upper_arm_link", (0, 0, D1), (0, 1, 0), -2 * np.pi, 2 * np.pi, 2.094, 330),
    ("elbow_joint", "upper_arm_link", "forearm_link", (0, 0, D1 + A2), (0, 1, 0), -np.pi, np.pi, 3.142, 150),
    ("wrist_1_joint", "forearm_link", "wrist_1_link", (0, 0, D1 + A2 + A3), (0, 1, 0), -2 * np.pi, 2 * np.pi, 3.142, 56),
    ("wrist_2_joint", "wrist_1_link", "wrist_2_link", (0, D4, D1 + A2 + A3), (0, 0, 1), -2 * np.pi, 2 * np.pi, 3.142, 56),
    # wrist 3 carries the union housing; the fixed hose from the wrist-mounted pump limits it to +-10 deg
    ("wrist_3_joint", "wrist_2_link", "wrist_3_link", (0, D4, Z_W3), (0, 1, 0), -np.radians(10), np.radians(10), 3.142, 56),
    # the rotary stage (design study p. 8): 90 deg in 1.0 s, peak 30 rpm, 6.283 rad/s2
    ("gripper_rotate_joint", "wrist_3_link", "gripper_link", (0, ROTARY_Y, Z_W3), (0, 1, 0), -np.pi, np.pi, np.pi, 0.5),
]
LINK_ORIGIN = {"base_link": (0, 0, 0)}
LINK_ORIGIN.update({c: o for _, _, c, o, *_ in JOINTS})

# official UR10 link masses (kg); the tool links get theirs from the CAD volumes and densities below
UR_MASS = {"base_link": 4.0, "shoulder_link": 7.778, "upper_arm_link": 12.93, "forearm_link": 3.87,
           "wrist_1_link": 1.96, "wrist_2_link": 1.96, "wrist_3_link": 0.202}
# densities (g/cm3) of the tooling; the CAD solids are filled envelopes, so these are layout-level estimates
DENS = {"Wrist RGB-D camera and clamp": 1.4, "Electric wrist vacuum pump": 2.0, "Fixed motor and vacuum union": 2.2,
        "Rotary output and gripper hose": 2.2, "SWK-011_master": 2.7, "SWA-011_tool_adapter": 2.7,
        "A-SWK-011-ISO-A50_adapter": 2.7, "GRIPPER_mount_plate": 2.7, "GRIPPER_body": 1.4, "GRIPPER_end_cap": 2.7,
        "GRIPPER_cup_holder": 2.7, "GRIPPER_bushing": 8.5, "GRIPPER_piston": 7.85, "GRIPPER_spring": 7.85,
        "GRIPPER_m5_bolts": 7.85, "GRIPPER_dowel_pin": 7.85, "GRIPPER_elbow_fitting": 8.5,
        "GRIPPER_bellows_cup": 1.1, "COMPOUND": 7.85, "B": 2.7}

COLORS = {"ur_grey": (0.72, 0.74, 0.76), "ur_blue": (0.42, 0.62, 0.78), "steel": (0.62, 0.64, 0.66),
          "dark": (0.12, 0.13, 0.14), "black": (0.05, 0.05, 0.05), "changer_blue": (0.25, 0.40, 0.80),
          "changer_gold": (0.80, 0.62, 0.25), "brass": (0.80, 0.66, 0.35), "union_grey": (0.55, 0.58, 0.60)}


def to_ros(p_mm):
    p = np.asarray(p_mm, float) / 1000.0
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)


def classify(name, c, bb, vol):
    """Link and colour of one solid; c = centre (ROS, m), bb = (lo, hi) in ROS m, vol in cm3."""
    base = name.split("#")[0]
    x, y, z = c
    if base == "UR10_robot":
        thick = lambda k: bb[1][k] - bb[0][k]                       # noqa: E731
        lid = 35 < vol < 110 and max(thick(1), thick(2)) > 0.04 and min(thick(1), thick(2)) > 0.04
        col = "ur_blue" if lid else "ur_grey"
        if z < 0.040:
            link = "base_link"
        elif z > 1.370 and y > 0.233:
            link, col = "wrist_3_link", "steel"                     # tool flange
        elif z > 1.370:
            link = "wrist_2_link"                                   # wrist-3 motor housing
        elif z > 1.250 and y > 0.112:
            link = "wrist_1_link"                                   # wrist-2 motor housing
        elif z > 0.800 or (z > 0.660 and y < 0.112):
            link = "forearm_link"                                   # forearm tube, elbow output side, wrist-1 housing
        elif z > 0.214 or (z > 0.660):
            link = "upper_arm_link"
        else:
            link = "shoulder_link"
        if link == "upper_arm_link" and z > 0.660 and y < 0.112:
            link = "forearm_link"
        return link, col
    if base.startswith("Wrist RGB-D camera"):
        return "wrist_2_link", "dark"
    if base.startswith("Electric wrist vacuum pump"):
        return "wrist_2_link", "union_grey"
    if base.startswith("Fixed motor and vacuum union"):
        return "wrist_3_link", "union_grey"
    col = {"SWK-011_master": "changer_blue", "SWA-011_tool_adapter": "changer_gold",
           "A-SWK-011-ISO-A50_adapter": "steel", "GRIPPER_body": "dark", "GRIPPER_end_cap": "dark",
           "GRIPPER_bellows_cup": "black", "GRIPPER_elbow_fitting": "brass", "GRIPPER_cup_holder": "brass",
           "Rotary output and gripper hose": "union_grey"}.get(base, "steel")
    return "gripper_link", col


def write_stl(path, V, T):
    with open(path, "wb") as f:
        f.write(b"agri robotics_arm".ljust(80, b" ")); f.write(struct.pack("<I", len(T)))
        P = V[T]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"] = n; rec["v"] = P
        f.write(rec.tobytes())


def mass_props(shape, rho_kg_m3):
    """Mass, CoG (ROS m) and inertia about the CoG (ROS axes) of one solid with uniform density."""
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    g = GProp_GProps(); BRepGProp.VolumeProperties_s(shape.wrapped, g)
    m = g.Mass() * 1e-9 * rho_kg_m3                                  # mm3 -> m3
    c = g.CentreOfMass(); com = to_ros([c.X(), c.Y(), c.Z()])
    M = g.MatrixOfInertia()                                         # about the CoG, mm5 (unit density)
    I_cad = np.array([[M.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]) * 1e-15 * rho_kg_m3
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)        # CAD -> ROS
    return m, com, R @ I_cad @ R.T


def main():
    parts = read_parts(STEP)
    print(f"{len(parts)} solids from {os.path.basename(STEP)}")
    groups = {}                                                     # (link, colour) -> [V], [T]
    props = {}                                                      # link -> list of (m, com, I)
    hull_pts = {}
    tool_mass = 0.0
    for name, s in parts:
        b = s.BoundingBox(); cc = s.Center()
        c = to_ros([cc.x, cc.y, cc.z])
        lo = to_ros([b.xmin, b.ymax, b.zmax]); hi = to_ros([b.xmax, b.ymin, b.zmin])
        bb = (np.minimum(lo, hi), np.maximum(lo, hi))
        vol = s.Volume() / 1e3
        link, col = classify(name, c, bb, vol)
        vs, ts = s.tessellate(0.25, 0.3)
        V = to_ros(np.array([(v.x, v.y, v.z) for v in vs])) - np.asarray(LINK_ORIGIN[link])
        T = np.array(ts, np.int64)
        P = V[T]                                                    # outward (positive volume): the renderer draws
        if np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum() < 0:   # front faces only (see
            T = T[:, [0, 2, 1]]                                     # cad/orient_meshes.py)
        gV, gT = groups.setdefault((link, col), ([], []))
        gT.append(T + sum(len(v) for v in gV)); gV.append(V)
        hull_pts.setdefault(link, []).append(V)
        base = name.split("#")[0]
        rho = 1000.0 * DENS.get(base, DENS.get(base.split(" (")[0], 2.7))
        mp = mass_props(s, rho)
        props.setdefault(link, []).append(mp)
        if base != "UR10_robot":
            tool_mass += mp[0]

    links = {}
    for link, P in props.items():
        m = sum(p[0] for p in P)
        com = sum(p[0] * p[1] for p in P) / m
        I = np.zeros((3, 3))
        for mi, ci, Ii in P:                                        # parallel-axis theorem to the link CoG
            d = ci - com; I += Ii + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        if link in UR_MASS:                                         # scale the geometry to the real link mass
            I *= UR_MASS[link] / m; m = UR_MASS[link]
        links[link] = dict(mass=round(float(m), 4), com=(com - np.asarray(LINK_ORIGIN[link])).round(5).tolist(),
                           inertia=I.round(7).tolist(), visuals=[])
    for (link, col), (gV, gT) in sorted(groups.items()):
        V = np.concatenate(gV); T = np.concatenate(gT)
        fn = f"{link}__{col}.stl"; write_stl(os.path.join(MESH_DIR, fn), V, T)
        links[link]["visuals"].append(dict(mesh=fn, color=COLORS[col], triangles=int(len(T))))
    for link, Vs in hull_pts.items():
        V = np.concatenate(Vs); h = ConvexHull(V)
        T = h.simplices.copy()
        ctr = V[h.vertices].mean(0)                                 # orient outward
        P = V[T]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        flip = np.einsum("ij,ij->i", n, P[:, 0] - ctr) < 0
        T[flip] = T[flip][:, [0, 2, 1]]
        write_stl(os.path.join(MESH_DIR, f"{link}__collision.stl"), V, T)
        links[link]["collision"] = f"{link}__collision.stl"

    # the RGB-D camera: optical centre 67.5 mm off the tool axis (design study p. 5), looking along the tool (+y here)
    cam_solids = [s for n, s in parts if n.startswith("Wrist RGB-D camera")]
    lens_y = max(to_ros([s.BoundingBox().xmin, s.BoundingBox().ymin, s.BoundingBox().zmin])[1] for s in cam_solids)
    cam = dict(parent="wrist_2_link", xyz=[0.0, round(float(lens_y - D4), 4), round(0.0675 + D5, 4)],
               note="optical centre 67.5 mm from the tool axis, looking along the tool")
    out = dict(source=os.path.basename(STEP), solids=len(parts), frame="ROS: x = CAD x, y = -CAD z, z = CAD y; "
               "zero pose = CAD pose (arm straight up, tool along +y)",
               ur10=dict(d1=D1, a2=A2, a3=A3, d4=D4, d5=D5, d6=D6),
               joints=[dict(name=n, parent=p, child=c, origin=[round(float(v) - float(w), 6) for v, w in
                                                                  zip(o, LINK_ORIGIN[p])],
                            axis=list(a), lower=round(float(lo), 5), upper=round(float(up), 5), velocity=vel,
                            effort=eff) for n, p, c, o, a, lo, up, vel, eff in JOINTS],
               tool0=[0.0, round(FLANGE_Y - D4, 6), 0.0], tcp=[0.0, round(TCP_Y - ROTARY_Y, 6), 0.0],
               camera=cam, links=links, tool_mass_kg=round(tool_mass, 4),
               rotating_tool_mass_kg=links["gripper_link"]["mass"])
    json.dump(out, open(os.path.join(HERE, "arm.json"), "w"), indent=1)
    for k, v in links.items():
        print(f"{k:16s} mass {v['mass']:7.3f} kg  com {v['com']}  visuals {[x['mesh'] for x in v['visuals']]}")
    print("camera", cam, " tool mass", round(tool_mass, 3), "kg")


if __name__ == "__main__":
    main()
