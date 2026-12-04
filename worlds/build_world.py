"""Generate the sorting cell: worlds/sorting_cell.sdf and worlds/cell.json.

    python worlds/build_world.py [--seed N] [--n 12]

Layout (world frame, metres): the UR10 stands on a 0.75 m pedestal at the origin. In front of it (+x) a table holds
the source bin with the mixed objects; four sorting bins, one per class, stand on tables to its left and right.

Objects (all within the single cup's limits from the design study, except the steel block):
  box     cardboard boxes, 0.15-0.50 kg (the 120 x 120 x 80 mm, 0.50 kg design case among them)
  can     drinks cans, flat lid, 0.35 kg
  bottle  plastic bottles lying down, 0.30 kg
  fruit   apples, 0.20 kg
  steel   steel block, 2.4 kg: more than one cup can hold (31.8 N), so the task must recognise it and leave it

cell.json lists the static obstacles (for the MoveIt planning scene), the bins (drop poses) and every object (class,
mass, size, start pose), and is read by the launch file (suction joints) and the task node.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hall import hall_sdf  # noqa: E402
MOUNT_Z = 0.75
TABLE_Z = 0.75                                     # table top height (world)
SRC = dict(name="source_bin", center=(0.72, 0.0), inner=(0.60, 0.46), depth=0.14, wall=0.012, color=(0.30, 0.32, 0.36))
BINS = {                                           # class -> sorting bin (center x, y), colour
    "box": dict(center=(0.30, 0.78), color=(0.85, 0.62, 0.20)),
    "can": dict(center=(-0.30, 0.78), color=(0.80, 0.18, 0.15)),
    "bottle": dict(center=(0.30, -0.78), color=(0.15, 0.40, 0.85)),
    "fruit": dict(center=(-0.30, -0.78), color=(0.20, 0.62, 0.25)),
}
BIN_INNER, BIN_DEPTH, BIN_WALL = (0.34, 0.30), 0.14, 0.012
CLASSES = ["box", "can", "bottle", "fruit", "steel"]


def box_geom(size):
    return f"<box><size>{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}</size></box>"


def static_box(name, pos, size, color, rough=0.7):
    c = " ".join(f"{v:.3f}" for v in color)
    return (f'<model name="{name}"><static>true</static><pose>{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f} 0 0 0</pose>'
            f'<link name="link"><collision name="c"><geometry>{box_geom(size)}</geometry></collision>'
            f'<visual name="v"><geometry>{box_geom(size)}</geometry><material><ambient>{c} 1</ambient>'
            f'<diffuse>{c} 1</diffuse><specular>0.1 0.1 0.1 1</specular></material></visual></link></model>')


def workbench(name, pos, size, top_color=(0.55, 0.45, 0.35)):
    """A table as a workbench: full box collision (as in the planning scene), visual = worktop, steel frame, shelf."""
    x, y, z = pos; sx, sy, sz = size
    top = z + sz / 2
    vis = [((0, 0, top - 0.02), (sx, sy, 0.04), top_color, "top"),
           ((0, 0, top - 0.065), (sx - 0.04, sy - 0.04, 0.05), (0.30, 0.33, 0.38), "apron"),
           ((0, 0, 0.18), (sx - 0.06, sy - 0.06, 0.025), (0.30, 0.33, 0.38), "shelf")]
    for i, (lx, ly) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)]):
        vis.append(((lx * (sx / 2 - 0.035), ly * (sy / 2 - 0.035), (top - 0.04) / 2), (0.05, 0.05, top - 0.04),
                    (0.30, 0.33, 0.38), f"leg{i}"))
    v = "".join(f'<visual name="{n}"><pose>{dx:.4f} {dy:.4f} {dz - z:.4f} 0 0 0</pose><geometry>{box_geom(s)}</geometry>'
                f'<material><ambient>{" ".join(f"{c:.3f}" for c in col)} 1</ambient>'
                f'<diffuse>{" ".join(f"{c:.3f}" for c in col)} 1</diffuse><specular>0.15 0.15 0.15 1</specular></material>'
                f'</visual>' for (dx, dy, dz), s, col, n in vis)
    return (f'<model name="{name}"><static>true</static><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>'
            f'<link name="link"><collision name="c"><geometry>{box_geom(size)}</geometry></collision>{v}</link></model>')


def pedestal(name, pos, size, color=(0.35, 0.36, 0.38)):
    """Robot pedestal: steel column (collision = the column) with a floor plate and a top mounting plate."""
    x, y, z = pos; sx, sy, sz = size
    c = " ".join(f"{v:.3f}" for v in color)
    mat = f"<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse><specular>0.3 0.3 0.3 1</specular></material>"
    parts = [("column", (0, 0, 0), size), ("floor_plate", (0, 0, -sz / 2 + 0.01), (sx + 0.24, sy + 0.24, 0.02)),
             ("top_plate", (0, 0, sz / 2 - 0.0125), (sx + 0.04, sy + 0.04, 0.025))]
    v = "".join(f'<visual name="{n}"><pose>{p[0]} {p[1]} {p[2]:.4f} 0 0 0</pose><geometry>{box_geom(s)}</geometry>{mat}'
                f'</visual>' for n, p, s in parts)
    return (f'<model name="{name}"><static>true</static><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>'
            f'<link name="link"><collision name="c"><geometry>{box_geom(size)}</geometry></collision>{v}</link></model>')


def gui_xml(eye=(1.55, -0.95, 1.5), at=(0.4, 0.15, 0.95)):
    """Gazebo window layout: opens close to the arm (the default camera would start outside the hall); side panels with
    the live wrist camera and the latest object detection (YOLO boxes, classes, grasp points); sim time and real-time
    factor. View only: no play / pause / reset buttons, so watching cannot
    disturb a run (the task and the evaluation drive the simulation)."""
    d = np.subtract(at, eye)
    yaw, pitch = np.arctan2(d[1], d[0]), np.arctan2(-d[2], np.hypot(d[0], d[1]))
    hidden = ('<gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5'
              '</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">'
              'false</property></gz-gui>')
    helpers = "".join(f'<plugin filename="{f}" name="{n}">{hidden}</plugin>' for f, n in [
        ("GzSceneManager", "Scene Manager"), ("InteractiveViewControl", "Interactive view control"),
        ("CameraTracking", "Camera Tracking"), ("MarkerManager", "Marker manager"), ("SelectEntities", "Select Entities"),
        ("EntityContextMenuPlugin", "Entity context menu")])
    return f"""
  <gui fullscreen="0">
    <plugin filename="MinimalScene" name="3D View">
      <gz-gui><title>3D View</title><property type="bool" key="showTitleBar">false</property>
        <property type="string" key="state">docked</property></gz-gui>
      <engine>ogre2</engine><scene>scene</scene><ambient_light>0.55 0.55 0.58</ambient_light>
      <background_color>0.80 0.84 0.90</background_color>
      <camera_pose>{eye[0]} {eye[1]} {eye[2]} 0 {pitch:.4f} {yaw:.4f}</camera_pose>
      <camera_clip><near>0.05</near><far>60</far></camera_clip>
    </plugin>{helpers}
    <plugin filename="WorldStats" name="World stats">
      <gz-gui><title>World stats</title><property type="bool" key="showTitleBar">false</property>
        <property type="bool" key="resizable">false</property><property type="double" key="height">110</property>
        <property type="double" key="width">290</property><property type="double" key="z">1</property>
        <property type="string" key="state">floating</property>
        <anchors target="3D View"><line own="right" target="right"/><line own="bottom" target="bottom"/></anchors></gz-gui>
      <sim_time>true</sim_time><real_time>true</real_time><real_time_factor>true</real_time_factor><iterations>false</iterations>
    </plugin>
    <plugin filename="ImageDisplay" name="Wrist camera">
      <gz-gui><title>Wrist camera: live YOLO detection</title>
        <property key="state" type="string">docked</property></gz-gui>
      <topic>/perception/live_image</topic><topic_picker>false</topic_picker>
    </plugin>
    <plugin filename="ImageDisplay" name="Object detection">
      <gz-gui><title>Snapshot the grasp is computed from (arm at rest)</title>
        <property key="state" type="string">docked</property></gz-gui>
      <topic>/perception/debug_image</topic><topic_picker>false</topic_picker>
    </plugin>
  </gui>"""


def bin_parts(name, cx, cy, inner, depth, wall, color, z0):
    """Floor + 4 walls of an open bin standing on z0. Returns (sdf, list of planning-scene boxes)."""
    W, L = inner[0] + 2 * wall, inner[1] + 2 * wall
    parts = [(f"{name}_floor", (cx, cy, z0 + wall / 2), (W, L, wall)),
             (f"{name}_wx0", (cx - W / 2 + wall / 2, cy, z0 + depth / 2), (wall, L, depth)),
             (f"{name}_wx1", (cx + W / 2 - wall / 2, cy, z0 + depth / 2), (wall, L, depth)),
             (f"{name}_wy0", (cx, cy - L / 2 + wall / 2, z0 + depth / 2), (W, wall, depth)),
             (f"{name}_wy1", (cx, cy + L / 2 - wall / 2, z0 + depth / 2), (W, wall, depth))]
    return "".join(static_box(n, p, s, color) for n, p, s in parts), parts


def obj_model(o):
    cls, s, m = o["class"], o["size"], o["mass"]
    x, y, z, yaw = o["pose"]
    c = " ".join(f"{v:.3f}" for v in o["color"])
    if cls in ("box", "steel"):
        geom = box_geom(s); I = [m / 12 * (s[1] ** 2 + s[2] ** 2), m / 12 * (s[0] ** 2 + s[2] ** 2), m / 12 * (s[0] ** 2 + s[1] ** 2)]
        rot = "0 0 0"
    elif cls == "can":
        geom = f"<cylinder><radius>{s[0] / 2:.4f}</radius><length>{s[2]:.4f}</length></cylinder>"
        r, h = s[0] / 2, s[2]; I = [m * (3 * r * r + h * h) / 12] * 2 + [m * r * r / 2]; rot = "0 0 0"
    elif cls == "bottle":                                   # lying down: cylinder axis along the link x
        geom = f"<cylinder><radius>{s[1] / 2:.4f}</radius><length>{s[0]:.4f}</length></cylinder>"
        r, h = s[1] / 2, s[0]; I = [m * r * r / 2] + [m * (3 * r * r + h * h) / 12] * 2; rot = "0 1.5708 0"
    else:                                                   # fruit
        geom = f"<sphere><radius>{s[0] / 2:.4f}</radius></sphere>"; I = [0.4 * m * (s[0] / 2) ** 2] * 3; rot = "0 0 0"
    mu = 0.9 if cls in ("box", "fruit") else 0.6
    return (f'<model name="{o["name"]}"><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}</pose><link name="link">'
            f'<inertial><mass>{m:.4f}</mass><inertia><ixx>{I[0]:.3e}</ixx><iyy>{I[1]:.3e}</iyy><izz>{I[2]:.3e}</izz>'
            '<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>'
            f'<collision name="c"><pose>0 0 0 {rot}</pose><geometry>{geom}</geometry><surface><friction><ode>'
            f'<mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface></collision>'
            f'<visual name="v"><pose>0 0 0 {rot}</pose><geometry>{geom}</geometry><material><ambient>{c} 1</ambient>'
            f'<diffuse>{c} 1</diffuse><specular>0.3 0.3 0.3 1</specular></material></visual></link></model>')


def footprint(cls, size):
    """Convex footprint polygon (object frame) of an object on the bin floor."""
    if cls in ("can", "fruit"):
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        return np.c_[np.cos(a), np.sin(a)] * size[0] / 2 / np.cos(np.pi / 12)
    hx, hy = size[0] / 2, size[1] / 2
    return np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])


def place(P, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return P @ np.array([[c, s], [-s, c]]) + [x, y]


def overlap(P, Q, gap):
    """Separating-axis test for two convex polygons, with a clearance gap."""
    for poly in (P, Q):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            n = np.array([-e[1], e[0]]) / np.hypot(*e)
            a, b = P @ n, Q @ n
            if a.max() + gap < b.min() or b.max() + gap < a.min():
                return False
    return True


def _layout(rng, n):
    kinds = (["box"] * 4 + ["can"] * 3 + ["bottle"] * 2 + ["fruit"] * 2 + ["steel"])[:n]
    rng.shuffle(kinds)
    order = {"bottle": 0, "steel": 1, "box": 2, "can": 3, "fruit": 4}     # place the big footprints first
    kinds = sorted(kinds, key=lambda c: order[c])
    box_sizes = [((0.12, 0.12, 0.08), 0.50), ((0.15, 0.10, 0.06), 0.30), ((0.10, 0.08, 0.05), 0.18),
                 ((0.14, 0.09, 0.07), 0.35)]
    out, placed = [], []
    floor_z = TABLE_Z + BIN_WALL
    for k, cls in enumerate(kinds):
        if cls == "box":
            size, m = box_sizes[sum(1 for o in out if o["class"] == "box") % 4]
            color = (0.62 + rng.uniform(-0.05, 0.05), 0.45, 0.26); h = size[2]
        elif cls == "can":
            size, m = (0.066, 0.066, 0.122), 0.35; color = [(0.80, 0.10, 0.12), (0.75, 0.76, 0.78), (0.10, 0.35, 0.70)][k % 3]; h = size[2]
        elif cls == "bottle":
            size, m = (0.21, 0.07, 0.07), 0.30; color = (0.30, 0.65, 0.90); h = size[2]
        elif cls == "fruit":
            size, m = (0.08, 0.08, 0.08), 0.20; color = [(0.75, 0.10, 0.08), (0.45, 0.75, 0.15)][k % 2]; h = size[2]
        else:
            size, m = (0.12, 0.08, 0.04), 2.40; color = (0.50, 0.52, 0.55); h = size[2]
        poly0 = footprint(cls, size)
        for _ in range(2000):                               # rejection sampling: inside the bin, no overlap
            yaw = float(rng.uniform(-np.pi, np.pi))
            x = SRC["center"][0] + rng.uniform(-SRC["inner"][0] / 2, SRC["inner"][0] / 2)
            y = SRC["center"][1] + rng.uniform(-SRC["inner"][1] / 2, SRC["inner"][1] / 2)
            P = place(poly0, x, y, yaw)
            inside = (np.abs(P[:, 0] - SRC["center"][0]) < SRC["inner"][0] / 2 - 0.01).all() and \
                     (np.abs(P[:, 1] - SRC["center"][1]) < SRC["inner"][1] / 2 - 0.01).all()
            if inside and not any(overlap(P, Q, 0.012) for Q in placed):
                break
        else:
            continue
        placed.append(P)
        out.append(dict(name=f"obj_{k:02d}_{cls}", **{"class": cls}, size=size, mass=m, color=color,
                        pose=[x, y, floor_z + h / 2 + 0.002, yaw]))
    return out


def make_objects(rng, n):
    """Random bin layout with every object placed (retries the whole layout until all fit)."""
    for _ in range(200):
        out = _layout(rng, n)
        if len(out) == n:
            return out
    raise RuntimeError(f"could not fit {n} objects in the source bin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    statics, sdf = [], []
    # floor, pedestal, tables
    statics.append(("pedestal", (0, 0, MOUNT_Z / 2), (0.30, 0.30, MOUNT_Z)))
    sx, sy = SRC["center"]
    statics.append(("source_table", (sx, sy, TABLE_Z / 2), (0.70, 0.60, TABLE_Z)))
    for cls, b in BINS.items():
        statics.append((f"{cls}_table", (b["center"][0], b["center"][1], TABLE_Z / 2), (0.42, 0.38, TABLE_Z)))
    for n, p, s in statics:
        sdf.append(pedestal(n, p, s) if n == "pedestal" else workbench(n, p, s))
    s_sdf, s_parts = bin_parts("source_bin", sx, sy, SRC["inner"], SRC["depth"], SRC["wall"], SRC["color"], TABLE_Z)
    sdf.append(s_sdf); statics += s_parts
    bins = {}
    for cls, b in BINS.items():
        cx, cy = b["center"]
        b_sdf, b_parts = bin_parts(f"{cls}_bin", cx, cy, BIN_INNER, BIN_DEPTH, BIN_WALL, b["color"], TABLE_Z)
        sdf.append(b_sdf); statics += b_parts
        bins[cls] = dict(center=[cx, cy, TABLE_Z + BIN_WALL], inner=BIN_INNER, depth=BIN_DEPTH, color=b["color"])
    objs = make_objects(rng, a.n)
    sdf += [obj_model(o) for o in objs]

    world = f"""<?xml version="1.0"?>
<sdf version="1.9">
<world name="sorting_cell">
  {gui_xml()}
  <physics name="1ms" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>1.0</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
  <scene><ambient>0.55 0.55 0.58 1</ambient><background>0.80 0.84 0.90 1</background><shadows>true</shadows><grid>false</grid></scene>
  <light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>2 -2 6 0 0 0</pose>
    <diffuse>0.95 0.93 0.88 1</diffuse><specular>0.3 0.3 0.3 1</specular><direction>-0.35 0.30 -0.89</direction></light>
  <light type="point" name="cell_lamp"><pose>0.7 0 2.4 0 0 0</pose><diffuse>0.6 0.6 0.6 1</diffuse>
    <attenuation><range>6</range><constant>0.6</constant><linear>0.08</linear><quadratic>0.01</quadratic></attenuation><cast_shadows>false</cast_shadows></light>
  <model name="ground"><static>true</static><link name="link">
    <collision name="c"><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry></collision>
    </link></model>
  {"".join(sdf)}{hall_sdf()}
</world>
</sdf>
"""
    open(os.path.join(HERE, "sorting_cell.sdf"), "w").write(world)
    cell = dict(mount=[0, 0, MOUNT_Z], table_z=TABLE_Z, source_bin=dict(center=[sx, sy, TABLE_Z + SRC["wall"]],
                inner=SRC["inner"], depth=SRC["depth"]), bins=bins,
                statics=[dict(name=n, pos=list(p), size=list(s)) for n, p, s in statics], objects=objs, seed=a.seed)
    json.dump(cell, open(os.path.join(HERE, "cell.json"), "w"), indent=1)
    print(f"wrote sorting_cell.sdf with {len(objs)} objects:", ", ".join(o["name"] for o in objs))


if __name__ == "__main__":
    main()
