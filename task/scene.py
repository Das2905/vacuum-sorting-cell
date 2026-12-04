"""MoveIt planning scene of the sorting cell: the static boxes of worlds/cell.json (pedestal, tables, bin floors and
walls) and, optionally, the objects in the bin.

    ./run.sh python task/scene.py            # statics only (done by the launch file)
    ./run.sh python task/scene.py --objects  # + the objects at their current Gazebo poses (tests)

Library: static_objects(), object_collision(name, cls, size, pose), apply(node, collision_objects, ...).
"""
import argparse, json, os, sys
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
FRAME = "world"


def _pose(xyz, yaw=0.0):
    p = Pose()
    p.position.x, p.position.y, p.position.z = map(float, xyz)
    p.orientation.z, p.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
    return p


def box(name, xyz, size, yaw=0.0):
    co = CollisionObject(id=name, operation=CollisionObject.ADD)
    co.header.frame_id = FRAME
    co.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(map(float, size)))]
    co.primitive_poses = [_pose(xyz, yaw)]
    return co


def static_objects():
    return [box(s["name"], s["pos"], s["size"]) for s in CELL["statics"]]


def object_collision(name, cls, size, pose):
    """Collision shape of a bin object; pose = [x, y, z, yaw] of its centre in the world frame."""
    co = CollisionObject(id=name, operation=CollisionObject.ADD)
    co.header.frame_id = FRAME
    if cls in ("can",):
        prim = SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[float(size[2]), float(size[0] / 2)])
    elif cls == "fruit":
        prim = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[float(size[0] / 2)])
    else:                                   # boxes, the steel block and lying bottles (as their bounding box)
        prim = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(map(float, size)))
    co.primitives, co.primitive_poses = [prim], [_pose(pose[:3], pose[3] if len(pose) > 3 else 0.0)]
    return co


def remove(name):
    co = CollisionObject(id=name, operation=CollisionObject.REMOVE)
    co.header.frame_id = FRAME
    return co


def apply(node, objects=(), attached=(), timeout=60.0):
    """Apply a planning-scene diff through /apply_planning_scene; True on success."""
    cli = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    if not cli.wait_for_service(timeout_sec=timeout):
        raise RuntimeError("/apply_planning_scene not available (is move_group running?)")
    ps = PlanningScene(is_diff=True)
    ps.world.collision_objects = list(objects)
    ps.robot_state.is_diff = True
    ps.robot_state.attached_collision_objects = list(attached)
    f = cli.call_async(ApplyPlanningScene.Request(scene=ps))
    rclpy.spin_until_future_complete(node, f)
    return bool(f.result() and f.result().success)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", action="store_true", help="also add the bin objects at their Gazebo poses")
    a = ap.parse_args()
    rclpy.init()
    n = Node("cell_scene")
    objs = static_objects()
    if a.objects:
        sys.path.insert(0, os.path.join(ROOT, "task"))
        import gzcli
        P = gzcli.poses()
        for o in CELL["objects"]:
            if o["name"] in P:
                objs.append(object_collision(o["name"], o["class"], o["size"], P[o["name"]][1] + [P[o["name"]][2]]))
    ok = apply(n, objs)
    print(f"cell_scene: {'added' if ok else 'FAILED to add'} {len(objs)} collision objects", flush=True)
    n.destroy_node(); rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
