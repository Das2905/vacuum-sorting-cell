"""MoveIt 2 configuration of the UR10 + rotary vacuum gripper, generated from the same data as the URDF.

    from params import move_group_params, srdf
    move_group_params() -> dict of ROS parameters for move_group (and for any MoveIt client)

Groups
  arm          chain base_link -> tool0 (the 6 UR joints; KDL IK)   - Cartesian moves (Pilz LIN)
  gripper      gripper_rotate_joint (the rotary stage)
  arm_gripper  chain base_link -> tcp (7 joints; KDL IK)            - joint-space moves, cup turning on the way
End effector   vacuum_gripper on tool0
Pipelines      ompl (RRTConnect, collision-free transit) and pilz_industrial_motion_planner (PTP / LIN / CIRC)
Limits         UR10: base/shoulder 120 deg/s, elbow/wrists 180 deg/s; rotary stage 30 rpm peak, 6.283 rad/s^2
               (design study). Cartesian: 2.0 m/s^2 (lifting limit at 1.08 kg); while holding a part the task scales
               the acceleration down to the 1 m/s^2 sideways limit.
Self-collision matrix: moveit_config/acm.json (adjacent / default / always / never pairs, made by
moveit_config/make_acm.py by sampling, like the MoveIt Setup Assistant).
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "description"))
from urdf import HOME, urdf  # noqa: E402

ARM = json.load(open(os.path.join(ROOT, "cad", "arm.json")))
CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
ARM_JOINTS = [j["name"] for j in ARM["joints"]][:6]
GRIPPER_JOINT = "gripper_rotate_joint"
ACM_FILE = os.path.join(HERE, "acm.json")

# acceleration limits (UR does not publish them; conservative values for a 10 kg-class arm) [rad/s^2]
ACC = dict(shoulder_pan_joint=2.5, shoulder_lift_joint=2.5, elbow_joint=3.0, wrist_1_joint=4.0, wrist_2_joint=4.0,
           wrist_3_joint=4.0, gripper_rotate_joint=6.283)


def adjacent_pairs():
    """Links joined by a joint (incl. the world mount)."""
    return [(j["parent"], j["child"]) for j in ARM["joints"]]


def disabled_pairs(include_acm=True):
    pairs = [(a, b, "Adjacent") for a, b in adjacent_pairs()]
    if include_acm and os.path.exists(ACM_FILE):
        pairs += [tuple(p) for p in json.load(open(ACM_FILE))["disabled"]]
    seen, out = set(), []
    for a, b, why in pairs:
        k = tuple(sorted((a, b)))
        if k not in seen:
            seen.add(k)
            out.append((a, b, why))
    return out


def srdf(include_acm=True):
    x = ['<?xml version="1.0"?>', '<robot name="ur10_vacuum">']
    x.append('<group name="arm"><chain base_link="base_link" tip_link="tool0"/></group>')
    x.append(f'<group name="gripper"><joint name="{GRIPPER_JOINT}"/></group>')
    # the 7-joint chain to the cup face (its own IK solver: Pilz needs one even for PTP)
    x.append('<group name="arm_gripper"><chain base_link="base_link" tip_link="tcp"/></group>')
    x.append('<group_state name="home" group="arm">' +
             "".join(f'<joint name="{j}" value="{HOME[j]}"/>' for j in ARM_JOINTS) + '</group_state>')
    x.append('<group_state name="home" group="arm_gripper">' +
             "".join(f'<joint name="{j}" value="{HOME[j]}"/>' for j in ARM_JOINTS + [GRIPPER_JOINT]) +
             '</group_state>')
    x.append('<end_effector name="vacuum_gripper" parent_link="tool0" group="gripper" parent_group="arm"/>')
    for a, b, why in disabled_pairs(include_acm):
        x.append(f'<disable_collisions link1="{a}" link2="{b}" reason="{why}"/>')
    x.append('</robot>')
    return "\n".join(x)


def joint_limits():
    lim = {}
    for j in ARM["joints"]:
        lim[j["name"]] = dict(has_velocity_limits=True, max_velocity=float(j["velocity"]),
                              has_acceleration_limits=True, max_acceleration=ACC[j["name"]],
                              has_deceleration_limits=True, max_deceleration=-ACC[j["name"]])
    return lim


ADAPTERS = ["default_planning_request_adapters/ResolveConstraintFrames",
            "default_planning_request_adapters/ValidateWorkspaceBounds",
            "default_planning_request_adapters/CheckStartStateBounds",
            "default_planning_request_adapters/CheckStartStateCollision"]


def move_group_params(use_sim_time=True):
    ompl_group = dict(planner_configs=["RRTConnectkConfigDefault"], projection_evaluator="joints(shoulder_pan_joint,"
                      "shoulder_lift_joint)", longest_valid_segment_fraction=0.005)
    return {
        "use_sim_time": use_sim_time,
        "robot_description": urdf(mount_xyz=tuple(CELL["mount"])),
        "robot_description_semantic": srdf(),
        "robot_description_kinematics": {
            g: dict(kinematics_solver="kdl_kinematics_plugin/KDLKinematicsPlugin",
                    kinematics_solver_search_resolution=0.005, kinematics_solver_timeout=0.05)
            for g in ("arm", "arm_gripper")},
        "robot_description_planning": {
            "joint_limits": joint_limits(),
            "cartesian_limits": dict(max_trans_vel=1.0, max_trans_acc=2.0, max_trans_dec=-2.0, max_rot_vel=1.57)},
        "planning_pipelines": ["ompl", "pilz_industrial_motion_planner"],
        "default_planning_pipeline": "ompl",
        "ompl": {
            "planning_plugins": ["ompl_interface/OMPLPlanner"],
            "request_adapters": ADAPTERS,
            "response_adapters": ["default_planning_response_adapters/AddTimeOptimalParameterization",
                                  "default_planning_response_adapters/ValidateSolution",
                                  "default_planning_response_adapters/DisplayMotionPath"],
            "planner_configs": {"RRTConnectkConfigDefault": {"type": "geometric::RRTConnect", "range": 0.0}},
            "arm": ompl_group, "arm_gripper": ompl_group,
        },
        "pilz_industrial_motion_planner": {
            "planning_plugins": ["pilz_industrial_motion_planner/CommandPlanner"],
            "default_planner_config": "PTP",
            "request_adapters": ADAPTERS,
            "response_adapters": ["default_planning_response_adapters/ValidateSolution",
                                  "default_planning_response_adapters/DisplayMotionPath"],
        },
        "capabilities": "pilz_industrial_motion_planner/MoveGroupSequenceAction "
                        "pilz_industrial_motion_planner/MoveGroupSequenceService",
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "moveit_simple_controller_manager": {
            "controller_names": ["arm_controller", "gripper_controller"],
            "arm_controller": dict(type="FollowJointTrajectory", action_ns="follow_joint_trajectory", default=True,
                                   joints=ARM_JOINTS),
            "gripper_controller": dict(type="FollowJointTrajectory", action_ns="follow_joint_trajectory",
                                       default=True, joints=[GRIPPER_JOINT]),
        },
        "trajectory_execution": dict(allowed_execution_duration_scaling=1.5, allowed_goal_duration_margin=1.0,
                                     allowed_start_tolerance=0.02, execution_duration_monitoring=True),
        "publish_planning_scene": True, "publish_geometry_updates": True, "publish_state_updates": True,
        "publish_transforms_updates": True, "publish_robot_description_semantic": True,
        "monitor_dynamics": False,
    }


if __name__ == "__main__":
    print(srdf())
