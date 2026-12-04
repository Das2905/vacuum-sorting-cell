"""Gazebo sorting cell + UR10 vacuum robot + ros2_control + suction + bridges.

    ./run.sh ros2 launch launch/sim.launch.py [gui:=true] [world:=worlds/sorting_cell.sdf]

* the robot (URDF from description/urdf.py, converted with `gz sdf -p`) is written into a copy of the world,
  out/sorting_cell_robot.sdf (spawning it with ros_gz_sim create can time out while the server loads the meshes
  and then create the robot twice);
* gz server, started paused (and on macOS the GUI as a separate process); task/cell_start.py runs it once loaded;
* robot_state_publisher; then joint_state_broadcaster, arm_controller, gripper_controller;
* task/suction_node.py: the vacuum gripper (/suction/set, /suction/state, /suction/vacuum, /suction/payload);
* ros_gz_bridge: /clock, the wrist RGB-D camera, the cup contact sensor;
* MoveIt 2 move_group (moveit_config/params.py) and the static planning scene (task/scene.py) [moveit:=true];
  RViz with the MotionPlanning panel [rviz:=true];
* perception/detector_node.py (/perception/detect) once perception/bin_yolo.onnx has been trained;
* record:=true: a fixed 1280x720 scene camera in the world and task/recorder.py (frames + task signals for the
  video, out/recording/).
"""
import json, os, re, subprocess, sys
import numpy as np
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "description")); sys.path.insert(0, os.path.join(ROOT, "moveit_config"))
from urdf import urdf  # noqa: E402
from params import move_group_params  # noqa: E402


SCENE_EYE, SCENE_AT, SCENE_HFOV = (2.45, -1.8, 2.2), (0.05, 0.3, 1.1), 1.0


def scene_camera(rate=15):
    """Static camera model looking at the cell (gz cameras look along +x: yaw/pitch from the eye -> target line)."""
    d = np.subtract(SCENE_AT, SCENE_EYE)
    yaw, pitch = np.arctan2(d[1], d[0]), np.arctan2(-d[2], np.hypot(d[0], d[1]))
    return f"""
    <model name="scene_camera"><static>true</static>
      <pose>{SCENE_EYE[0]} {SCENE_EYE[1]} {SCENE_EYE[2]} 0 {pitch:.5f} {yaw:.5f}</pose>
      <link name="link"><sensor name="scene_cam" type="camera">
        <topic>scene_camera/image</topic><update_rate>{rate}</update_rate><always_on>1</always_on>
        <camera><horizontal_fov>{SCENE_HFOV}</horizontal_fov><image><width>1280</width><height>720</height>
          <format>R8G8B8</format></image><clip><near>0.1</near><far>20</far></clip></camera>
      </sensor></link>
    </model>
"""


def robot_world(world, record=False):
    """Write the URDF and a copy of the world with the robot model in it; returns (urdf text, world path)."""
    cell = json.load(open(os.path.join(os.path.dirname(world), "cell.json")))
    desc = urdf(mount_xyz=tuple(cell["mount"]))
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    urdf_path = os.path.join(ROOT, "out", "ur10_vacuum.urdf")
    open(urdf_path, "w").write(desc)
    model = subprocess.run(["gz", "sdf", "-p", urdf_path], capture_output=True, text=True, check=True).stdout
    model = model[model.index("<model"):model.rindex("</model>") + len("</model>")]
    # the URDF -> SDF conversion renames the cup collision: point the contact sensor at the new name
    cup = re.search(r"<collision name='([^']*cup_face[^']*)'", model).group(1)
    model = model.replace("<collision>cup_face</collision>", f"<collision>{cup}</collision>")
    txt = open(world).read()
    wdir = os.path.dirname(os.path.abspath(world))                 # the hall's meshes and textures are given
    for tag in ("uri", "albedo_map"):                              # relative to the world file: the copy lives in out/
        txt = txt.replace(f"<{tag}>hall/", f"<{tag}>file://{wdir}/hall/" if tag == "uri" else f"<{tag}>{wdir}/hall/")
    k = txt.rindex("</world>")
    path = os.path.join(ROOT, "out", "sorting_cell_robot.sdf")
    open(path, "w").write(txt[:k] + model + "\n" + (scene_camera() if record else "") + txt[k:])
    return desc, path


def setup(context):
    world = os.path.join(ROOT, LaunchConfiguration("world").perform(context))
    record = LaunchConfiguration("record").perform(context).lower() == "true"
    desc, world_run = robot_world(world, record)
    gui = LaunchConfiguration("gui").perform(context).lower() == "true"

    acts = [ExecuteProcess(cmd=["gz", "sim", "-s", "-v", "2", world_run], output="screen", name="gz_server")]
    if gui:
        acts.append(ExecuteProcess(cmd=["gz", "sim", "-g", "-v", "1"], output="log", name="gz_gui"))
    acts.append(Node(package="robot_state_publisher", executable="robot_state_publisher", output="log",
                     parameters=[{"robot_description": desc, "use_sim_time": True}]))
    # /clock gets a bridge of its own: behind the camera images it arrived late and in bursts, and every node
    # that waits on sim time stood still meanwhile
    acts.append(Node(package="ros_gz_bridge", executable="parameter_bridge", name="clock_bridge", output="log",
                     parameters=[{"use_sim_time": True}], arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]))
    acts.append(Node(package="ros_gz_bridge", executable="parameter_bridge", name="sensor_bridge", output="log",
                     parameters=[{"use_sim_time": True}],
                     arguments=["/camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
                                "/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
                                "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                                "/suction/contact@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts"]))
    # (the detection images for the Gazebo window are published on gz-transport by the detector node itself)
    acts.append(ExecuteProcess(cmd=[sys.executable, os.path.join(ROOT, "task", "suction_node.py")], output="screen",
                               name="suction"))

    # the server starts paused; cell_start runs it once the world and the robot are loaded
    start = ExecuteProcess(cmd=[sys.executable, os.path.join(ROOT, "task", "cell_start.py")], output="screen",
                           name="cell_start")
    acts.append(start)
    spawners = [Node(package="controller_manager", executable="spawner", output="screen",
                     arguments=[c, "--controller-manager", "/controller_manager",
                                "--controller-manager-timeout", "120"])
                for c in ("joint_state_broadcaster", "arm_controller", "gripper_controller")]
    # joint_state_broadcaster first, then the two trajectory controllers (one switch at a time)
    acts.append(RegisterEventHandler(OnProcessExit(target_action=start, on_exit=[spawners[0]])))
    acts.append(RegisterEventHandler(OnProcessExit(target_action=spawners[0], on_exit=spawners[1:])))

    if LaunchConfiguration("moveit").perform(context).lower() == "true":
        mg = move_group_params()
        acts.append(Node(package="moveit_ros_move_group", executable="move_group", output="log", parameters=[mg]))
        acts.append(ExecuteProcess(cmd=[sys.executable, os.path.join(ROOT, "task", "scene.py")], output="screen",
                                   name="cell_scene"))
    if os.path.exists(os.path.join(ROOT, "perception", "bin_yolo.onnx")):          # trained detector available
        live = "4" if gui or record else "0"           # the live YOLO view only when someone watches
        acts.append(ExecuteProcess(cmd=[sys.executable, os.path.join(ROOT, "perception", "detector_node.py"),
                                        "--live-hz", live], output="screen", name="perception"))
        if LaunchConfiguration("rviz").perform(context).lower() == "true":
            acts.append(Node(package="rviz2", executable="rviz2", output="log",
                             arguments=["-d", os.path.join(ROOT, "config", "moveit.rviz")],
                             parameters=[{k: mg[k] for k in ("robot_description", "robot_description_semantic",
                                                             "robot_description_kinematics", "use_sim_time")}]))
    if record:
        acts.append(ExecuteProcess(cmd=[sys.executable, os.path.join(ROOT, "task", "recorder.py")], output="screen",
                                   name="recorder"))
    return acts


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("world", default_value="worlds/sorting_cell.sdf"),
        DeclareLaunchArgument("moveit", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("record", default_value="false"),
        OpaqueFunction(function=setup),
    ])
