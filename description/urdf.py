"""URDF of the UR10 + rotary vacuum gripper + wrist RGB-D camera, generated from cad/arm.json (cad/export_arm.py).

    urdf(mount_xyz=(0, 0, 0.75)) -> str

Contents:
  * 8 links with the CAD meshes (visual: one STL per colour; collision: convex hull), CAD-derived inertias;
  * 7 revolute joints: the 6 UR10 joints (zero pose = arm straight up, as in the CAD) and the rotary stage;
  * frames tool0 (UR flange, face A), tcp (cup contact face C, 289.11 mm from tool0), camera_link and
    camera_optical_frame (the RGB-D camera, fixed to the wrist-3 housing, looking along the tool);
  * ros2_control (gz_ros2_control/GazeboSimSystem): position command, position + velocity state, for all 7 joints;
  * Gazebo: the RGB-D camera (colour + depth sensors) and a contact sensor on the cup face. The suction grip
    itself is added at run time by task/suction_node.py (a DetachableJoint loaded on the robot when the cup seals).
Mesh paths are absolute file:// URIs, so the URDF works in Gazebo and RViz without a ROS package.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARM = json.load(open(os.path.join(ROOT, "cad", "arm.json")))
MESH = "file://" + os.path.join(HERE, "meshes")
CONTROLLERS = os.path.join(ROOT, "config", "ros2_controllers.yaml")

ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
              "wrist_3_joint"]
GRIPPER_JOINT = "gripper_rotate_joint"
# home: camera looks straight down at the source bin (set by the task; here only the start-up state)
HOME = dict(shoulder_pan_joint=-0.2435, shoulder_lift_joint=-0.0403, elbow_joint=1.5017, wrist_1_joint=0.1093, wrist_2_joint=-1.5708, wrist_3_joint=0.0, gripper_rotate_joint=0.0)
CUP_R, CUP_FACE = 0.020, ARM["tcp"]                                  # bellows lip 40 mm, contact face C
CUP_PROUD = 0.0015
# Display colours of the UR10 body, darker than the CAD export (cad/arm.json keeps the CAD values);
# the gripper keeps its CAD colours.
SHADE = {"ur_blue": (0.03, 0.10, 0.20), "ur_grey": (0.09, 0.095, 0.105)}


def _v(x):
    return " ".join(f"{float(a):.6g}" for a in x)


def _inertial(L):
    I = np.array(L["inertia"])
    return (f'<inertial><origin xyz="{_v(L["com"])}" rpy="0 0 0"/><mass value="{L["mass"]}"/>'
            f'<inertia ixx="{I[0,0]:.7g}" ixy="{I[0,1]:.7g}" ixz="{I[0,2]:.7g}" iyy="{I[1,1]:.7g}" '
            f'iyz="{I[1,2]:.7g}" izz="{I[2,2]:.7g}"/></inertial>')


def urdf(mount_xyz=(0.0, 0.0, 0.75), name="ur10_vacuum"):
    x = [f'<?xml version="1.0"?>\n<robot name="{name}">']
    x.append('<link name="world"/>')
    x.append(f'<joint name="world_mount" type="fixed"><parent link="world"/><child link="base_link"/>'
             f'<origin xyz="{_v(mount_xyz)}" rpy="0 0 0"/></joint>')
    for ln, L in ARM["links"].items():
        x.append(f'<link name="{ln}">{_inertial(L)}')
        for k, vis in enumerate(L["visuals"]):
            c = SHADE.get(vis["mesh"].split("__")[1][:-4], vis["color"])
            x.append(f'<visual name="{ln}_v{k}"><geometry><mesh filename="{MESH}/{vis["mesh"]}"/></geometry>'
                     f'<material name="{vis["mesh"][:-4]}"><color rgba="{_v(c)} 1"/></material></visual>')
        x.append(f'<collision name="{ln}_collision"><geometry><mesh filename="{MESH}/{L["collision"]}"/></geometry>'
                 f'</collision>')
        if ln == "gripper_link":     # the bellows lip as its own collision, for the contact sensor and the seal;
            # it stands 1.5 mm proud of the gripper hull (which also contains the cup) so that it, not the hull,
            # touches the part first (stands in for the bellows compressing)
            x.append(f'<collision name="cup_face"><origin xyz="{_v(np.array(CUP_FACE) - [0, 0.004 - CUP_PROUD, 0])}" '
                     f'rpy="1.5708 0 0"/><geometry><cylinder radius="{CUP_R}" length="0.008"/></geometry>'
                     f'</collision>')
        x.append('</link>')
    for j in ARM["joints"]:
        x.append(f'<joint name="{j["name"]}" type="revolute"><parent link="{j["parent"]}"/>'
                 f'<child link="{j["child"]}"/><origin xyz="{_v(j["origin"])}" rpy="0 0 0"/>'
                 f'<axis xyz="{_v(j["axis"])}"/><limit lower="{j["lower"]}" upper="{j["upper"]}" '
                 f'velocity="{j["velocity"]}" effort="{j["effort"]}"/><dynamics damping="0.5" friction="0.0"/>'
                 f'</joint>')
    # frames: tool0 (flange, z along the tool), tcp (cup face), camera
    # in the zero pose the tool points along +y of the wrist links: rotate z onto +y (roll -90 deg)
    x.append('<link name="tool0"/><joint name="tool0_joint" type="fixed"><parent link="wrist_3_link"/>'
             f'<child link="tool0"/><origin xyz="{_v(ARM["tool0"])}" rpy="-1.5708 0 0"/></joint>')
    x.append('<link name="tcp"/><joint name="tcp_joint" type="fixed"><parent link="gripper_link"/>'
             f'<child link="tcp"/><origin xyz="{_v(ARM["tcp"])}" rpy="-1.5708 0 0"/></joint>')
    cam = ARM["camera"]
    x.append('<link name="camera_link"/><joint name="camera_joint" type="fixed">'
             f'<parent link="{cam["parent"]}"/><child link="camera_link"/>'
             f'<origin xyz="{_v(cam["xyz"])}" rpy="0 0 1.5708"/></joint>')    # camera x (view) along the tool
    x.append('<link name="camera_optical_frame"/><joint name="camera_optical_joint" type="fixed">'
             '<parent link="camera_link"/><child link="camera_optical_frame"/>'
             '<origin xyz="0 0 0" rpy="-1.5708 0 -1.5708"/></joint>')

    # ros2_control
    x.append('<ros2_control name="GazeboSimSystem" type="system"><hardware>'
             '<plugin>gz_ros2_control/GazeboSimSystem</plugin></hardware>')
    for jn in ARM_JOINTS + [GRIPPER_JOINT]:
        x.append(f'<joint name="{jn}"><command_interface name="position"/>'
                 f'<state_interface name="position"><param name="initial_value">{HOME[jn]}</param></state_interface>'
                 '<state_interface name="velocity"/></joint>')
    x.append('</ros2_control>')
    x.append('<gazebo><plugin filename="gz_ros2_control-system" name="gz_ros2_control::GazeboSimROS2ControlPlugin">'
             f'<parameters>{CONTROLLERS}</parameters></plugin></gazebo>')

    # RGB-D camera (wide enough for a 120 mm box at any yaw: >= 50.2 deg needed, design study p. 9).
    # Two sensors on the same frame (colour + depth): the combined rgbd_camera crashes ogre2 on Metal (macOS).
    cam_common = ('<horizontal_fov>1.2043</horizontal_fov><image><width>640</width><height>480</height>{fmt}'
                  '</image><clip><near>0.10</near><far>3.0</far></clip>')
    x.append('<gazebo reference="camera_link"><sensor name="wrist_rgb" type="camera">'
             '<always_on>1</always_on><update_rate>15</update_rate><visualize>false</visualize>'
             '<topic>camera/image</topic><gz_frame_id>camera_optical_frame</gz_frame_id><camera>'
             + cam_common.format(fmt="<format>R8G8B8</format>") +
             '<noise><type>gaussian</type><mean>0</mean><stddev>0.004</stddev></noise></camera></sensor>'
             '<sensor name="wrist_depth" type="depth_camera">'
             '<always_on>1</always_on><update_rate>15</update_rate><visualize>false</visualize>'
             '<topic>camera/depth_image</topic><gz_frame_id>camera_optical_frame</gz_frame_id><camera>'
             + cam_common.format(fmt="<format>R_FLOAT32</format>") + '</camera></sensor></gazebo>')
    # contact sensor on the bellows lip
    x.append('<gazebo reference="gripper_link"><sensor name="cup_contact" type="contact">'
             '<always_on>1</always_on><update_rate>100</update_rate><topic>/suction/contact</topic>'
             '<contact><collision>cup_face</collision><topic>/suction/contact</topic></contact></sensor></gazebo>')
    x.append('</robot>')
    return "\n".join(x)


if __name__ == "__main__":
    import sys
    print(urdf())
