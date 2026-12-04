"""Smoke test of the running cell (launch/sim.launch.py): objects at rest, controllers track, suction picks and
releases, cameras stream.

    ./run.sh python task/smoke_test.py

1. objects: every object model inside the source bin (gz poses).
2. pick: HOME -> above the biggest box -> cup onto its top -> /suction/set true -> lift 0.20 m (the box must
   follow, payload reading ~ its mass) -> put it back -> vent -> HOME (the box must stay).
3. gripper: 90 deg turn in 1.0 s (the rotary stage spec) and back.
4. cameras: frames on /camera/image and /camera/depth_image over 5 s of sim time.
"""
import json, os, sys
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32, String
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectoryPoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task")); sys.path.insert(0, os.path.join(ROOT, "description"))
import gzcli  # noqa: E402
from kinematics import JOINTS, fk, ik_top_down  # noqa: E402
from urdf import HOME  # noqa: E402

CELL = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
OBJ = {o["name"]: o for o in CELL["objects"]}
MOUNT_Z = CELL["mount"][2]
ARM_J, GRIP_J = JOINTS[:6], JOINTS[6]


def dur(t):
    return Duration(sec=int(t), nanosec=int((t % 1) * 1e9))


class Smoke(Node):
    def __init__(self):
        super().__init__("smoke_test", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.q, self.n, self.payload = {}, {"/camera/image": 0, "/camera/depth_image": 0}, 0.0
        self.create_subscription(JointState, "/joint_states", self._js, 10)
        for t in self.n:
            self.create_subscription(Image, t, lambda m, t=t: self.n.__setitem__(t, self.n[t] + 1), 5)
        self.create_subscription(Float32, "/suction/payload", lambda m: setattr(self, "payload", m.data), 10)
        self.suction_state = ""
        self.create_subscription(String, "/suction/state", lambda m: setattr(self, "suction_state", m.data), 10)
        self.arm = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
        self.grip = ActionClient(self, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory")
        self.suck = self.create_client(SetBool, "/suction/set")

    def _js(self, m):
        self.q.update(zip(m.name, m.position))

    def spin_for(self, sim_s):
        t0 = self.get_clock().now().nanoseconds
        while (self.get_clock().now().nanoseconds - t0) * 1e-9 < sim_s:
            rclpy.spin_once(self, timeout_sec=0.05)

    def run(self, client, joints, points):
        """points: [(t, [positions])]; returns (error code, final error per joint)."""
        assert client.wait_for_server(timeout_sec=30), "action server missing"
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = joints
        g.trajectory.points = [JointTrajectoryPoint(positions=list(map(float, p)), velocities=[0.0] * len(joints),
                                                    time_from_start=dur(t)) for t, p in points]
        f = client.send_goal_async(g); rclpy.spin_until_future_complete(self, f)
        assert f.result().accepted, "goal rejected"
        r = f.result().get_result_async(); rclpy.spin_until_future_complete(self, r)
        self.spin_for(0.3)
        err = np.array([self.q[j] for j in joints]) - np.array(points[-1][1])
        return r.result().result.error_code, err

    def move(self, q, t):
        return self.run(self.arm, ARM_J, [(t, q[:6])])

    def suction(self, on):
        assert self.suck.wait_for_service(timeout_sec=10), "/suction/set missing"
        f = self.suck.call_async(SetBool.Request(data=on)); rclpy.spin_until_future_complete(self, f)
        return f.result()


def in_bin(p):
    src = CELL["source_bin"]
    return bool((np.abs(np.array(p[:2]) - src["center"][:2]) < np.array(src["inner"]) / 2).all()
                and p[2] > CELL["table_z"])


def main():
    rclpy.init()
    n = Smoke()
    while len(n.q) < 7:
        rclpy.spin_once(n, timeout_sec=0.1)
    print("start  ", " ".join(f"{j[:-6]}={n.q[j]:+.3f}" for j in JOINTS))
    ok = True

    # 1. objects at rest in the bin
    P = gzcli.poses()
    inside = {k: in_bin(P[k][1]) for k in OBJ}
    print(f"objects in source bin: {sum(inside.values())}/{len(OBJ)}",
          "" if all(inside.values()) else [k for k, v in inside.items() if not v])
    ok &= all(inside.values())

    # 2. pick the biggest box, lift it, put it back
    box = max((k for k in OBJ if OBJ[k]["class"] == "box"), key=lambda k: OBJ[k]["size"][0] * OBJ[k]["size"][1])
    p0 = np.array(P[box][1]); top = p0[2] + OBJ[box]["size"][2] / 2 - MOUNT_Z      # base frame
    above = ik_top_down([p0[0], p0[1], top + 0.12])
    touch = ik_top_down([p0[0], p0[1], top], seed=above)            # cup face 1.5 mm proud: pressed
    lift = ik_top_down([p0[0], p0[1], top + 0.20], seed=above)
    home = np.array([HOME[j] for j in JOINTS])
    n.move(above, 3.0); n.move(touch, 2.0)
    r = n.suction(True)
    print(f"suction on {box}: success={r.success} '{r.message}' state={n.suction_state}")
    ok &= r.success and r.message == box
    n.move(lift, 2.0); n.spin_for(0.5)
    p1 = np.array(gzcli.poses()[box][1])
    print(f"lifted: box z {p0[2]:.3f} -> {p1[2]:.3f} (cup +0.203), payload {n.payload:.2f} kg (true "
          f"{OBJ[box]['mass']:.2f})")
    ok &= abs(p1[2] - p0[2] - 0.203) < 0.02 and abs(n.payload - OBJ[box]["mass"]) < 0.1
    n.move(ik_top_down([p0[0], p0[1], top + 0.004], seed=above), 2.0)
    n.suction(False)
    n.move(above, 1.5); n.spin_for(0.5)
    p2 = np.array(gzcli.poses()[box][1])
    print(f"released: box at {p2.round(3)} (picked at {p0.round(3)}), state={n.suction_state}")
    ok &= np.linalg.norm(p2 - p0) < 0.02 and n.suction_state == "off"
    code, err = n.move(home, 3.0)
    print(f"arm     result {code}  final |err| max {np.abs(err).max():.4f} rad")
    ok &= code == 0 and np.abs(err).max() < 0.01

    # 3. rotary stage: 90 deg in 1.0 s
    code, err = n.run(n.grip, [GRIP_J], [(1.0, [np.pi / 2]), (2.0, [0.0])])
    print(f"gripper result {code}  final |err| {abs(err[0]):.4f} rad")
    ok &= code == 0 and abs(err[0]) < 0.01

    # 4. cameras
    for k in n.n:
        n.n[k] = 0
    n.spin_for(5.0)
    for k, c in n.n.items():
        print(f"{k}: {c / 5.0:.1f} Hz (sim time)")
        ok &= c >= 25

    print("SMOKE TEST", "PASSED" if ok else "FAILED")
    n.destroy_node(); rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
