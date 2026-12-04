"""Vacuum gripper model (ROS 2 node): pump, seal check, attach / vent, vacuum and payload readings.

The single Ø40 bellows cup of the design study (Single_cup_portfolio.pdf):
  * pump-down to 56.3 kPa abs takes ~0.40 s; the vacuum is confirmed before the lift;
  * ideal holding force 31.8 N (45 kPa on the Ø30 effective area): heavier loads (m g > 31.8 N) do not hold;
  * venting releases the part.
Which object the cup is on comes from the contact sensor on the cup face (no ground truth). In Gazebo the grip is
a DetachableJoint added to the robot at run time (gz-sim 8 attaches it as soon as it loads), one per object: the
first grip of an object loads it, venting detaches it, later grips of the same object attach it again through its
attach topic (so the number of plugins stays at most the number of objects). Attach and detach go out through
gz-transport publishers that are kept from the first grip on (they are found by the time they are needed: the
gz command line needs ~1 s per message to find its subscriber, and the arm stood still meanwhile); a publisher that
has no subscriber yet falls back to the command line.

Interface
  service /suction/set (std_srvs/SetBool): true = pump on (returns after the pump-down: success = sealed,
          message = object name or reason), false = vent.
  topics  /suction/state (std_msgs/String): off | pumping | sealed | no_seal | lost
          /suction/vacuum (std_msgs/Float32): absolute pressure at the cup, kPa
          /suction/payload (std_msgs/Float32): estimated held mass, kg (wrist payload estimate, 2 % noise)
          /suction/object (std_msgs/String): name of the held object ('' if none)
"""
import json, os, sys, threading, time
import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Float32, String
from std_srvs.srv import SetBool
from ros_gz_interfaces.msg import Contacts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
import gzcli  # noqa: E402
from gz.msgs10.empty_pb2 import Empty  # noqa: E402
from gz.transport13 import Node as GzNode  # noqa: E402

P_ATM, P_SEALED, P_LEAK = 101.3, 56.3, 97.0      # kPa abs: vented, sealed (design study), open cup (no seal)
PUMP_DOWN_S = 0.40
HOLD_N = 31.8                                    # ideal holding force of the cup
G = 9.81
ROBOT = "ur10_vacuum"
PARENT_LINK = "gripper_link"


class Suction(Node):
    def __init__(self):
        super().__init__("suction", parameter_overrides=[Parameter("use_sim_time", value=True)])
        cell = json.load(open(os.path.join(ROOT, "worlds", "cell.json")))
        self.mass = {o["name"]: o["mass"] for o in cell["objects"]}
        self.rng = np.random.default_rng(1)
        self.state, self.vac, self.held, self.n_grips = "off", P_ATM, "", 0
        self.detach_topic = None
        self.joints = set()                          # objects whose DetachableJoint is loaded (one per object)
        self.touch = {}                              # object -> last sim time the cup face touched it
        self.robot_id = None
        self.gz, self.pubs = GzNode(), {}            # gz-transport publishers, by topic
        self.lock = threading.Lock()
        cb = ReentrantCallbackGroup()
        self.create_subscription(Contacts, "/suction/contact", self._contact, 20, callback_group=cb)
        self.create_service(SetBool, "/suction/set", self._set, callback_group=cb)
        self.p_state = self.create_publisher(String, "/suction/state", 10)
        self.p_vac = self.create_publisher(Float32, "/suction/vacuum", 10)
        self.p_pay = self.create_publisher(Float32, "/suction/payload", 10)
        self.p_obj = self.create_publisher(String, "/suction/object", 10)
        self.create_timer(0.05, self._publish, callback_group=cb)

    # --- inputs -------------------------------------------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _contact(self, msg):
        t = self.now()
        for c in msg.contacts:
            for e in (c.collision1, c.collision2):
                model = e.name.split("::")[0]
                if model in self.mass:
                    self.touch[model] = t

    def sleep_sim(self, s, wall_cap=10.0):
        """Wait s seconds of sim time (at most wall_cap s of wall time: never hang if /clock stops arriving)."""
        t0, w0 = self.now(), time.time()
        while self.now() - t0 < s and time.time() - w0 < wall_cap:
            time.sleep(0.01)

    # --- grip ---------------------------------------------------------------------------------------------------
    def _set(self, req, res):
        with self.lock:
            if req.data:
                res.success, res.message = self.grip()
            else:
                self.vent()
                res.success, res.message = True, "vented"
        return res

    def send(self, topic, n=2):
        """Empty message(s) on a gz topic: through the kept publisher, or the command line if nobody listens yet."""
        if topic not in self.pubs:
            self.pubs[topic] = self.gz.advertise(topic, Empty)
        p = self.pubs[topic]
        for _ in range(n):
            if not (p.valid() and p.has_connections() and p.publish(Empty())):
                gzcli.publish_empty(topic)

    def grip(self):
        if self.held:
            return True, self.held
        self.state = "pumping"
        t0 = self.now()
        self.sleep_sim(PUMP_DOWN_S)
        touching = [o for o, t in self.touch.items() if t >= t0 - 0.1]
        if not touching:
            self.state, self.vac = "no_seal", P_LEAK
            return False, "no object under the cup"
        obj = max(touching, key=lambda o: self.touch[o])
        if self.mass[obj] * G > HOLD_N:                      # the cup seals but cannot carry the weight
            self.state, self.vac = "no_seal", 75.0
            return False, f"{obj} heavier than the holding force"
        base = f"/suction/{obj}"
        if obj in self.joints:                               # this object's joint is loaded: attach again
            self.send(f"{base}/attach")
        else:                                                # first grip of this object: load its joint
            if self.robot_id is None:
                self.robot_id = gzcli.poses()[ROBOT][0]
            xml = (f"<parent_link>{PARENT_LINK}</parent_link><child_model>{obj}</child_model>"
                   f"<child_link>link</child_link><attach_topic>{base}/attach</attach_topic>"
                   f"<detach_topic>{base}/detach</detach_topic><output_topic>{base}/state</output_topic>")
            ok = gzcli.add_system(self.robot_id, "gz::sim::systems::DetachableJoint",
                                  "gz-sim-detachable-joint-system", xml)
            # a timed-out request can still be applied late (and the joint attaches on load): look for its topics
            for _ in range(0 if ok else 20):
                if f"{base}/detach" in gzcli.gz("topic", "-l"):
                    ok = True
                    break
                time.sleep(0.5)
            if not ok:
                self.detach_topic = f"{base}/detach"         # venting still sends a detach, in case it loads later
                self.state, self.vac = "no_seal", P_LEAK
                return False, "gazebo refused the suction joint"
            self.joints.add(obj)
            for t in ("attach", "detach"):                   # publishers now: discovered before they are used
                self.pubs[f"{base}/{t}"] = self.gz.advertise(f"{base}/{t}", Empty)
        self.n_grips += 1
        self.detach_topic = f"{base}/detach"
        self.held, self.state, self.vac = obj, "sealed", P_SEALED
        self.get_logger().info(f"sealed on {obj} ({self.mass[obj]:.2f} kg)")
        return True, obj

    def vent(self):
        if self.detach_topic:
            self.send(self.detach_topic)
            self.get_logger().info(f"vented, released {self.held}")
        self.detach_topic, self.held, self.state, self.vac = None, "", "off", P_ATM

    # --- outputs ------------------------------------------------------------------------------------------------
    def _publish(self):
        self.p_state.publish(String(data=self.state))
        self.p_vac.publish(Float32(data=float(self.vac)))
        m = self.mass.get(self.held, 0.0)
        self.p_pay.publish(Float32(data=float(m * (1 + 0.02 * self.rng.standard_normal())) if m else 0.0))
        self.p_obj.publish(String(data=self.held))


def main():
    rclpy.init()
    n = Suction()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(n)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
