"""Recorder for the video (started by the launch with record:=true; stop with Ctrl-C / end of the launch).

Writes a new folder out/recording/<date-time>/ (the name of the newest is in out/recording/latest.txt):
  scene/<sim ms>.jpg    fixed scene camera, 1280x720 at 15 Hz (gz-transport, not through the ROS bridge)
  wrist/<sim ms>.jpg    wrist colour camera, decimated to 15 Hz
  detect/<sim ms>.jpg   /perception/debug_image (boxes and grasp points of every detection)
  live/<sim ms>.jpg     gz /perception/live_image (the live YOLO view, when the detector node runs it)
  signals.jsonl         one JSON object per line, sim time t [s]:
                        {"k": "q", "q": [7 joints]}                    joint states, decimated to 50 Hz
                        {"k": "suction", "state", "vac", "payload", "obj"}  on every change, at most 20 Hz
                        {"k": "status", ...}                            /sorter/status messages (task phases)
                        {"k": "ctl", "n", "rp", "rv", "ra", "fp", "fv"}  arm controller reference (position,
                                                                        velocity, acceleration) and feedback, 50 Hz
"""
import json, os, queue, signal, sys, threading, time
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image as RosImage, JointState
from std_msgs.msg import Float32, String
from control_msgs.msg import JointTrajectoryControllerState
from gz.transport13 import Node as GzNode
from gz.msgs10.image_pb2 import Image as GzImage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from kinematics import JOINTS  # noqa: E402

RATE = 15.0


class Recorder(Node):
    def __init__(self, out):
        super().__init__("recorder", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.out = out
        for d in ("scene", "wrist", "detect", "live"):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        self.sig = open(os.path.join(out, "signals.jsonl"), "w")
        self.lock = threading.Lock()
        self.jobs = queue.Queue(maxsize=200)
        self.last = {"scene": -1.0, "wrist": -1.0, "live": -1.0, "q": -1.0, "suction": -1.0, "ctl": -1.0}
        self.suc = dict(state="", vac=0.0, payload=0.0, obj="")
        self.suc_written = None
        self.n = {"scene": 0, "wrist": 0, "detect": 0, "live": 0}
        threading.Thread(target=self._writer, daemon=True).start()
        self.gz = GzNode()
        self.gz.subscribe(GzImage, "/scene_camera/image", lambda m: self._gz_image("scene", m))
        self.gz.subscribe(GzImage, "/camera/image", lambda m: self._gz_image("wrist", m))
        self.create_subscription(RosImage, "/perception/debug_image", self._detect, 5)
        self.gz.subscribe(GzImage, "/perception/live_image", lambda m: self._gz_image("live", m))
        self.create_subscription(JointState, "/joint_states", self._js, 50)
        self.create_subscription(String, "/sorter/status", self._status, 50)
        self.create_subscription(JointTrajectoryControllerState, "/arm_controller/controller_state", self._ctl, 100)
        for k, typ in (("state", String), ("vac", Float32), ("payload", Float32), ("obj", String)):
            topic = {"state": "/suction/state", "vac": "/suction/vacuum", "payload": "/suction/payload",
                     "obj": "/suction/object"}[k]
            self.create_subscription(typ, topic, lambda m, k=k: self._suction(k, m.data), 20)
        self.create_timer(5.0, lambda: self.get_logger().info(
            f"recording: {self.n['scene']} scene, {self.n['wrist']} wrist, {self.n['detect']} detection frames"))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def write(self, **kw):
        with self.lock:
            self.sig.write(json.dumps(kw) + "\n")

    # --- images -------------------------------------------------------------------------------------------------
    def _gz_image(self, kind, m):
        t = m.header.stamp.sec + m.header.stamp.nsec * 1e-9
        if t - self.last[kind] < 1.0 / RATE - 1e-3:
            return
        self.last[kind] = t
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        try:
            self.jobs.put_nowait((kind, t, img.copy()))
        except queue.Full:
            pass

    def _detect(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        if m.encoding == "bgr8":                                         # older detector nodes published bgr8
            img = img[:, :, ::-1]
        self.jobs.put((("detect", t, img.copy())))

    def _writer(self):
        while True:
            kind, t, rgb = self.jobs.get()
            cv2.imwrite(os.path.join(self.out, kind, f"{int(round(t * 1000)):010d}.jpg"),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.n[kind] += 1

    # --- signals ------------------------------------------------------------------------------------------------
    def _js(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if t - self.last["q"] < 0.02 - 1e-4:
            return
        d = dict(zip(m.name, m.position))
        if all(j in d for j in JOINTS):
            self.last["q"] = t
            self.write(t=round(t, 4), k="q", q=[round(d[j], 5) for j in JOINTS])

    def _ctl(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if t - self.last["ctl"] < 0.02 - 1e-4:
            return
        self.last["ctl"] = t
        r = lambda v: [round(x, 6) for x in v]                     # noqa: E731
        self.write(t=round(t, 4), k="ctl", n=list(m.joint_names), rp=r(m.reference.positions),
                   rv=r(m.reference.velocities), ra=r(m.reference.accelerations), fp=r(m.feedback.positions),
                   fv=r(m.feedback.velocities))

    def _suction(self, k, v):
        self.suc[k] = round(v, 3) if isinstance(v, float) else v
        t = self.now()
        cur = (self.suc["state"], round(self.suc["vac"], 1), round(self.suc["payload"], 2), self.suc["obj"])
        if cur != self.suc_written and t - self.last["suction"] >= 0.05:
            self.last["suction"], self.suc_written = t, cur
            self.write(t=round(t, 4), k="suction", **self.suc)

    def _status(self, m):
        self.write(t=round(self.now(), 4), k="status", **json.loads(m.data))

    def close(self):
        while not self.jobs.empty():
            time.sleep(0.05)
        self.sig.close()


def main():
    rec_root = os.path.join(ROOT, "out", "recording")
    out = os.path.join(rec_root, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    open(os.path.join(rec_root, "latest.txt"), "w").write(os.path.basename(out) + "\n")
    rclpy.init()
    r = Recorder(out)
    r.get_logger().info(f"recording to {out}")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        rclpy.spin(r)
    except KeyboardInterrupt:
        pass
    finally:
        r.close()


if __name__ == "__main__":
    main()
