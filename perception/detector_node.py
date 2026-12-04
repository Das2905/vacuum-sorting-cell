"""Perception node: YOLO + depth on the wrist camera, on request.

    ./run.sh python perception/detector_node.py [--live-hz 5]   (started by the launch when bin_yolo.onnx exists)

service /perception/detect (std_srvs/Trigger): uses the first colour + depth frames taken after the call (the arm
        must be still), returns success and a JSON list of objects in `message`:
        {cls, score, box [px], xyz [world m], normal, yaw [rad], top_size [m], height [m], flatness_mm, seal_ok,
         complete, occluded}
topics  /perception/detections (vision_msgs/Detection3DArray, frame world): grasp point + yaw as the box pose,
        top-face size x height as the box size, class and score as the hypothesis
        /perception/debug_image (sensor_msgs/Image, rgb8): boxes, classes, grasp points (also published on the gz
        topic of the same name, for the Gazebo window). On the sorter's 'scan' and 'closeup'
        status (/sorter/status) the last image is drawn again with its decisions: the part it picks next, the parts
        it leaves in the bin because they are too heavy.
        /perception/live_image (gz topic, gz.msgs.Image RGB_INT8), with --live-hz > 0: YOLO + depth on the wrist camera
        all the time (live_hz frames a second), with the sorter's decisions on it (the next pick and the parts too
        heavy, matched by their position in the cell, so the marks follow the parts as the camera moves) and what
        the task is doing. Only to watch (the Gazebo window, the recorder): the task uses /perception/detect.
        Both images go to Gazebo on gz-transport directly: through the ROS bridge they held up the clock.
"""
import argparse, json, os, sys, threading, time
import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Pose
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vision_msgs.msg import BoundingBox3D, Detection3D, Detection3DArray, ObjectHypothesisWithPose
from gz.msgs10.image_pb2 import Image as GzImage
from gz.transport13 import Node as GzNode

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camera as C  # noqa: E402
from detector import Detector, draw  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "task"))
from kinematics import JOINTS  # noqa: E402


def stamp_s(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


class DetectorNode(Node):
    def __init__(self, live_hz=0.0):
        super().__init__("perception", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.det = Detector()
        self.det_lock = threading.Lock()                    # the live view and the service share the network
        self.task = dict(phase="", cycle=0, cls="", target=None, flagged=[], t_detect=-1.0)
        self.rgb = self.depth = None
        self.q = {}
        self.lock = threading.Lock()
        cb = ReentrantCallbackGroup()
        self.create_subscription(Image, "/camera/image", self._rgb, 2, callback_group=cb)
        self.create_subscription(Image, "/camera/depth_image", self._depth, 2, callback_group=cb)
        self.create_subscription(JointState, "/joint_states", self._js, 20, callback_group=cb)
        self.create_service(Trigger, "/perception/detect", self._detect, callback_group=cb)
        self.p_det = self.create_publisher(Detection3DArray, "/perception/detections", 5)
        self.p_img = self.create_publisher(Image, "/perception/debug_image", 2)
        self.last = None                                    # (rgb, objects, header) of the last detection
        self.create_subscription(String, "/sorter/status", self._status, 10, callback_group=cb)
        self.gz = GzNode()
        self.gz_dbg = self.gz.advertise("/perception/debug_image", GzImage)
        self.gz_live = self.gz.advertise("/perception/live_image", GzImage)
        if live_hz > 0:
            self.create_timer(1.0 / live_hz, self._live, callback_group=cb)
        self.get_logger().info("perception ready (/perception/detect)")

    def _rgb(self, m):
        with self.lock:
            self.rgb = m

    def _depth(self, m):
        with self.lock:
            self.depth = m

    def _js(self, m):
        with self.lock:
            self.q.update(zip(m.name, m.position))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _detect(self, req, res):
        t_req = self.now()
        self.task["t_detect"] = t_req
        t0 = time.time()
        while True:                                         # fresh frames, taken after the request
            with self.lock:
                rgb, depth, q = self.rgb, self.depth, dict(self.q)
            if rgb and depth and stamp_s(rgb.header) > t_req and stamp_s(depth.header) > t_req and len(q) >= 7:
                break
            if time.time() - t0 > 10.0:
                res.success, res.message = False, "no fresh camera frames"
                return res
            time.sleep(0.01)
        img = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3)
        dep = np.frombuffer(depth.data, np.float32).reshape(depth.height, depth.width)
        qv = np.array([q[j] for j in JOINTS])
        with self.det_lock:
            objs = self.det(img, dep, qv)
        T = C.cam_pose(qv)
        for o in objs:
            o["uv"] = C.project([o["xyz"]], T)[0][0].tolist()
        self._publish(objs, depth.header.stamp, img)
        res.success = True
        res.message = json.dumps([{k: v for k, v in o.items() if k != "uv"} for o in objs])
        return res

    def _publish(self, objs, stamp, img):
        arr = Detection3DArray()
        arr.header.frame_id, arr.header.stamp = "world", stamp
        for o in objs:
            d = Detection3D()
            d.header = arr.header
            p = Pose()
            p.position.x, p.position.y, p.position.z = o["xyz"]
            p.orientation.z, p.orientation.w = float(np.sin(o["yaw"] / 2)), float(np.cos(o["yaw"] / 2))
            d.bbox = BoundingBox3D(center=p)
            d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = o["top_size"][0], o["top_size"][1], o["height"]
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = o["cls"], o["score"]
            h.pose.pose = p
            d.results = [h]
            arr.detections.append(d)
        self.p_det.publish(arr)
        self.last = (img, objs, arr.header)
        self._image(draw(img, objs), arr.header)

    def _image(self, bgr, header):
        dbg = np.ascontiguousarray(bgr[:, :, ::-1])                         # BGR drawing -> rgb8 (Gazebo's panel)
        m = Image(height=dbg.shape[0], width=dbg.shape[1], encoding="rgb8", step=dbg.shape[1] * 3, data=dbg.tobytes())
        m.header = header
        self.p_img.publish(m)
        self.gz_publish(self.gz_dbg, dbg, header.stamp)

    @staticmethod
    def gz_publish(pub, rgb, stamp):
        m = GzImage(width=rgb.shape[1], height=rgb.shape[0], step=rgb.shape[1] * 3, data=rgb.tobytes(),
                    pixel_format_type=3)                                  # RGB_INT8
        m.header.stamp.sec, m.header.stamp.nsec = stamp.sec, stamp.nanosec
        pub.publish(m)

    def _status(self, m):
        """The sorter's decisions drawn on the last detection image (the overview: 'closeup' is sent before the
        close-up detection)."""
        try:
            s = json.loads(m.data)
        except ValueError:
            return
        self._task(s)
        if s.get("phase") not in ("scan", "closeup") or self.last is None:
            return
        img, objs, header = self.last
        near = lambda xy: [i for i, o in enumerate(objs) if np.hypot(o["xyz"][0] - xy[0], o["xyz"][1] - xy[1]) < 0.03]  # noqa: E731
        red, yellow = (60, 60, 235), (40, 210, 250)
        tags = {}
        for xy in [p["xy"] for p in s.get("parts", []) if p.get("heavy")] + s.get("flagged", []):
            tags.update({i: ("TOO HEAVY: STAYS IN THE BIN", red) for i in near(xy)})
        if s["phase"] == "scan":
            counts = ", ".join(f"{n} {c}" for c, n in sorted(s.get("counts", {}).items()))
            title = f"SCAN: {len(objs)} parts detected ({counts})"
        else:
            tags.update({i: ("NEXT PICK", yellow) for i in near(s.get("xy", (9, 9)))})
            title = f"cycle {s.get('cycle')}: next pick {s.get('cls', '')} (~{s.get('est_kg', 0):.2f} kg), " \
                    f"{len(objs)} parts in the bin"
        h = type(header)(frame_id=header.frame_id, stamp=self.get_clock().now().to_msg())    # a new picture, now
        self._image(draw(img, objs, tags, title), h)


    # --- live view ----------------------------------------------------------------------------------------------
    def _task(self, s):
        """What the live view shows about the task, from a /sorter/status message."""
        k, ph = self.task, s.get("phase", "")
        if ph in ("look", "closeup", "pick", "seal", "payload", "carry", "place", "vent", "scan", "done", "end"):
            k["phase"] = ph
        k["cycle"] = s.get("cycle", k["cycle"])
        if "cls" in s and ph not in ("flagged", "result"):
            k["cls"] = s["cls"]
        if ph == "closeup":
            k["target"] = s.get("xy")
        if ph in ("look", "result", "done", "end"):
            k["target"] = None
        for xy in [p["xy"] for p in s.get("parts", []) if p.get("heavy")] + s.get("flagged", []):
            if all(np.hypot(xy[0] - f[0], xy[1] - f[1]) > 0.03 for f in k["flagged"]):
                k["flagged"].append(xy)

    def _live(self):
        with self.lock:
            rgb, depth, q = self.rgb, self.depth, dict(self.q)
        if not (rgb and depth and len(q) >= 7) or not self.det_lock.acquire(blocking=False):
            return                                          # the service is using the network: skip this frame
        try:
            img = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3)
            dep = np.frombuffer(depth.data, np.float32).reshape(depth.height, depth.width)
            qv = np.array([q[j] for j in JOINTS])
            objs, other = self.det.all(img, dep, qv)
        finally:
            self.det_lock.release()
        T = C.cam_pose(qv)
        for o in objs:
            o["uv"] = C.project([o["xyz"]], T)[0][0].tolist()
        k = self.task
        near = lambda xy: [i for i, o in enumerate(objs) if np.hypot(o["xyz"][0] - xy[0], o["xyz"][1] - xy[1]) < 0.03]  # noqa: E731
        tags = {}
        for xy in k["flagged"]:
            tags.update({i: ("TOO HEAVY: STAYS", (60, 60, 235)) for i in near(xy)})
        if k["target"] is not None and k["phase"] in ("closeup", "pick"):
            tags.update({i: ("NEXT PICK", (40, 210, 250)) for i in near(k["target"])})
        cls = k["cls"] or "part"
        doing = {"scan": "scanning the bin", "look": "looking for the next part", "closeup": f"close-up on the {cls}",
                 "pick": f"picking the {cls}", "seal": "vacuum on, sealing", "payload": f"weighing the {cls}",
                 "carry": f"carrying the {cls} to its bin", "place": f"placing the {cls}", "vent": "vent: released",
                 "done": "done", "end": "done"}.get(k["phase"], "")
        snap = "  | SNAPSHOT" if 0 <= self.now() - k["t_detect"] < 0.6 else ""
        title = f"LIVE YOLO: {len(objs)} part{'s' if len(objs) != 1 else ''} in view" + \
                (f"  |  cycle {k['cycle']}: {doing}" if k["cycle"] else f"  |  {doing}" if doing else "") + snap
        self.gz_publish(self.gz_live, np.ascontiguousarray(draw(img, objs, tags, title, other)[:, :, ::-1]),
                        rgb.header.stamp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-hz", type=float, default=0.0, help="live YOLO view on /perception/live_image (0: off)")
    a, _ = ap.parse_known_args()
    cv2.setNumThreads(2)                                    # leave the cores to the simulation
    rclpy.init()
    n = DetectorNode(a.live_hz)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(n)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
