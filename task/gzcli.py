"""Small helpers around the `gz` command line (gz-transport requests from Python hold the GIL and can deadlock a
process that also subscribes; the CLI runs in its own process)."""
import math, re, subprocess

WORLD = "sorting_cell"


def gz(*args, timeout=10.0):
    """stdout of a gz command ('' if it times out)."""
    try:
        return subprocess.run(["gz", *args], capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return ""


def service(name, reqtype, req, reptype="gz.msgs.Boolean", timeout_ms=5000):
    return gz("service", "-s", name, "--reqtype", reqtype, "--reptype", reptype, "--timeout", str(timeout_ms),
              "--req", req, timeout=timeout_ms / 1000 + 5)


def publish_empty(topic):
    gz("topic", "-t", topic, "-m", "gz.msgs.Empty", "-p", " ")


def detach_all():
    """Detach every suction joint (topics /suction/<object>/detach): a safety net for resets."""
    for t in gz("topic", "-l").split():
        if t.startswith("/suction/") and t.endswith("/detach"):
            publish_empty(t)


def poses(world=WORLD):
    """{model name: (id, [x, y, z], yaw)} of every model, from one /world/<world>/pose/info message."""
    out = gz("topic", "-e", "-n", "1", "-t", f"/world/{world}/pose/info", timeout=20)
    res = {}
    for blk in out.split("pose {")[1:]:
        m = re.search(r'name: "([^"]+)"\s+id: (\d+)', blk)
        p = re.search(r"position \{([^}]*)\}", blk)
        if not m or not p:
            continue
        xyz = dict(re.findall(r"([xyz]): ([-\d.e+]+)", p.group(1)))
        o = re.search(r"orientation \{([^}]*)\}", blk)
        q = dict(re.findall(r"([xyzw]): ([-\d.e+]+)", o.group(1))) if o else {}
        qx, qy, qz, qw = (float(q.get(k, 1.0 if k == "w" else 0.0)) for k in "xyzw")
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        res.setdefault(m.group(1), (int(m.group(2)), [float(xyz.get(k, 0.0)) for k in "xyz"], yaw))
    return res


def add_system(entity_id, name, filename, innerxml, world=WORLD):
    """Load a system plugin on an entity at run time (/world/<world>/entity/system/add)."""
    inner = innerxml.replace('"', '\\"')
    req = (f'entity: {{id: {int(entity_id)}}} plugins: {{name: "{name}", filename: "{filename}", '
           f'innerxml: "{inner}"}}')
    return "true" in service(f"/world/{world}/entity/system/add", "gz.msgs.EntityPlugin_V", req)


def set_paused(paused, world=WORLD):
    return "true" in service(f"/world/{world}/control", "gz.msgs.WorldControl",
                             f"pause: {'true' if paused else 'false'}")


def set_poses(poses, world=WORLD):
    """Teleport models: poses = {name: (x, y, z, yaw)} in one /world/<world>/set_pose_vector request."""
    parts = []
    for name, (x, y, z, yaw) in poses.items():
        parts.append(f'pose: {{name: "{name}", position: {{x: {x:.5f}, y: {y:.5f}, z: {z:.5f}}}, '
                     f'orientation: {{z: {math.sin(yaw / 2):.6f}, w: {math.cos(yaw / 2):.6f}}}}}')
    return "true" in service(f"/world/{world}/set_pose_vector", "gz.msgs.Pose_V", " ".join(parts))
