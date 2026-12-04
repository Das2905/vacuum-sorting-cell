"""Self-collision matrix (allowed collision pairs) by sampling, like the MoveIt Setup Assistant.

    ./run.sh python moveit_config/make_acm.py [--n 20000]

Loads the robot (URDF + an SRDF with only the adjacent links disabled) into a MoveIt PlanningScene in-process
(moveit_py, the same FCL checker and meshes move_group uses) and checks random joint states for self-collision.
Writes moveit_config/acm.json: pairs that collide in the zero or HOME pose ("Default"), in >= 95 % of the random
states ("Always") or in none of them ("Never"); all other pairs stay checked.
"""
import argparse, itertools, json, os, sys, tempfile
import numpy as np
from moveit.core.collision_detection import AllowedCollisionMatrix, CollisionRequest, CollisionResult
from moveit.core.planning_scene import PlanningScene
from moveit.core.robot_model import RobotModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from params import ACM_FILE, ARM, CELL, adjacent_pairs, srdf  # noqa: E402
from urdf import HOME, urdf  # noqa: E402

JOINTS = [j["name"] for j in ARM["joints"]]
LO = np.array([max(j["lower"], -np.pi) for j in ARM["joints"]])
HI = np.array([min(j["upper"], np.pi) for j in ARM["joints"]])
LINKS = sorted(ARM["links"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp()
    open(f"{tmp}/r.urdf", "w").write(urdf(mount_xyz=tuple(CELL["mount"])))
    open(f"{tmp}/r.srdf", "w").write(srdf(include_acm=False))
    scene = PlanningScene(RobotModel(f"{tmp}/r.urdf", f"{tmp}/r.srdf"))
    state = scene.current_state

    adj = {tuple(sorted(p)) for p in adjacent_pairs()}
    cand = [p for p in itertools.combinations(LINKS, 2) if p not in adj]
    # one matrix per pair that checks only that pair (the bindings cannot return the contact list)
    names = LINKS
    only = {}
    for p in cand:
        m = AllowedCollisionMatrix(names, True)
        m.set_entry(p[0], p[1], False)
        only[p] = m
    acm_all = AllowedCollisionMatrix(names, False)
    for p in adj:
        acm_all.set_entry(p[0], p[1], True)

    def hit(acm):
        req, res = CollisionRequest(), CollisionResult()
        scene.check_self_collision(req, res, state, acm)
        return res.collision

    def pairs(q):
        state.joint_positions = dict(zip(JOINTS, map(float, q)))
        state.update()
        if not hit(acm_all):
            return set()
        return {p for p in cand if hit(only[p])}

    default = pairs(np.zeros(len(JOINTS))) | pairs([HOME[j] for j in JOINTS])
    rng = np.random.default_rng(0)
    count = dict.fromkeys(cand, 0)
    for k, q in enumerate(rng.uniform(LO, HI, (a.n, len(JOINTS)))):
        for p in pairs(q):
            if p in count:
                count[p] += 1
    disabled, checked = [], []
    for p in cand:
        f = count[p] / a.n
        why = "Default" if p in default else "Always" if f >= 0.95 else "Never" if count[p] == 0 else None
        (disabled if why else checked).append([p[0], p[1], why or round(f, 5)])
        print(f"{p[0]:>15} - {p[1]:<15} {100 * f:7.3f} %  {why or 'checked'}")
    json.dump(dict(samples=a.n, disabled=disabled, checked=checked), open(ACM_FILE, "w"), indent=1)
    print(f"wrote {ACM_FILE}: {len(disabled)} disabled, {len(checked)} checked (+ {len(adj)} adjacent)")


if __name__ == "__main__":
    main()
