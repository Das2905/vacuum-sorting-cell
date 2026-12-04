"""Start-up of the sorting cell: wait until the (paused) world and the robot are loaded, then run the simulation.

The server is started paused so that physics only begins once everything (meshes, ros2_control) is in place.

    python task/cell_start.py [--wait 600]
"""
import argparse, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gzcli  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", type=float, default=600.0)
    a = ap.parse_args()
    t0 = time.time()
    while True:
        if f"/world/{gzcli.WORLD}/control" in gzcli.gz("service", "-l") and \
                "ur10_vacuum" in gzcli.gz("model", "--list", timeout=20):
            break
        if time.time() - t0 > a.wait:
            sys.exit(f"cell_start: world not ready after {a.wait:.0f} s")
        time.sleep(1.0)
    if not gzcli.set_paused(False):
        sys.exit("cell_start: unpause failed")
    print(f"cell_start: world loaded, simulation running ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
