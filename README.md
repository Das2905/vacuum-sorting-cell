# UR10 sorting cell · Vision-guided vacuum picking

**Across ten simulated layouts, the UR10 sorted 110 objects and correctly left 10 overweight objects in the bin.** Median pick-and-place time was 16.6 seconds.

I designed a rotary vacuum gripper and quick-change interface in SolidWorks from July to October 2025. The design study rated the cup at 2.73 kg with a safety factor of 2. Changing the locating fit to Ø12 H7/g6 reduced the calculated worst-case tool-centre error from 776 to 311 µm. The gripper remains unbuilt.

The sorting project continued through December 2026. In Gazebo, a wrist RGB-D camera and YOLO11n identify the part and estimate its size. The controller checks the estimated mass against the cell’s 0.89 kg operating limit (safety factor 2.5) before picking. MoveIt 2 plans the motion and the controller limits acceleration while the cup carries a load.

[Results](#results) · [How it works](#how-it-works) · [Run it](#run-it) · [Mechanical design](https://das2905.github.io/projects/ur10-suction-gripper.html) · [Robotics](https://das2905.github.io/projects/ur10-sorting-cell.html) · [All projects](https://github.com/Das2905)

![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros)
![MoveIt 2](https://img.shields.io/badge/MoveIt-2-1A73E8)
![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-F58113)
![YOLO11n](https://img.shields.io/badge/YOLO11n-ONNX-00A67E)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

<p align="center">
  <img src="docs/media/demo.gif" width="100%" alt="One pick-and-place cycle: the arm looks into the bin, takes a close-up, picks an apple with the suction cup and places it in the green fruit bin; the wrist camera, task phase, cup acceleration and vacuum are shown beside it">
</p>

<p align="center">
  <b><a href="https://github.com/Das2905/vacuum-sorting-cell/releases/tag/v1.0">▶ Watch the full sorting run (1:44, 1080p)</a></b>
</p>

---

## Results

Evaluated on the cell's own layout and 9 random ones (12 objects each), scored against Gazebo's ground truth,
with camera-based grasp detection. The simulated payload sensor separately uses object masses from `worlds/cell.json` with 2% Gaussian noise.

| | |
|---|---|
| **Sorting** | **110 objects sorted successfully and 10 overweight objects correctly rejected**; 10 of 10 layouts fully correct |
| **Too heavy** | the 2.4 kg steel block was recognised from the camera alone and left in the bin in 10/10 layouts |
| **Classification** | Correct class for all 110 picked objects |
| **Grasp point** | **0.8 mm** median error (p95 1.8 mm) from the close-up view |
| **Placement** | 2.2 mm median from the chosen slot; long side within 0.8° of the bin's axis |
| **Holding limit** | with a part on the cup the controller commanded **≤ 0.98 m/s² sideways** (limit 1.0) and **≤ 0.76 m/s² vertical** (limit 2.0) |
| **Cycle time** | **16.6 s** per pick-and-place (median), a full bin in 197 s |
| **YOLO** | mAP50 0.986 on validation images (box 1.00, can 0.98, bottle 1.00, fruit 1.00, steel 0.95) |

<table>
  <tr>
    <td width="50%"><img src="docs/media/detection.jpg" alt="Wrist camera view with YOLO boxes and grasp points over the bin"><br><sub><b>Detection.</b> The wrist camera (top right) runs YOLO live: classes, the grasp point found in the depth image for every part, the next pick and the part too heavy to touch.</sub></td>
    <td width="50%"><img src="docs/media/steel_flagged.jpg" alt="The steel block flagged as too heavy before the first pick"><br><sub><b>Weight check.</b> Before anything is touched, mass is estimated from class and size: the steel block (camera estimate ≈ 3 kg; configured mass 2.4 kg) is over the 0.89 kg limit and stays in the bin.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/media/carry.jpg" alt="Carrying an apple to the fruit bin with the vacuum sealed"><br><sub><b>Carry.</b> The vacuum is confirmed (56.3 kPa abs) and the simulated payload reading checked during the test lift; the cup acceleration stays under both limits (bottom).</sub></td>
    <td width="50%"><img src="docs/media/sorted.jpg" alt="All parts sorted into their bins, the steel block left in the source bin"><br><sub><b>Done.</b> 11 parts sorted, long sides along the bins; the steel block is left in the source bin.</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/media/dashboard.png" width="100%" alt="Evaluation dashboard: accuracy, cycle time, phase times, grasp and placement error histograms, cup acceleration per pick against the holding limit, per-class results">
</p>

---

## How it works

```
 CAD (STEP) ──► robot model (URDF) ──┐
 world builder ──► cell + objects ───┴─► Gazebo ──► wrist RGB-D camera, cup contact sensor, joint states
                                           ▲                 │
                         joint commands    │                 ▼
                         (ros2_control) ◄──┴── MoveIt 2 ◄── sorting task ◄── YOLO + depth (grasp points)
                                                                 │
                                                                 └──► suction gripper (pump, seal, vent)
```

1. **Robot from CAD.** `cad/export_arm.py` splits the STEP assembly (118 solids) into the UR10's links and the tooling
   (the joint positions match the official UR10 kinematics to < 1 mm) and computes masses, inertias and the frames:
   the cup's contact face **289.11 mm** below the flange and the camera **67.5 mm** beside the tool axis.
   `description/urdf.py` builds the URDF with ros2_control, the camera and a contact sensor on the cup.
2. **Suction gripper.** `task/suction_node.py` models the design study's single Ø40 bellows cup: pump-down to 56.3 kPa
   abs in 0.4 s, a seal only if the contact sensor reports a part and its weight is under the **31.8 N** holding force,
   a simulated payload reading, and venting. The payload reading uses the configured object mass with 2% Gaussian noise. In Gazebo the grip is a joint added at run time.
3. **Perception.** From a look pose that keeps the gripper out of the picture, **YOLO11n** (trained on 205 Gazebo
   images, **auto-labelled** from the simulator with a depth visibility test) finds every part. The depth image turns
   each box into a grasp point, surface normal and yaw (`perception/detector.py`). The run starts with a **scan** of
   the whole bin (every part listed with its class and estimated mass) before anything is touched; a close-up over the
   chosen part refines the grasp point to under a millimetre. The wrist camera view in the Gazebo window shows YOLO
   live, with the next pick and the parts too heavy marked.
4. **Weight checks.** Mass ≈ class density × measured volume: anything over **0.89 kg** (the design limit with safety
   factor 2.5) is never touched. After the seal, a 5 mm test lift checks the simulated payload sensor reading against the limit.
5. **Motion.** MoveIt 2 plans with OMPL between bins and with Pilz straight lines onto and off the part, with the
   detected parts and the held part in the planning scene. The tool points straight down; the rotary stage lines the
   part's long side up with the bin. Each sequence (approach, carry, return) is planned first and runs as **one
   blended motion**, the corners rounded the way an industrial controller does it and collision-checked, so the arm
   stops only to take a picture, seal, weigh and vent.
6. **Holding limit.** The design study allows 1 m/s² sideways and 2 m/s² vertical with a part on the cup. Each
   trajectory is turned into one C2 spline that the controller reproduces exactly. Its cup acceleration is checked
   every 10 ms from the forward kinematics, and the trajectory is stretched in time until it is within the limits. The
   controller's own state is recorded as a cross-check.
7. **Place.** The part is lowered until it is 8 mm above the bin floor and vented only once it is supported.

The full step-by-step explanation is in **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**.

### ROS 2 graph

```
 Gazebo ── ros_gz_bridge ──► /clock, /camera/image, /camera/depth_image, /camera/camera_info, /suction/contact
   ▲                                │                                                    │
   │                                ▼                                                    ▼
 gz_ros2_control          perception (detector_node.py)                        suction (suction_node.py)
   ▲   │                    srv /perception/detect                               srv /suction/set
   │   └► /joint_states     /perception/detections, /perception/debug_image     /suction/state, vacuum, payload, object
   │
 arm_controller, gripper_controller ◄── move_group (MoveIt 2) ◄── /move_action, /execute_trajectory,
                                                                  /check_state_validity, /apply_planning_scene
                                                                          ▲
                                                           sorter (task/sorter.py) ──► /sorter/status
```

---

## Run it

**Supported environment — macOS on Apple Silicon (`osx-arm64`).** The supplied `pixi.toml` and lockfile target this platform. Linux and Windows setup would require adapting the environment and validating the simulation. Everything (ROS 2 Jazzy, MoveIt 2, ros2_control, Gazebo Harmonic) comes from one
project-local [pixi](https://pixi.sh) environment built from [RoboStack](https://robostack.github.io). The first
start downloads the people models from [Gazebo Fuel](https://app.gazebosim.org) (cached afterwards):

```bash
pixi install                                           # once: creates .pixi/ in the project folder
./run.sh ros2 launch launch/sim.launch.py              # the cell: Gazebo (with GUI), controllers, MoveIt 2, perception
./run.sh ros2 launch launch/sim.launch.py gui:=false   # headless (faster)
./run.sh python task/sorter.py                         # in a second terminal: sort the bin
```

The sorter prints every cycle and writes `out/sort_run.json` (final check against Gazebo, per-cycle log, times).
`./run.sh python task/sorter.py --no-precheck` turns off the vision weight check to show the second one (the test
lift checks the simulated payload reading for the steel block and puts it back down).

| Command (with the cell running) | What it does |
|---|---|
| `./run.sh python task/smoke_test.py` | Objects at rest, a pick + lift + put back, payload reading, controllers, cameras |
| `./run.sh python task/motion_test.py` | MoveIt: bin-to-bin moves, straight lines, blocked goals refused |
| `./run.sh python perception/live_test.py` | Detection in the cell against Gazebo's ground truth |
| `./run.sh python task/evaluate.py --layouts 10` | The evaluation above → `out/eval/`; then `task/eval_report.py` for the dashboard |

`run.sh` runs a command in the pixi environment. Before a launch it also clears the shared-memory files left behind
by stopped ROS 2 processes.

### Record the video

```bash
./run.sh ros2 launch launch/sim.launch.py gui:=false record:=true   # adds a scene camera and the recorder
./run.sh python task/sorter.py                                     # stop the launch with Ctrl-C when it is done
./run.sh python task/render_video.py                               # → out/sorting_cell.mp4
```

### Retrain the detector (optional)

```bash
./run.sh python perception/capture_dataset.py --layouts 50 --out out/dataset_v2   # cell running: auto-labelled images
python perception/train.py --data out/dataset_v2/data.yaml --model yolo11n.pt     # any Python with ultralytics
```

`train.py` fine-tunes YOLO11n and exports `perception/bin_yolo.onnx` (run in the cell with OpenCV, no PyTorch needed)
and its validation metrics. The robot model and the cell are generated and committed. `worlds/build_world.py`
regenerates the cell; `cad/export_arm.py` needs the source STEP file, which is not in the repository.

---

## Repository layout

```
cad/            CAD export: arm.json (joints, masses, inertias, frames) and the exporter
description/    URDF builder and the link meshes
worlds/         world builder, the factory hall (meshes and textures in worlds/hall/), the Gazebo world, cell.json
launch/         one launch file for the whole cell
config/         ros2_control controllers, RViz
moveit_config/  MoveIt 2 parameters and the self-collision matrix
perception/     camera model, look pose, dataset capture, training, detector + ROS 2 node, trained ONNX model
task/           suction model, kinematics, motion client, sorting task, tests, evaluation, recorder, video
docs/           HOW_IT_WORKS.md (full explanation) and the images used here
```

| Key file | Role |
|---|---|
| `task/sorter.py` | The sorting task: look, choose, weight check, close-up, pick, carry, place, recovery, final check |
| `task/motion.py` | MoveIt 2 client: plan, blend sequences into one motion, smooth, check the cup acceleration and slow down, execute, settle |
| `task/suction_node.py` | Vacuum gripper: pump-down, seal check, holding force, payload, vent |
| `perception/detector.py` | YOLO + depth → grasp point, normal, yaw, seal check |
| `task/kinematics.py` | Forward kinematics and the tool-down IK used for every grasp |
| `launch/sim.launch.py` | Starts Gazebo, controllers, suction, bridges, MoveIt 2 and perception |

---

## Limitations and next steps

- The hall's guarding (hazard border, rails, laser scanner) and the walking workers are scenery: the simulation does
  not slow or stop the robot when a person comes close. A real cobot cell would use the scanner's zones for that.
- The suction model checks static weight against 31.8 N when attaching and then holds the part with a rigid joint.
  Slip, swing and continuous dynamic grip loss are outside this model. Trajectories are limited to the configured
  acceleration bounds. Real hardware holding performance requires physical validation.
- Objects lie separately in one layer; overlapping piles (where one part has to be moved to reach another) are not
  handled.
- A heavy part is left in the bin. A real cell would need a reject station or a second gripper for it.
- Cycle time (about 17 s) is set by the holding limit and the two-view detection. The moves are blended,
  but the arm still stops for each picture and to plan the approach; taking the next overview picture during the carry
  would shorten it.

## License

[MIT](LICENSE). UR10 is a robot by Universal Robots; its geometry and link masses here follow their published data.
