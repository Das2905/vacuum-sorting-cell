# How the sorting cell works, from start to end

This document explains the whole project in plain words: where the robot model comes from, how the cell is built, how
the suction gripper is simulated, how the arm plans and moves without shaking a part off the cup, how the camera and the
AI model find the objects, how a pick-and-place cycle runs, and how the result was measured. Numbers come from the
evaluation over 10 bin layouts (`out/eval/summary.json`).

---

## 0. The idea in one paragraph

A UR10 robot arm stands on a pedestal. In front of it is a bin with 12 mixed objects: cardboard boxes, drinks cans,
plastic bottles, apples and one steel block. Around it are four sorting bins, one per class. The arm carries a single
Ø40 mm bellows suction cup on a rotary stage (it can turn the cup on its own) and an RGB-D camera beside the tool. The
camera looks into the bin, an AI model (YOLO) says what each object is, and the depth image gives the exact point to put
the cup on. MoveIt 2 plans a collision-free path, the cup seals on the part, and the arm carries it to the bin of its
class, with the long side lined up with the bin. Before anything is lifted, the cell checks the weight: the steel block
is far heavier than one cup can hold, so it is left where it is. While a part is on the cup, every motion is limited to
the accelerations the cup can take without losing the part.

Everything runs in the **Gazebo** simulator; the arm is driven by **ros2_control** and planned by **MoveIt 2** over
**ROS 2**, the same software stack a real UR10 cell uses.

```
 CAD (STEP) ──► robot model (URDF) ──┐
 world builder ──► cell + objects ───┴─► Gazebo ──► wrist RGB-D camera, cup contact sensor, joint states
                                           ▲                 │
                         joint commands    │                 ▼
                         (ros2_control) ◄──┴── MoveIt 2 ◄── sorting task ◄── YOLO + depth (grasp points)
                                                                 │
                                                                 └──► suction gripper (pump, seal, vent)
```

---

## 1. The tools used

| Part | Tool | What it does here |
|---|---|---|
| Simulator | **Gazebo Harmonic** (gz-sim 8) | Physics, the cell, the objects, the RGB-D camera and the cup's contact sensor |
| Robot middleware | **ROS 2 Jazzy** | Carries messages between the programs (images, joint states, services) |
| Arm control | **ros2_control** + **gz_ros2_control** | Joint trajectory controllers for the 6 arm joints and the rotary stage |
| Motion planning | **MoveIt 2** (OMPL, Pilz industrial motion planner) | Collision-free paths and straight-line tool moves |
| AI model | **YOLO11n** (Ultralytics), run with **OpenCV DNN** | Finds box, can, bottle, fruit and steel in the wrist image |
| Environment | **pixi** + **RoboStack** | One project-local environment with ROS 2, MoveIt 2 and Gazebo, on macOS (Apple Silicon) |
| CAD | **CadQuery / OpenCascade** | Reads the STEP file of the arm and its tooling |

---

## 2. Step 1: the robot from CAD

**Files:** `cad/export_arm.py`, `cad/arm.json`, `description/urdf.py`

1. The arm and its tooling were designed in CAD: a UR10, a rotary vacuum union with its motor, a tool changer, a
   spring-loaded suction gripper with a Ø40 mm bellows cup, an electric vacuum pump and an RGB-D camera on a clamp
   (118 solid parts, robot standing straight up).
2. The script splits the parts into the robot's links by cutting at the joint planes: base, shoulder, upper arm,
   forearm, wrist 1, wrist 2, wrist 3, and the gripper (everything below the rotary stage's output face). The joint
   positions found in the CAD match the official UR10 kinematics to under 1 mm.
3. For every link it writes visual meshes (one STL per colour) and a convex hull for collision checks. The UR10 links
   get Universal Robots' published masses; the tooling gets masses from its volumes and materials (1.31 kg in total,
   0.90 kg of it turning with the gripper).
4. `description/urdf.py` turns `cad/arm.json` into the URDF: 7 revolute joints (the 6 UR joints and the rotary stage),
   the frames `tool0` (UR flange), `tcp` (the cup's contact face, **289.11 mm** below the flange) and the camera's
   optical frame (**67.5 mm** beside the tool axis, looking along it), ros2_control interfaces, the camera sensors and a
   contact sensor on the cup face.

### Numbers from the gripper design study

The gripper was designed beforehand in a separate design study. The simulation uses its numbers, not invented ones:

| Item | Value | Used for |
|---|---|---|
| TCP | 289.11 mm below the UR flange | `tcp` frame, every grasp pose |
| Rotary stage | independent motor, 90° in 1.0 s, 30 rpm peak, 6.283 rad/s² | 7th joint and its limits |
| Cup | Ø40 lip, Ø30 effective, 45 kPa → **31.8 N** ideal holding force | Suction model: heavier parts do not hold |
| Payload with safety factor 2.5 | **0.89 kg** while lifting at 2 m/s² and moving 1 m/s² sideways | Largest part the task may lift; acceleration limits while holding |
| Vacuum cycle | pump-down to 56.3 kPa abs in about **0.4 s**; confirm vacuum before lifting; vent only once the part is supported | Grip sequence |
| Camera | 67.5 mm off the tool axis, 325 mm working distance at contact | Camera pose, close-up height |

---

## 3. Step 2: the cell

**Files:** `worlds/build_world.py`, `worlds/sorting_cell.sdf`, `worlds/cell.json`

The arm stands on a 0.75 m pedestal. In front of it, a table holds the source bin (inside 0.60 × 0.46 m). Four sorting
bins (inside 0.34 × 0.30 m) stand on tables to the left and right, one per class: box (yellow), can (red), bottle
(blue), fruit (green). There is no bin for steel: a part that is too heavy stays in the source bin.

The 12 objects are placed at random, non-overlapping poses in the source bin (seed 7):

| Class | Count | Size | Mass |
|---|---|---|---|
| box (cardboard) | 4 | 100 × 80 × 50 mm up to 150 × 100 × 60 mm, and the design study's 120 × 120 × 80 mm | 0.18 – 0.50 kg |
| can (drinks) | 3 | Ø66 × 122 mm, standing | 0.35 kg |
| bottle (plastic) | 2 | Ø70 × 210 mm, lying | 0.30 kg |
| fruit (apple) | 2 | Ø80 mm | 0.20 kg |
| steel block | 1 | 120 × 80 × 40 mm | **2.4 kg**: more than one cup can hold |

`cell.json` lists the same layout for the other programs: the static obstacles for MoveIt's planning scene, the bins,
and every object (class, mass, size, start pose).

### The factory hall around it

**File:** `worlds/hall.py` (called by the world builder; visual only, nothing in it collides)

The cell stands in an 18 × 18 m hall: polished concrete floor with saw-cut joints, walls with a window band, high-bay
lights. Around the cell is a typical guarding layout for a collaborative robot: a yellow and black hazard border on the
floor, yellow guard rails on three sides, a safety laser scanner on the pedestal, and a control cabinet with an HMI and
a stack light. Behind it there is pallet racking with loaded pallets, a roller conveyor with cartons, a forklift with
its forks in a pallet, and green painted walkways. Three workers walk along the walkways (Gazebo actors with a walking
animation, outside the hazard zone) and two stand at the conveyor and the racking.

All static parts are merged into one mesh per material, so the whole hall costs about 30 draw calls. Nothing in the
hall is inside the wrist camera's view of the source bin, and the worktops keep their colour, so the detector sees the
scene it was trained on. Tested in the hall: 12/12 objects found with the right class, no false detections.
The guarding is scenery: the simulation does not stop the robot when a person comes close (see the limitations in the
README).

---

## 4. Step 3: starting the simulation

**Files:** `launch/sim.launch.py`, `task/cell_start.py`, `config/ros2_controllers.yaml`, `run.sh`

`./run.sh ros2 launch launch/sim.launch.py gui:=false` starts everything:

1. The URDF is converted to SDF and written **into a copy of the world file**. (Spawning the robot afterwards with
   `ros_gz_sim create` timed out while Gazebo loaded the meshes, and then created the robot twice.)
2. The Gazebo server starts **paused**; `cell_start.py` waits until the world and the robot are loaded and then runs it,
   so physics does not begin with half a robot.
3. The controllers come up one at a time: joint state broadcaster, arm controller (6 joints), gripper controller
   (rotary stage).
4. The suction node, the camera bridge, MoveIt 2's `move_group` with the static planning scene, and the perception node
   start alongside.

`gz_ros2_control` turns a position command into a joint velocity, velocity = gain × rate × error. With the default
gain 0.1 the cup trailed its planned path by up to 35 mm; the cell uses **0.8**, which brings it to a few millimetres.

---

## 5. Step 4: the suction gripper

**File:** `task/suction_node.py`

Gazebo has no vacuum physics, so the gripper is a small model with the design study's numbers:

1. `/suction/set true` switches the pump on. The vacuum at the cup drops to **56.3 kPa abs** over **0.4 s** of sim time.
2. The **contact sensor on the cup face** says which object (if any) the cup is touching; nothing else in the model knows
   where the objects are.
3. If an object is touching and its weight is under **31.8 N**, the cup seals: a `DetachableJoint` fixes the object to
   the gripper. Otherwise the state is `no_seal`.
4. `/suction/payload` reports the held mass, like a wrist payload estimate (with 2 % noise). The task uses it as the
   second weight check.
5. `/suction/set false` vents: the joint is detached and the part is released.

The joint is added **at run time** (Gazebo's `entity/system/add` service), one per object on its first grip and
re-attached through its topic on later grips. Loaded at start-up, Gazebo attached every object at once, and the arm's
first move threw them all out of the cell.

---

## 6. Step 5: moving the arm

**Files:** `moveit_config/params.py`, `moveit_config/make_acm.py`, `task/kinematics.py`, `task/motion.py`,
`task/scene.py`

- **MoveIt configuration** is generated from the same CAD data as the URDF: the groups `arm` (6 UR joints) and
  `arm_gripper` (7 joints, ending at the cup), UR10 joint speed limits, the rotary stage's limits, and the self-collision
  matrix found by checking 20,000 random poses (`make_acm.py`, like the MoveIt Setup Assistant).
- **Tool pointing down.** For every pick and place the cup must point straight down. `kinematics.ik_top_down()` solves
  this numerically (least squares on the cup position and tool axis) with wrist 3 held at 0 (the fixed vacuum hose
  allows only ±10°). The cup's turn on the part comes
  from the rotary stage instead. Several IK seeds are tried, and the first solution MoveIt's `/check_state_validity`
  accepts is used (near the base, one seed gave a folded arm with the forearm in the wrist).
- **Two planners.** OMPL (RRTConnect) finds collision-free paths between the bins; the Pilz planner makes straight
  vertical lines for going down onto a part and lifting it.
- **The planning scene** holds the pedestal, tables, bin walls, the detected objects (as boxes and cylinders), and the
  held part attached to the cup, so every plan is checked with the part included.

### Moving like an industrial robot: no stop between moves

A first version ran every move on its own: plan, run, wait, plan the next one. The arm stood still for **40 %** of a
run: at every corner while the next move was planned, for ~3 s after pressing on a part (the joints never reached the
exact target with the cup on the part, and the "wait until arrived" check ran into its timeout), and for ~2 s at every
vent (the gripper sent its release through the `gz` command line, which needs ~1 s per message). Now:

- **Plan the whole sequence first.** `Motion.chain()` plans each move of a sequence from the end of the one before
  (approach: OMPL to above the part, then the straight line down; carry: lift, over to the bin, down to the release
  height; return: up, then to the look pose).
- **Blend the corners.** The sequence runs as **one** motion: the next move starts while the one before it slows down,
  and the two joint motions add up (`motion.blend()`, the "approximate positioning" of industrial robot controllers).
  An overlap never reaches past 40 % of a move, so the end of a straight approach stays straight. The rounded corner
  was not planned, so its states are checked with MoveIt and the overlap is halved until they are collision-free.
  The blended carry is then checked and slowed down for the holding limit like any other trajectory (below).
- **Plan while moving.** The way back after the vent is planned while the part is being carried.
- **Arrived = stopped.** The "wait until arrived" check also ends once the joints have stopped near the target.
- **No slow calls while standing.** The gripper releases through a kept gz-transport publisher (instant); the
  bookkeeping of the commanded accelerations is done at the end of the run.

The arm now stops only to take a picture, to seal and weigh a part, and to vent: still for about **20 %** of a run, and
a cycle went from 23 s to about 16 s.

### Keeping the part on the cup (the holding limit)

The design study allows **1 m/s² sideways** and **2 m/s² vertical** with a part on the cup. This is checked exactly:

1. **One smooth spline.** Before a trajectory runs, `motion.smooth()` puts a single C2 cubic spline through its
   waypoints. The arm controller interpolates waypoints that carry position, velocity and acceleration with quintic
   polynomials, and a quintic through the values of a cubic is that same cubic: **the motion that runs is exactly the
   spline that was checked.** (The planners' own waypoint velocities and accelerations do not fit together: Pilz samples
   its lines every 0.1 s, and the controller's curves through those samples rippled by ±2 m/s².)
2. **Exact check.** `motion.cup_peaks()` follows the cup position (forward kinematics) along the spline every 10 ms and
   takes its second difference: the full cup acceleration, including the part from speeding up and slowing down and the
   part from the arm's rotation.
3. **Slow down in time, not plan again.** If the peak is over 97 % of a limit, the trajectory's time is stretched by a
   factor s. Every acceleration then shrinks by exactly s², so one stretch is enough.
4. **Cross-check.** While the part is on the cup, the arm controller's own state is recorded, and the cup acceleration
   it commanded is computed from it. In the evaluation it never exceeded 0.98 m/s² sideways or 0.76 m/s²
   vertical. The plans as they came from the planners went up to 1.78 m/s² sideways; 88 moves were
   slowed down.

The cup's tracking error (measured joints vs the commanded path) was 4.2 mm per pick at the median
(p95 13 mm).

---

## 7. Step 6: the camera and the look pose

**Files:** `perception/camera.py`, `perception/look_pose.py`

The camera (640 × 480, 69° horizontal field of view) sits beside the tool, so the gripper always hides part of the
image, and which part depends only on the rotary stage's angle. `look_pose.py` records the gripper's mask at 8 stage
angles, then searches over arm poses above the bin for the one where the whole bin rim is in the image, clear of the
gripper, and as large as possible. The result: camera about 1.85 m above the floor, the bin filling 24 % of the image,
about 0.5 pixel per millimetre. The same camera model (intrinsics from `camera_info`, pose from the joint angles)
projects the bin rim onto the image where the camera sees it and gives depth within 4 mm.

---

## 8. Step 7: training the AI model

**Files:** `perception/capture_dataset.py`, `perception/train.py`

### 8.1 Pictures with automatic labels

No image was labelled by hand. `capture_dataset.py` runs the cell and, for each layout:

1. puts a random 3 to 12 of the objects into a new random layout in the bin (all are parked first, then placed, else
   they tip over);
2. takes pictures from the look pose, a jittered look pose and two close-ups at random stage angles (some with the
   gripper over the bin);
3. labels each image from Gazebo's ground truth: points on every object's surface are projected into the image and kept
   only where the **depth image agrees**, so parts hidden by other objects, the gripper or the bin wall do not count.
   The box is the extent of the visible points; objects with less than 35 % visible are left out.

51 layouts gave 205 images with about 1,360 boxes (every 5th layout for validation), each with its 16-bit depth image.

### 8.2 Training and export

YOLO11n, starting from COCO weights, trained for 40 epochs on the Apple GPU (MPS) with flips, small rotations, scale,
mosaic and colour augmentation. Validation: **mAP50 0.986**, mAP50-95 0.89 (box 1.00, can 0.98, bottle 1.00, fruit 1.00,
steel 0.95). It is exported to ONNX (`perception/bin_yolo.onnx`, 480 × 640 input) and run with OpenCV's DNN module
inside the ROS 2 environment, so the cell does not need PyTorch.

---

## 9. Step 8: from a box in the picture to a grasp point

**Files:** `perception/detector.py`, `perception/detector_node.py`

For each YOLO box, `detector.py` uses the depth image:

1. the depth pixels in the box become 3D points; the bin floor is dropped, and gripper pixels count as hidden, not as
   object;
2. the object's top surface is the connected region at the object's height that touches the box centre (so a taller
   neighbour inside the same box is not taken);
3. **grasp point** = centre of the top surface; **normal and flatness** from a plane fit under the cup (20 mm radius);
   **yaw and size** from the smallest rectangle around the top surface;
4. `seal_ok` says whether the bellows can seal there, and `complete` is false when the object is cut by the image edge
   or partly hidden (those are not picked from that view).

The node answers `/perception/detect` with a JSON list of objects and publishes `vision_msgs/Detection3DArray` and a
debug image. Tested offline on the 40 validation images: precision 0.88–0.98, recall 0.94–1.0, grasp point median
2.3 mm. In the cell, the close-up view brings the grasp point to **0.8 mm** median error.

---

## 10. Step 9: one pick-and-place cycle

**File:** `task/sorter.py` (`./run.sh python task/sorter.py`)

0. **Scan first.** Before anything is touched, one detection over the whole source bin: every part with its class and
   estimated mass is listed, and the parts that are too heavy are marked (`SCAN: 12 parts detected (2 bottle, 4 box,
   ...)` in the detection panel and the video).
1. **Look.** The arm is at the look pose (the last cycle's way back ends there); `/perception/detect` returns all
   objects. They become collision objects in MoveIt. The part chosen next is marked **NEXT PICK** in the camera view.
2. **Choose.** The highest object first (tall cans before the camera passes over them), skipping parts that were flagged
   or failed twice.
3. **Weight check by vision.** Before touching anything: mass ≈ class density × measured volume. Over **0.89 kg** the
   part is flagged and left in the bin. The steel block is estimated at about 3 kg (true 2.4 kg) and never touched.
4. **Close-up.** The camera moves over the part (its working distance from the design study) and detects again: a
   refined grasp point, yaw and height.
5. **Pick.** OMPL to 10 cm above the grasp point with the cup turned to the part's long side, blended into a Pilz
   straight line down until the cup presses on the top (one motion); pump on; **vacuum confirmed before lifting**; a 5 mm test lift, and the payload
   reading as the **second weight check** (over the limit: set down, vent, flag).
6. **Carry.** The part is attached to the cup in MoveIt; lift clear of the bin walls, OMPL to a free slot of its bin
   (the cup turned so the long side lies along the bin) and a straight line down to 8 mm above the bin floor, all one
   blended motion, held to the holding limit (Step 5).
7. **Place.** Vent (**only once the part is supported**); the way back (up, then to the look pose) was planned during
   the carry and starts right away.

If anything fails with a part on the cup, the part is put back where it was and vented. Repeated until nothing is left
to pick. At the end every object's final pose in Gazebo is checked against its true class.

`task/sorter.py --no-precheck` switches off the vision weight check to test the second one: the cup grips the steel
block, the test lift reads 2.37 kg, and it is set down, vented and left.

---

## 11. Step 10: measuring it

**Files:** `task/evaluate.py`, `task/eval_report.py`

`evaluate.py` runs the task on the cell's own layout and 9 random ones (all 12 objects at new poses; the
objects are teleported, then checked to have settled). Everything is scored against Gazebo's ground truth, which the
task itself never reads:

| Measure | Result |
|---|---|
| Objects in the right place | **120/120**; 10/10 layouts fully correct |
| Steel block left in the source bin | 10/10 (flagged by the vision estimate every time) |
| Picks placed at the first attempt | 110 of 110 pick attempts |
| Class correct at the pick | 100 % |
| Grasp point error (close-up vs true top centre) | median 0.8 mm, p95 1.8 mm; height p95 0.7 mm |
| Placement error (part vs chosen slot) | median 2.2 mm, p95 4.4 mm |
| Long side vs the bin | ≤ 0.8° |
| Payload reading vs true mass | ≤ 0.01 kg |
| Pick-and-place cycle | median 16.6 s, p95 22.0 s (sim time); whole bin median 197 s |
| Cup acceleration with a part on the cup (commanded) | ≤ 0.98 m/s² sideways (limit 1.0), ≤ 0.76 m/s² vertical (limit 2.0) |

No cycle failed.

`eval_report.py` draws the dashboard (`out/eval/dashboard.png`, also in `docs/media/`).

---

## 12. Step 11: the video

**Files:** `launch/sim.launch.py record:=true`, `task/recorder.py`, `task/render_video.py`

With `record:=true` the launch adds a fixed scene camera to the world and starts the recorder: scene and wrist frames at
15 Hz straight from Gazebo, the detection images, joint states, the arm controller's state, the suction signals and the
task's phases. `render_video.py` builds a 1920 × 1080 video at 2× speed: the scene, the wrist camera with the live YOLO
view, the task panel, the bin tallies, the cup acceleration against both limits (shaded while a part is on
the cup) and the vacuum at the cup.

---

## 13. All the ROS 2 interfaces in one picture

```
 Gazebo ── ros_gz_bridge ──► /clock, /camera/image, /camera/depth_image, /camera/camera_info, /suction/contact
   ▲                                │                                                    │
   │ joint commands                 ▼                                                    ▼
 gz_ros2_control          perception (detector_node.py)                        suction (suction_node.py)
   ▲   │                    srv /perception/detect                               srv /suction/set
   │   └► /joint_states     /perception/detections, /perception/debug_image     /suction/state, vacuum, payload, object
   │      /arm_controller/controller_state                                       gz: entity/system/add, /suction/<obj>/attach|detach
 arm_controller, gripper_controller ◄── move_group (MoveIt 2) ◄── /move_action, /execute_trajectory,
                                                                  /check_state_validity, /apply_planning_scene
                                                                          ▲
                                                           sorter (task/sorter.py) ──► /sorter/status
```

The Gazebo window shows two images that the perception node publishes on gz-transport directly (not through the
bridge): `/perception/live_image`, YOLO + depth on the wrist camera four times a second with the sorter's decisions on
it (the next pick, the parts too heavy, what the task is doing), and `/perception/debug_image`, the snapshot each grasp
is computed from (taken with the arm at rest).

---

## 14. Problems met on the way

| Problem | Fix |
|---|---|
| The arm looked hollow and see-through: the CAD export wound every triangle inside-out (it treated the CAD → ROS axis change as a mirror; it is a rotation), and the renderer draws front faces only | Each solid oriented by its signed volume (`cad/orient_meshes.py`, and in the exporter) |
| `ros_gz_sim create` timed out on the big meshes and spawned the robot twice | Robot written into a copy of the world file |
| `rgbd_camera` crashed the renderer on Apple Metal | Separate colour and depth cameras on the same frame |
| Suction joints loaded at start attached every object at once | Joint added at run time, one per object, re-attached by topic |
| URDF → SDF renames the cup collision; contact sensor ignored its topic | Launch patches the name; topic set inside `<contact>` |
| A collision face flush with the gripper's hull got no contacts | Cup face stands 1.5 mm proud |
| Pilz needs an IK solver for the group even for point-to-point moves | `arm_gripper` chain ends at the cup, with KDL |
| IK seeded near the base gave a folded arm | Several seeds, first one MoveIt accepts |
| Cup trailed its path by 35 mm | Position gain 0.8 instead of 0.1 |
| Planner waypoints and the controller's interpolation gave hidden acceleration ripples | One C2 spline per trajectory, checked exactly, slowed in time |
| The controller reports success before the arm has arrived | Wait until the joints settle on the last point (or have stopped near it) |
| The arm stood still 40 % of the time: a stop at every corner, waits after pressing and venting | Moves planned as a sequence and blended into one motion; release through gz-transport (Step 5) |
| The live camera images went through the same ROS bridge as `/clock`: the clock arrived late, the task waited | `/clock` on a bridge of its own; the images go to Gazebo on gz-transport |
| Processes killed mid-run left shared-memory ports locked (a node stopped receiving `/clock`) | `run.sh` cleans them before a launch; every wait has a timeout |
| Per-epoch validation on MPS took 8 min (training: 12 s) | Validate once at the end |

---

## 15. File map

| File | What it is |
|---|---|
| `cad/export_arm.py` | STEP CAD → `cad/arm.json` (joints, masses, inertias, frames) + meshes in `description/meshes/` |
| `description/urdf.py` | URDF with ros2_control, camera and contact sensor |
| `worlds/build_world.py` | The cell: tables, bins, objects → `worlds/sorting_cell.sdf`, `worlds/cell.json` |
| `worlds/hall.py` | The factory hall, guarding, racking, conveyor and workers around the cell → `worlds/hall/` |
| `cad/orient_meshes.py` | Turns every solid of the visual meshes outward |
| `launch/sim.launch.py` | Starts Gazebo, controllers, suction, bridges, MoveIt 2, perception (and the recorder) |
| `config/ros2_controllers.yaml` | Trajectory controllers and the position gain |
| `moveit_config/params.py`, `make_acm.py` | MoveIt 2 configuration and self-collision matrix |
| `task/kinematics.py` | Forward kinematics and the tool-down IK |
| `task/motion.py` | MoveIt client: plan (single moves and blended sequences), smooth, check and slow down, execute, settle |
| `task/suction_node.py` | The vacuum gripper model |
| `task/scene.py` | MoveIt planning scene of the cell |
| `task/sorter.py` | The sorting task |
| `perception/detector.py`, `detector_node.py` | YOLO + depth → grasp points; the ROS 2 node |
| `perception/capture_dataset.py`, `train.py` | Auto-labelled dataset and YOLO training |
| `perception/look_pose.py` | Gripper masks and the look-pose search |
| `task/evaluate.py`, `eval_report.py` | Evaluation over random layouts and its dashboard |
| `task/recorder.py`, `render_video.py` | Recording and the video |
| `task/smoke_test.py`, `motion_test.py`, `perception/perception_test.py`, `live_test.py` | Tests |

---

## 16. The whole story in 15 lines

1. The UR10 with its own vacuum tooling is split from one STEP file into links with real masses and a 289.11 mm TCP.
2. A world builder places 12 mixed objects in a source bin and four class bins, inside a factory hall.
3. Gazebo, ros2_control, MoveIt 2 and the perception and suction nodes start with one command.
4. The suction model pumps down in 0.4 s, seals only on a touching object under 31.8 N, and reports the payload.
5. The wrist camera looks into the bin from a pose chosen so the gripper stays out of the picture.
6. YOLO11n, trained on 205 auto-labelled Gazebo images (mAP50 0.986), finds the objects.
7. The depth image turns each box into a grasp point, a surface normal and a yaw.
8. The task takes the highest object first and estimates its weight from its class and size.
9. The steel block (about 3 kg estimated, 2.4 kg true) is flagged and never touched; 0.89 kg is the limit.
10. A close-up refines the grasp point to under a millimetre.
11. The cup goes straight down, seals, confirms the vacuum, test-lifts 5 mm and weighs the part again.
12. Approach, carry and return each run as one blended motion; with the part on the cup it is smoothed, checked
    exactly and slowed to stay within 1 m/s² sideways and 2 m/s² vertical.
13. The part is lowered into its bin with the long side along the bin and vented only once supported.
14. Over 10 layouts, 120 of 120 objects ended where they belong; a cycle takes about 17 s.
15. Everything is logged, scored against Gazebo's ground truth, drawn as a dashboard and recorded as a video.
