# Hazard-Aware Mobile Robot (HAR) using Nav2 & SLAM

An autonomous differential-drive mobile robot system built with **ROS 2** that extends standard 2D LiDAR navigation with **vision-based ground hazard detection** and **YOLO26 ONNX dynamic obstacle speed limiting**.

Low-profile ground obstacles that fall below the planar LiDAR scan are detected from a monocular USB camera via contour analysis and Inverse Perspective Mapping (IPM), then injected as a virtual `LaserScan` (`/hazard/contour_scan`) into the **Nav2** local and global costmaps as well as the **Collision Monitor**. In parallel, a YOLO26 ONNX detector identifies dynamic obstacles (people, cats, dogs) and caps robot speed via `/speed_limit`.

> [!IMPORTANT]
> **`robot_bringup.launch.py` is the total (all-in-one) launch file** for the complete robot system.
> - On the pre-configured robot environment, run **`~/launch_setup.sh`** (activates the existing virtualenv, sources `~/hazard_ws/install/setup.bash`, prevents duplicate launches, and runs `robot_bringup.launch.py`).
> - Directly via ROS 2:
>   ```bash
>   ros2 launch har_bringup robot_bringup.launch.py use_composition:=True enable_yolo:=true
>   ```

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Workspace Packages](#workspace-packages)
- [Total Launch File: `robot_bringup.launch.py`](#total-launch-file-robot_bringuplaunchpy)
- [Launch Arguments Reference](#launch-arguments-reference)
- [Setup & Installation](#setup--installation)
- [Hardware & Udev Setup](#hardware--udev-setup)
- [Configuration Notes](#configuration-notes)
- [Usage](#usage)
- [ROS 2 Interfaces & TF Tree](#ros-2-interfaces--tf-tree)
- [Troubleshooting](#troubleshooting)
- [Maintainer & License](#maintainer--license)

---

## Overview

Planar 2D LiDAR scanners only sense obstacles at a fixed horizontal height. Low-profile hazards on the floor (cables, debris, steps, small objects) pass beneath the scan plane undetected.

The **Hazard-Aware Mobile Robot (HAR)** combines three perception and control layers:

1. **RPLiDAR A1/A2 (`/scan`)**: 360° planar distance sensing for mapping, localization, and obstacle avoidance.
2. **Contour Ground Hazard Detection (`contour_hazard_3.py`)**: Undistorts the camera stream, filters glare and horizon regions within a forward ground trapezoid, tracks stabilized contours over time, projects lower contact polylines to metric ground coordinates via IPM, and publishes `/hazard/contour_scan` (plus optional wet/glare speed limiting on `/speed_limit`).
3. **YOLO26 Dynamic Obstacle Detection (`yolo_hazard_node_3.py`)**: Runs ONNX Runtime CPU inference (`yolo26n.onnx`) on the lower portion of the camera frame to detect dynamic classes (`person`, `cat`, `dog` by default), publishing JSON detections on `/hazard/yolo_detections` and throttling Nav2 velocity via `/speed_limit`.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Hardware ["Hardware Layer"]
        LIDAR["RPLiDAR A1/A2 (/dev/lidar)"]
        CAM["USB Camera (/dev/camera)"]
        MCU["Arduino / Motor Controller (/dev/arduino)"]
    end

    subgraph Nodes ["ROS 2 Hardware & Perception Nodes"]
        RSP["robot_state_publisher (BB2.urdf)"]
        RPLIDAR["rplidar_composition"]
        BASE["robot_base_node.py"]
        CAMPUB["camera_pub.py"]
        CONTOUR["contour_hazard_3.py"]
        YOLO["yolo_hazard_node_3.py (optional)"]
    end

    subgraph Nav ["SLAM & Nav2 Stack"]
        SLAM["slam_toolbox (online_async)"]
        NAV2["Nav2 Stack (nav2_container)"]
    end

    LIDAR -->|Serial 115200| RPLIDAR
    RPLIDAR -->|/scan| SLAM
    RPLIDAR -->|/scan| NAV2

    MCU <-->|Serial T: / V: 115200| BASE
    BASE -->|/odom, /joint_states & TF odom->base_footprint| SLAM
    BASE -->|/odom & TF| NAV2
    NAV2 -->|/cmd_vel| BASE

    CAM --> CAMPUB
    CAMPUB -->|/camera/image_raw| CONTOUR
    CAMPUB -->|/camera/image_raw| YOLO

    CONTOUR -->|/hazard/contour_scan| NAV2
    YOLO -->|/speed_limit| NAV2
    YOLO -->|/hazard/yolo_detections| CONTOUR

    RSP -->|TF tree| NAV2
```

---

## Workspace Packages

| Package | Role | Key Installed Artifacts |
|---|---|---|
| **`har_bringup`** | System orchestration | `launch/robot_bringup.launch.py` (**total launch file**) plus helper/legacy launch files (`robot_slam.launch.py`, `robot_navigation.launch.py`, `navslam.launch.py`, `script.launch.py`). |
| **`har_description`** | Robot model & TF | `urdf/BB2.urdf`, STL meshes, and `launch/description.launch.py`. |
| **`har_hardware`** | Sensors & motor base | `scripts/camera_pub.py` and `scripts/robot_base_node.py` (combined serial bridge, `cmd_vel` converter, odometry, and joint state publisher). |
| **`har_perception`** | Vision hazard detection | `scripts/contour_hazard_3.py`, `scripts/yolo_hazard_node_3.py`, camera calibration (`config/calibration-data.yaml`), vision config (`config/new_config.json`), and `config/yolo26n.onnx`. |
| **`har_slam`** | 2D SLAM | `launch/slam.launch.py`, `config/mapper_params_online_async.yaml`, and saved maps (`maps/map1.yaml`, `maps/map1.pgm`). |
| **`har_navigation`** | Nav2 stack | `launch/navigation.launch.py`, `launch/custom_navigation_launch.py`, `launch/localization.launch.py`, `config/nav2_params.yaml`, and `config/custom_behaviour_tree.xml`. |

---

## Total Launch File: `robot_bringup.launch.py`

`har_bringup/launch/robot_bringup.launch.py` is the **total launch file** that brings up the entire robot stack in staged order using `TimerAction` delays:

```bash
ros2 launch har_bringup robot_bringup.launch.py
```

### Startup Sequence

| Delay | Component | Notes |
|---|---|---|
| **0.0 s** | `robot_state_publisher` | Loads `har_description/urdf/BB2.urdf` (when `use_sim_time:=false`). |
| **0.0 s** | `rplidar_composition` | RPLiDAR driver on `/dev/lidar` at `115200` baud, `frame_id: laser`, `angle_compensate: true`, `auto_standby: true`. |
| **5.0 s** | `robot_base_node.py` | Connects to `/dev/arduino`, subscribes to `/cmd_vel`, publishes `/odom`, `/joint_states`, and `odom -> base_footprint` TF (`ticks_per_rev: 4680.0`, `publish_serial_topics: false`). |
| **10.0 s** | `camera_pub.py` | Opens `/dev/camera` (640x480 @ 30 Hz) and publishes `/camera/image_raw` and `/camera/camera_info`. |
| **20.0 s** | `contour_hazard_3.py` | Publishes `/hazard/contour_scan` (launched with `detect_wet_glare: false`). |
| **20.0 s** | `yolo_hazard_node_3.py` | Launched only when `enable_yolo:=true`; publishes `/hazard/yolo_detections` and `/speed_limit`. |
| **20.0 s** | `har_slam/launch/slam.launch.py` | Starts `slam_toolbox` (`online_async`) with `mapper_params_online_async.yaml`. |
| **25.0 s** | `har_navigation/launch/navigation.launch.py` | Starts Nav2 (`controller_server`, `smoother_server`, `planner_server`, `behavior_server`, `velocity_smoother`, `collision_monitor`, `bt_navigator`, and lifecycle manager) with `nav2_params.yaml`. |

### Launch Arguments

| Argument | Default | Description |
|---|---|---|
| `use_sim_time` | `false` | Use simulation clock if `true`, hardware clock if `false`. |
| `use_composition` | `True` | Run Nav2 servers inside `component_container_isolated` (`nav2_container`). |
| `enable_yolo` | `true` | Enable or disable `yolo_hazard_node_3.py` inference. |
| `urdf_file` | `BB2.urdf` | URDF file name in `har_description/urdf/`. |
| `slam_params_file` | `har_slam/config/mapper_params_online_async.yaml` | Full path to the SLAM Toolbox parameter YAML file. |
| `nav2_params_file` | `nav2_params.yaml` | Parameter file name inside `har_navigation/config/`. |


> [!NOTE]
> The other launch files in `har_bringup/launch/` (`robot_slam.launch.py`, `robot_navigation.launch.py`, `navslam.launch.py`, `script.launch.py`) are partial/testing launch files. For full autonomous operation, always use **`robot_bringup.launch.py`**.

---

## Setup & Installation

### Prerequisites

- **OS**: Ubuntu 24.04 LTS (recommended) or Ubuntu 22.04 LTS
- **ROS 2**: Jazzy Jalisco (tested) or Humble Hawksbill
- **Python**: 3.12 (Ubuntu 24.04) / 3.10 (Ubuntu 22.04)

### 1. Create a Workspace & Clone

```bash
mkdir -p ~/hazard_ws/src
cd ~/hazard_ws/src
git clone -b develop https://github.com/intern-asimov/custom_hazard_navigation--task9.git
```

### 2. Install ROS 2 System Dependencies

Install system dependencies via `rosdep` (recommended):

```bash
cd ~/hazard_ws
sudo apt update
rosdep update
rosdep install --from-paths src --ignore-src -r -y
```

Or install the required ROS 2 and system Python packages manually:

```bash
sudo apt install -y \
    ros-$ROS_DISTRO-navigation2 \
    ros-$ROS_DISTRO-nav2-bringup \
    ros-$ROS_DISTRO-slam-toolbox \
    ros-$ROS_DISTRO-rplidar-ros \
    ros-$ROS_DISTRO-robot-state-publisher \
    ros-$ROS_DISTRO-joint-state-publisher-gui \
    ros-$ROS_DISTRO-cv-bridge \
    ros-$ROS_DISTRO-tf2-ros \
    ros-$ROS_DISTRO-teleop-twist-keyboard \
    python3-numpy \
    python3-opencv \
    python3-serial \
    python3-yaml \
    python3-pip
```

### 3. Install Python Dependencies (`requirements.txt`)

A [`requirements.txt`](requirements.txt) file is provided at the root of this repository for the Python runtime dependencies (`numpy<2`, `opencv-python`, `PyYAML`, `pyserial`, `onnxruntime`).

**Recommended on Ubuntu 24.04 / ROS 2 Jazzy** (to avoid pip overriding apt's `python3-opencv` / `numpy` used by `cv_bridge`):

```bash
# Install apt packages above for numpy, opencv, pyserial, PyYAML, then install onnxruntime:
pip install --break-system-packages "onnxruntime==1.32.0"
```

**Or install everything from `requirements.txt`** (for a fresh Python environment / virtualenv):

```bash
pip install -r ~/hazard_ws/src/custom_hazard_navigation--task9/requirements.txt
# Add --break-system-packages on Ubuntu 24.04 if installing into system Python
```

### 4. Build & Source the Workspace

```bash
cd ~/hazard_ws
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --symlink-install
source ~/hazard_ws/install/setup.bash
```

*(Optional)* Add sourcing to your `~/.bashrc`:

```bash
echo "source /opt/ros/$ROS_DISTRO/setup.bash" >> ~/.bashrc
echo "source ~/hazard_ws/install/setup.bash" >> ~/.bashrc
```

---

## Hardware & Udev Setup

The launch and hardware nodes expect persistent device symlinks:

- `/dev/lidar` — RPLiDAR A1/A2 (115200 baud)
- `/dev/arduino` — Motor controller microcontroller (115200 baud)
- `/dev/camera` — USB monocular camera

1. Find your device vendor and product IDs:
   ```bash
   lsusb
   ```
2. Create `/etc/udev/rules.d/99-har.rules` (replace `idVendor`/`idProduct` with your actual values):
   ```udev
   # RPLiDAR -> /dev/lidar
   KERNEL=="ttyUSB*", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea60", MODE:="0666", SYMLINK+="lidar"

   # Arduino / Motor Controller -> /dev/arduino
   KERNEL=="ttyACM*", ATTRS{idVendor}=="2341", ATTRS{idProduct}=="0043", MODE:="0666", SYMLINK+="arduino"

   # USB Camera -> /dev/camera
   KERNEL=="video*", ATTRS{idVendor}=="0c45", ATTRS{idProduct}=="6366", MODE:="0666", SYMLINK+="camera"
   ```
3. Reload rules and add your user to `dialout` and `video` groups:
   ```bash
   sudo udevadm control --reload-rules && sudo udevadm trigger
   sudo usermod -aG dialout,video $USER
   ```
   Log out and back in for group changes to take effect.

### Robot Kinematics & Serial Protocol (`robot_base_node.py`)

| Parameter | Default (in `robot_bringup.launch.py`) | Description |
|---|---|---|
| `port` | `/dev/arduino` | Serial device path. |
| `baudrate` | `115200` | Serial baud rate. |
| `wheel_base` | `0.185` m | Distance between left and right wheels. |
| `wheel_radius_l` / `wheel_radius_r` | `0.033` m | Wheel radii. |
| `ticks_per_rev` | `4680.0` | Encoder counts per wheel revolution. |
| `publish_serial_topics` | `False` | Enable `/serial_in` and `/serial_out` debug topics when `True`. |

- **ROS → Arduino**: `T:<left_ticks_per_sec>,<right_ticks_per_sec>\n`
- **Arduino → ROS**: `V:<left_ticks_per_sec>,<right_ticks_per_sec>\n`

---

## Configuration Notes

Before running on a new machine, check these file paths and config files:

1. **Camera calibration file in `camera_pub.py`**:
   `har_hardware/scripts/camera_pub.py` defaults its `calibration_file` parameter to `/home/madhan/Downloads/hz_calibration.npz`. Update this path to point to your camera's `.npz` file (containing `camera_matrix` and `dist_coeffs`) or pass `-p calibration_file:=/path/to/your_calibration.npz` when running `camera_pub.py` standalone.
2. **Perception calibration & tuning**:
   - `har_perception/config/calibration-data.yaml` — camera intrinsics & distortion used by `contour_hazard_3.py` and `yolo_hazard_node_3.py`.
   - `har_perception/config/new_config.json` — blur, Canny edge thresholds, and glare cutoff for `contour_hazard_3.py`.
   - `har_perception/config/yolo26n.onnx` — ONNX model used by `yolo_hazard_node_3.py`.
3. **Nav2 map path (localization mode)**:
   `har_navigation/config/nav2_params.yaml` sets `map_server.ros__parameters.yaml_filename` to `/home/madhan/hazard_ws/src/har_slam/maps/map1.yaml`. Update this if you run `map_server` directly using that parameter file (note: `har_navigation/launch/localization.launch.py` defaults to `har_slam/maps/map1.yaml` via `FindPackageShare`).

---

## Usage

### 1. Pre-Configured Robot Environment (`~/launch_setup.sh`)

On the robot machine (`yashika-desktop`), a helper script `~/launch_setup.sh` is provided in the home directory to reuse the already set-up environment and start the full stack:

```bash
~/launch_setup.sh
```

What `~/launch_setup.sh` does:
1. Activates the existing Python virtual environment (`$HOME/hemand_tests/prod_env/bin/activate`) if not already active.
2. Sources the workspace overlay (`$HOME/hazard_ws/install/setup.bash`) if not already in `AMENT_PREFIX_PATH`.
3. Checks via `pgrep` whether `ros2 launch har_bringup robot_bringup.launch.py` is already running and exits safely without spawning a duplicate instance.
4. Launches the full stack with:
   ```bash
   exec ros2 launch har_bringup robot_bringup.launch.py use_composition:=True enable_yolo:=true
   ```

> [!TIP]
> If the script is not yet executable, run `chmod +x ~/launch_setup.sh` once.

### 2. Launch the Complete Robot System Directly

If your virtualenv and workspace are already sourced, connect the RPLiDAR, Arduino, and USB camera, then run the total launch file directly:

```bash
ros2 launch har_bringup robot_bringup.launch.py
```

#### Common Options

Disable YOLO dynamic obstacle inference (lower CPU usage):

```bash
ros2 launch har_bringup robot_bringup.launch.py enable_yolo:=false
```

Run Nav2 without component composition (separate OS processes, useful for debugging):

```bash
ros2 launch har_bringup robot_bringup.launch.py use_composition:=False
```

Use a custom Nav2 or SLAM parameter file:

```bash
ros2 launch har_bringup robot_bringup.launch.py \
    nav2_params_file:=nav2_params.yaml \
    slam_params_file:=/path/to/mapper_params_online_async.yaml
```

### 3. Visualize & Send Goals in RViz2

In a separate sourced terminal:

```bash
rviz2
```

- Set **Fixed Frame** to `map`.
- Add displays:
  - **RobotModel** (`/robot_description`)
  - **Map** (`/map`, `/global_costmap/costmap`, `/local_costmap/costmap`)
  - **LaserScan** (`/scan` and `/hazard/contour_scan`)
  - **Path** (`/plan`)
  - **Image** (optional debug streams: `/hazard/contour_debug_image`, `/hazard/yolo_debug_image`)
- Use the **Nav2 Goal** tool to command autonomous navigation targets.

### 4. Manual Teleoperation

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

### 5. Save the Map

Once SLAM mapping is complete:

```bash
ros2 run nav2_map_server map_saver_cli -f ~/my_map
```

### 6. Running Individual Components (Optional / Debugging)

```bash
# Robot model + joint state publisher GUI
ros2 launch har_description description.launch.py

# Hardware nodes individually
ros2 run har_hardware robot_base_node.py --ros-args -p port:=/dev/arduino -p ticks_per_rev:=4680.0
ros2 run har_hardware camera_pub.py --ros-args -p camera_index:=/dev/camera -p calibration_file:=/path/to/hz_calibration.npz

# Perception nodes individually
ros2 run har_perception contour_hazard_3.py --ros-args -p detect_wet_glare:=false
ros2 run har_perception yolo_hazard_node_3.py

# SLAM or Nav2 individually
ros2 launch har_slam slam.launch.py
ros2 launch har_navigation navigation.launch.py
ros2 launch har_navigation localization.launch.py map:=/path/to/map.yaml
```

---

## ROS 2 Interfaces & TF Tree

### Key Topics

| Topic | Type | Publisher → Subscriber | Description |
|---|---|---|---|
| `/scan` | `sensor_msgs/msg/LaserScan` | `rplidar_composition` → SLAM, Nav2, Collision Monitor | 360° planar LiDAR scan. |
| `/hazard/contour_scan` | `sensor_msgs/msg/LaserScan` | `contour_hazard_3.py` → Nav2 Costmaps, Collision Monitor | Virtual laser scan of ground hazards (edges/debris). |
| `/hazard/yolo_detections` | `std_msgs/msg/String` | `yolo_hazard_node_3.py` → optional consumers | JSON bounding boxes, confidences, and COCO class IDs. |
| `/speed_limit` | `nav2_msgs/msg/SpeedLimit` | `yolo_hazard_node_3.py` (and `contour_hazard_3.py` if wet glare enabled) → `controller_server` | Percentage velocity cap (`80%` for dynamic obstacles; `0%` restores full speed). |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | `camera_pub.py` → perception nodes | Raw 640×480 BGR image stream. |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | `camera_pub.py` → optional consumers | Camera intrinsics and distortion parameters. |
| `/hazard/contour_debug_image` | `sensor_msgs/msg/Image` | `contour_hazard_3.py` → RViz2 | Annotated contour & trapezoid overlay (published only when subscribed). |
| `/hazard/yolo_debug_image` | `sensor_msgs/msg/Image` | `yolo_hazard_node_3.py` → RViz2 | Annotated YOLO detections & ROI line (published only when subscribed). |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | Collision Monitor / Teleop → `robot_base_node.py` | Final linear/angular velocity command. |
| `/odom` | `nav_msgs/msg/Odometry` | `robot_base_node.py` → SLAM, Nav2 | Wheel encoder odometry. |
| `/joint_states` | `sensor_msgs/msg/JointState` | `robot_base_node.py` → `robot_state_publisher` | Wheel positions/velocities (`j1`, `j2`). |
| `/map` | `nav_msgs/msg/OccupancyGrid` | `slam_toolbox` → Nav2, RViz2 | 2D occupancy grid map. |

### TF Transform Tree

```text
map (slam_toolbox)
 └── odom (robot_base_node.py)
      └── base_footprint (robot_base_node.py)
           └── base_link (robot_state_publisher)
                ├── original_base_link
                ├── lidar
                │    ├── lidar_mesh
                │    └── laser (RPLiDAR scan frame)
                └── camera_tilt
                     └── camera_link
                          └── camera_optical_frame
```

---

## Troubleshooting

1. **Permission denied on `/dev/arduino` or `/dev/lidar`**:
   Check device symlinks (`ls -l /dev/arduino /dev/lidar /dev/camera`) and confirm your user is in the `dialout` and `video` groups. As a quick test: `sudo chmod 666 /dev/arduino /dev/lidar`.
2. **`camera_pub.py` fails to load calibration**:
   Verify the `.npz` path passed to `calibration_file` (default in code is `/home/madhan/Downloads/hz_calibration.npz`). Ensure the archive contains `camera_matrix` and `dist_coeffs`.
3. **`ModuleNotFoundError: No module named 'onnxruntime'`**:
   Install it with `pip install --break-system-packages "onnxruntime==1.32.0"` (or launch with `enable_yolo:=false` to skip YOLO inference).
4. **RPLiDAR fails to start or publish `/scan`**:
   Confirm the baud rate matches your sensor (`115200` for A1/A2, `256000` for A3) in `har_bringup/launch/robot_bringup.launch.py`.
5. **High CPU usage on low-power SBCs**:
   Launch with `enable_yolo:=false`, or increase `process_every_n_frames` / lower `process_rate_hz` in `yolo_hazard_node_3.py`.
6. **Contour detection false positives or misses**:
   Check `har_perception/config/calibration-data.yaml`, tune `har_perception/config/new_config.json`, and verify camera extrinsics (`camera_height: 0.17`, `camera_pitch_deg: 15.0`) in `contour_hazard_3.py`.

---

## Maintainer & License

- **Maintainer**: Hemand Sunny (`hemand.sunny@zohorobotics.com`)