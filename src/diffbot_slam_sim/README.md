# diffbot_slam_sim

Custom differential-drive robot simulation with a 360-degree 2D LiDAR in **Gazebo Harmonic** and **ROS 2 Jazzy**, supporting both real-time **SLAM (`slam_toolbox`)** and **Autonomous Navigation (`Nav2`)**.

## Architecture

- **Robot model:** `description/diffbot.urdf.xacro` (`base_footprint` -> `base_link`, drive wheels, rear caster, 360-degree `gpu_lidar`)
- **World:** `worlds/indoor_slam.sdf` (10 m x 8 m indoor arena with rooms, corridors, and landmarks)
- **Bridge:** `config/ros_gz_bridge.yaml` (`/clock`, `/cmd_vel`, `/odom`, `/tf`, `/scan`, `/joint_states`)
- **SLAM:** `config/slam_toolbox_params.yaml` (`online_async`, 0.05 m resolution)
- **Nav2:** `config/nav2_params.yaml` (AMCL localization, Navfn A* planner, Regulated Pure Pursuit controller, local/global costmaps, velocity smoother, collision monitor)
- **Maps:** `maps/indoor_arena_nav.{yaml,pgm}` (aligned SLAM map for Nav2) and `maps/indoor_arena.{yaml,pgm}`

## 1. Run SLAM & Teleop

```bash
cd ~/robotics_ws
colcon build --symlink-install
source install/setup.bash

# Terminal 1: Launch Gazebo Harmonic + slam_toolbox + RViz2
ros2 launch diffbot_slam_sim slam.launch.py

# Terminal 2: Drive with keyboard teleop (English lowercase keys: i, j, l, ,, k)
ros2 run teleop_twist_keyboard teleop_twist_keyboard

# Terminal 3 (while SLAM is running): Save map
ros2 run nav2_map_server map_saver_cli -f ~/robotics_ws/src/diffbot_slam_sim/maps/my_map --ros-args -p save_map_timeout:=10.0
```

## 2. Run Autonomous Navigation (Nav2)

```bash
cd ~/robotics_ws
source install/setup.bash
ros2 launch diffbot_slam_sim nav2.launch.py
```

In RViz2:
1. AMCL auto-initializes at `(0, 0, 0)` matching the Gazebo spawn pose (you can refine anytime with **2D Pose Estimate**).
2. Click **Nav2 Goal** in the top toolbar, click and drag an arrow anywhere in free space, and watch `diffbot` plan an A* path and navigate around obstacles autonomously.
