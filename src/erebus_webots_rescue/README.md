# erebus_webots_rescue

Autonomous search-and-rescue maze robot and controller built for the **RoboCupJunior Rescue Simulation (Erebus)** platform in **Webots R2025a** (`2027_WebotsR2025a`).

Combines **360° 2D LiDAR occupancy mapping**, **dual pure-side 64×64 RGB cameras** for real-time Victim & CognitiveTarget classification, and a **front-bumper downward colour sensor** for black-hole hazard avoidance and floor feature mapping.

## Custom Robot Configuration (`custom_robot_lidar_cams.json`)

Competition-legal custom e-puck build (**2950 / 3000 pts** budget):

| Component | Name | Cost (pts) | Placement / Role |
| :--- | :--- | :---: | :--- |
| Wheels (×2) | `wheel1`, `wheel2` | 600 | Differential drive, max legal `6.28 rad/s` |
| 360° 2D LiDAR | `lidar` | 500 | Center-mounted (`y = 0.046 m`), unobstructed 360° wall & obstacle mapping |
| Left RGB Camera | `camera_left` (64×64) | 700 | Pure left (`+90°`, `-X`), pitched down `23°`, front-top standoff (`46 mm` to side wall) |
| Right RGB Camera | `camera_right` (64×64) | 700 | Pure right (`-90°`, `+X`), pitched down `23°`, front-top standoff (`46 mm` to side wall) |
| GPS | `gps` | 250 | Drift-free global localization |
| Inertial Unit | `inertial_unit` | 100 | Gimbal-lock-free heading (`yaw`) |
| Downward Colour Sensor | `colour_sensor` | 100 | Front bumper (`z = -0.0365 m, y = 0.0315 m`) for early black-hole detection, swamps, checkpoints, contact & passage tiles |
| **Total** | | **2950 / 3000** | |

## Autonomous Controller (`lidar_cam_mapper.py`)

- **360° LiDAR Occupancy & Erebus 4×4 Matrix Builder:**
  - Integrates horizontal LiDAR scans into a `0.03 m` subcell hit/free grid (`4×4` subcells per `0.12 m` tile).
  - Detects walls, internal half-walls, and obstacle tiles (`x`), aligns start tile (`5`), overlays floor markers (`2` hole, `3` swamp, `4` checkpoint, `k` contact tile, room passages) and detected wall tokens, and submits the map (`M`) and exit (`E`) on completion.
- **Rotation- & Shadow-Invariant Computer Vision (`TokenDetector`):**
  - **Victims (`H`, `S`, `U`) + 3D Fake Rejection:** Wall-masked ink extraction with two-stage normalized cross-correlation (24 rotated full-face templates → upright mouth ROI classifier). Rejects 3D-extruded Fake victims via protruding-mesh dark-pixel ratio filtering (`dark_ratio ∈ [0.10, 0.40]`).
  - **CognitiveTargets (`F`, `P`, `C`, `O`):** Shadow-invariant HSV 5-ring bullseye decoder (`K=-2, R=-1, Y=0, G=+1, B=+2`), excluding muted teal walls and brown swamp tiles.
  - **Camera-Ray × LiDAR Fusion:** Exact robot-local ray intersection between side cameras and 360° LiDAR scan for sub-centimeter world token localization (`<= 0.09 m` Erebus scoring radius), with standstill verification (`>= 1.12 s` stopped + multi-frame voting).
- **Front-Bumper Black-Hole Avoidance & Navigation:**
  - `colour_sensor` detects black holes ahead of the chassis, immediately triggers emergency reverse (`BACKUP_HOLE`), projects and marks `'2'` on the hole tile, and replans around it.
  - Dijkstra frontier exploration (penalizing swamp tiles `'3'`), automatic battery recharging on cyan contact tiles (`'k'`), and autonomous return to the start tile for Map Bonus & Exit Bonus.

## Verified Performance (`2027_d1r1.wbt`)

- **5 / 5 real Victims** detected at **100% exact type** (`H`, `U`, `H`, `S`, `U`) with **0 Fake-victim penalties** and **0 misidentifications**
- **4 / 5 CognitiveTargets** detected & localized within millimeters
- **Black hole `(0, 1)`** detected early by front `colour_sensor` and cleanly avoided & mapped (`'2'`)
- **Full 26-tile maze exploration**, mid-run battery recharge on contact tile (`40% -> 98.8%`), map submission (`25×37`), and autonomous return + exit (`135.0` base score before Map Bonus & Exit Bonus)

## How to Run (Webots R2025a + Erebus)

1. Install **Webots R2025a** and clone Erebus (`2027_WebotsR2025a` branch):
   ```bash
   git clone -b 2027_WebotsR2025a https://github.com/robocup-junior/erebus.git
   cd erebus
   ```
2. Generate `custom_robot.proto` from `custom_robot_lidar_cams.json`:
   ```bash
   cp <path-to-this-folder>/custom_robot_lidar_cams.json .
   cd game/controllers/MainSupervisor
   python3 -c "import json, ProtoGenerator; ProtoGenerator.generate_robot_proto(json.load(open('../../../custom_robot_lidar_cams.json')))"
   cd ../../..
   ```
3. Deploy the controller:
   ```bash
   mkdir -p game/controllers/robot0Controller
   cp <path-to-this-folder>/lidar_cam_mapper.py game/controllers/robot0Controller/robot0Controller.py
   chmod +x game/controllers/robot0Controller/robot0Controller.py
   ```
4. Launch Webots (use `--mode=fast` for fastest simulation speed; on WSL2 with an NVIDIA GPU, enable D3D12 hardware acceleration):
   ```bash
   GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA \
     webots --mode=fast game/worlds/2027_d1r1.wbt
   ```
5. Open the Erebus Control Panel at `http://127.0.0.1:1234/robot_windows/MainSupervisorWindow/MainSupervisorWindow.html?name=robot` and click **Run**.
