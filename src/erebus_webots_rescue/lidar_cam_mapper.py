"""
Erebus Rescue Simulation Controller — LiDAR Mapping + Left/Right Camera Token Detection
=======================================================================================
Uses custom robot (`custom_robot_lidar_cams.json`, 2950/3000 pts):
  - 360-degree 2D LiDAR (`lidar`)       : Wall/obstacle occupancy mapping & collision avoidance
  - Left & Right 64x64 RGB Cameras      : Rotation-invariant Victim (H/S/U) & CognitiveTarget (F/P/C/O)
    (`camera_left`, `camera_right`)       detection, with Fake-victim rejection
  - GPS (`gps`) + InertialUnit (`inertial_unit`) : Drift-free localization & heading
  - Downward Colour Sensor (`colour_sensor`)     : Holes, swamps, checkpoints, contact & passage tiles
  - Emitter / Receiver                  : Token reporting, map submission ('M'), game info ('G'), exit ('E')
"""

import heapq
import math
import struct
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from controller import Robot


# ==============================================================================
# CONSTANTS & ROBOT GEOMETRY
# ==============================================================================
TILE_SIZE = 0.12          # 0.12 m per Erebus tile (0.3 * 0.4 scale)
SUB_SIZE = 0.03           # 4x4 subcells per tile
MAX_VEL = 6.28            # Max legal wheel angular velocity (rad/s)
CRUISE_VEL = 6.28         # Full maximum legal forward speed
TURN_VEL = 5.4            # High-speed in-place turns

# Side camera mounting (matches custom_robot_lidar_cams.json: pure Left +90 deg & pure Right -90 deg)
# Mounted at front-top edge (x=+/-0.009m, y=0.0555m, z=-0.0325m, pitch_down=23 deg) for ~46mm wall standoff
CAM_FOV = 0.84            # Radians (48.1 deg)
CAM_CONFIGS = [
    ("camera_left",  math.radians(+90.0), -0.009, -0.0325),   # Pure LEFT (-X)
    ("camera_right", math.radians(-90.0), +0.009, -0.0325),   # Pure RIGHT (+X)
]
COLOUR_SENSOR_OFFSET = 0.0365 # Front bumper downward colour_sensor offset (m)

# Cardinal directions in tile grid (tx increases +X East, tz increases +Z South)
# Heading yaw: 0 = North (-Z), +pi/2 = West (-X), pi = South (+Z), -pi/2 = East (+X)
DIRS = [
    ("N",  0, -1,  0.0),
    ("W", -1,  0,  math.pi / 2.0),
    ("S",  0,  1,  math.pi),
    ("E",  1,  0, -math.pi / 2.0),
]

TARGET_SCORE_MAP = {"K": -2, "R": -1, "Y": 0, "G": 1, "B": 2}
TARGET_TYPES = ["F", "P", "C", "O"]


def wrap_angle(a: float) -> float:
    """Wrap angle to [-pi, pi]."""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


# ==============================================================================
# FLOOR TILE CLASSIFIER (colour_sensor)
# ==============================================================================
def classify_floor_rgb(r: int, g: int, b: int) -> str:
    """Classify floor tile color from 1x1 downward colour_sensor."""
    # Hole / black trap (front bumper colour_sensor)
    if r < 52 and g < 52 and b < 52:
        return "2"

    # Contact / battery recharge tile (cyan: diffuseColor 0, 0.635, 0.635)
    if r < 75 and g > 90 and b > 90 and (g - r) > 40 and (b - r) > 40:
        return "k"

    # Connection tiles (room passages)
    # Green (1 <-> 4): 0.0, 0.8, 0.0
    if g > 125 and r < 75 and b < 75 and (g - r) > 55 and (g - b) > 55:
        return "g"
    # Blue (1 <-> 2): 0.1, 0.1, 0.9
    if b > 135 and r < 85 and g < 85 and (b - r) > 55 and (b - g) > 55:
        return "b"
    # Purple (2 <-> 3): 0.3, 0.1, 0.6
    if b > 85 and r > 40 and g < 65 and (b - g) > 35 and (r - g) > 15:
        return "p"
    # Red (3 <-> 4): 0.9, 0.1, 0.1
    if r > 140 and g < 75 and b < 75 and (r - g) > 65 and (r - b) > 65:
        return "r"
    # Yellow (1 <-> 3): 0.9, 0.9, 0.1
    if r > 150 and g > 150 and b < 75 and abs(r - g) < 40:
        return "y"
    # Orange (2 <-> 4): 0.9, 0.6, 0.1
    if r > 145 and 85 < g < 165 and b < 65 and (r - g) > 30:
        return "o"

    # Swamp (brown: diffuseColor 0.518, 0.392, 0.192 — allow shaded walls/lighting)
    if r > 58 and g > 42 and b < 105 and (r - b) > 22 and (g - b) > 10 and r > g:
        return "3"

    # Normal bright white floor
    if r > 205 and g > 205 and b > 205:
        return "0"

    # Checkpoint (CorrodedMetal metallic gray/silver)
    if 55 <= r <= 200 and 55 <= g <= 200 and 55 <= b <= 200 and (max(r, g, b) - min(r, g, b)) < 50:
        return "4"

    return "0"


# ==============================================================================
# TOKEN DETECTOR (Left & Right 64x64 RGB Cameras — Shadow & Rotation Invariant)
# ==============================================================================
class TokenDetector:
    """Detects Erebus Victims (H/S/U faces, rotation- and shadow-invariant) and
    CognitiveTargets (F/P/C/O 5-ring bullseyes, shadow-invariant HSV), while
    rejecting Fake 3D letters (H/S/U)."""

    def __init__(self) -> None:
        self._face_full_rots, self._face_mouth_temps = self._build_face_templates()

    @staticmethod
    def _build_face_templates():
        """Precompute 24 rotated full-face templates + 3 canonical upright mouth ROI templates
        tightly cropped to the circular face ring (matching Erebus H/S/U victim PNGs)."""
        full_rots = []
        mouth_temps = {}
        for kind in ("H", "S", "U"):
            t = np.full((128, 128), 255, dtype=np.uint8)
            cv2.circle(t, (64, 64), 52, 0, 6)
            cv2.ellipse(t, (44, 50), (9, 14), 0, 0, 360, 0, -1)
            cv2.ellipse(t, (84, 50), (9, 14), 0, 0, 360, 0, -1)
            if kind == "H":
                cv2.ellipse(t, (64, 118), (46, 44), 0, 224, 316, 0, 6)
            elif kind == "S":
                cv2.line(t, (30, 84), (98, 84), 0, 6)
            elif kind == "U":
                cv2.ellipse(t, (64, 50), (46, 44), 0, 44, 136, 0, 6)

            tc = t[8:120, 8:120]
            t32 = cv2.GaussianBlur(
                cv2.resize(tc, (32, 32), interpolation=cv2.INTER_AREA), (3, 3), 0
            ).astype(np.float32)
            m = t32[16:28, 5:27].copy()
            m -= m.mean()
            m /= float(np.linalg.norm(m)) + 1e-6
            mouth_temps[kind] = m

            for deg in range(0, 360, 15):
                M = cv2.getRotationMatrix2D((56, 56), deg, 1.0)
                r = cv2.warpAffine(tc, M, (112, 112), borderValue=255)
                r24 = cv2.GaussianBlur(
                    cv2.resize(r, (24, 24), interpolation=cv2.INTER_AREA), (3, 3), 0
                ).astype(np.float32)
                r24 -= r24.mean()
                r24 /= float(np.linalg.norm(r24)) + 1e-6
                full_rots.append((deg, r24))

        return full_rots, mouth_temps

    @staticmethod
    def _classify_hsv_krygb(h: int, s: int, v: int) -> Optional[str]:
        """Shadow-invariant HSV classifier for CognitiveTarget rings {K, R, Y, G, B}.
        Excludes muted teal walls (H ~ 84..103) and brown swamp floor (H ~ 18..20)."""
        h, s, v = int(h), int(s), int(v)
        if v < 36:
            return "K"
        if s < 75:
            return None
        if h <= 15 or h >= 165:
            return "R"
        if 23 <= h <= 42:
            return "Y"
        if 44 <= h <= 80:
            return "G"
        if 105 <= h <= 140:
            return "B"
        return None

    def detect_cognitive_targets(self, bgr: np.ndarray) -> List[Tuple[str, float, float]]:
        """Return list of (label, u_center_px, area) for CognitiveTargets (sunlit, shaded, or close-up)."""
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        vivid = (
            (V >= 28)
            & (S >= 75)
            & (
                (H <= 15)
                | (H >= 165)
                | ((H >= 23) & (H <= 42))
                | ((H >= 44) & (H <= 80))
                | ((H >= 105) & (H <= 140))
            )
        ).astype(np.uint8) * 255
        blk = (V < 36).astype(np.uint8) * 255

        vivid_dil = cv2.dilate(vivid, np.ones((5, 5), np.uint8), iterations=2)
        mask = cv2.bitwise_or(vivid, cv2.bitwise_and(blk, vivid_dil))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[Tuple[str, float, float]] = []

        for c in cnts:
            area = cv2.contourArea(c)
            if area < 90 or area > 3800:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            # Reject floor patches (swamp / colored tiles sit strictly in lower half touching bottom)
            if y > int(h * 0.48) and (y + bh) >= (h - 2):
                continue
            if bh < 12 or bw < 10:
                continue
            aspect = bw / float(bh)
            if aspect < 0.45 or aspect > 1.85:
                continue
            fill = area / float(bw * bh)
            if fill < 0.48:
                continue

            # Handle close-up pure-side targets clipped on bottom, top, left, or right edge
            # At pitch_down=23 deg, vertical foreshortening is cos(23 deg) ~= 0.92
            if (y + bh) >= (h - 1) and y > 2 and bw >= 26 and bw > bh:
                cx = x + bw * 0.5
                rx = bw * 0.5
                ry = bw * 0.46
                cy = y + ry
            elif y <= 1 and (y + bh) < (h - 2) and bw >= 26 and bw > bh:
                cx = x + bw * 0.5
                rx = bw * 0.5
                ry = bw * 0.46
                cy = (y + bh) - ry
            elif (x + bw) >= (w - 1) and x > 4 and bh > int(bw * 0.85):
                est_w = max(bw, int(round(bh * 1.08)))
                cx = x + est_w * 0.5
                rx = est_w * 0.5
                cy = y + bh * 0.5
                ry = bh * 0.5
            elif x <= 1 and (x + bw) < (w - 4) and bh > int(bw * 0.85):
                est_w = max(bw, int(round(bh * 1.08)))
                cx = (x + bw) - est_w * 0.5
                rx = est_w * 0.5
                cy = y + bh * 0.5
                ry = bh * 0.5
            else:
                cx = x + bw * 0.5
                cy = y + bh * 0.5
                rx = bw * 0.5
                ry = bh * 0.5

            if cx < 4 or cx > (w - 4) or cy < 4 or cy > (h + 12):
                continue

            rings: List[str] = []
            ring_votes_ok = True
            for frac in (0.90, 0.70, 0.50, 0.30, 0.0):
                if frac == 0.0:
                    pts = [(int(round(cx + dx)), int(round(cy + dy))) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
                    pts.extend([(int(round(cx)), int(round(cy)))] * 3)
                else:
                    pts = [
                        (
                            int(round(cx + frac * rx * math.cos(2.0 * math.pi * k / 24))),
                            int(round(cy + frac * ry * math.sin(2.0 * math.pi * k / 24))),
                        )
                        for k in range(24)
                    ]
                votes: Dict[str, int] = {}
                in_b = 0
                for px, py in pts:
                    if 0 <= px < w and 0 <= py < h:
                        in_b += 1
                        lbl = self._classify_hsv_krygb(*hsv[py, px])
                        if lbl is not None:
                            votes[lbl] = votes.get(lbl, 0) + 1
                if in_b < 3 or not votes:
                    ring_votes_ok = False
                    break
                best_col = max(votes, key=votes.get)
                if votes[best_col] < max(2, int(in_b * 0.38)):
                    ring_votes_ok = False
                    break
                rings.append(best_col)

            if not ring_votes_ok or len(rings) != 5:
                continue

            code = "".join(rings)
            # Ignore single-color artifacts unless YYYYY (a valid CognitiveTarget); reject low floor yellow tiles
            if len(set(rings)) == 1:
                if code != "YYYYY" or y > int(h * 0.42):
                    continue

            score_sum = sum(TARGET_SCORE_MAP[ch] for ch in rings)
            if 0 <= score_sum <= 3:
                detections.append((TARGET_TYPES[score_sum], float(cx), float(area)))

        return detections

    def detect_victims(self, bgr: np.ndarray) -> List[Tuple[str, float, float]]:
        """Return list of (label, u_center_px, area) for real flat 2D Victim faces (H/S/U).
        Cleanly rejects 3D extruded Fake victims (whose protruding mesh yields >45% dark pixels)."""
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 2] > 60) & (hsv[:, :, 1] < 55)).astype(np.uint8) * 255
        white[:2, :] = 0
        white[h - 4:, :] = 0

        closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: List[Tuple[str, float, float]] = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 60 or area > 2900:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if y <= 2 or (y + bh) >= (h - 3):
                continue
            if bw < 10 or bh < 10 or bw > 56 or bh > 56:
                continue
            aspect = bw / float(bh)
            if aspect < 0.55 or aspect > 1.50:
                continue

            patch_bgr = bgr[y:y + bh, x:x + bw]
            patch_hsv = hsv[y:y + bh, x:x + bw]
            gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)

            # Mask out colored teal wall corners around tilted victim squares
            wall_mask = patch_hsv[:, :, 1] > 60
            non_wall = gray[~wall_mask]
            if non_wall.size < 40:
                continue
            p95 = float(np.percentile(non_wall, 95))
            p05 = float(np.percentile(non_wall, 5))
            if p95 - p05 < 35.0:
                continue

            clean = gray.copy()
            clean[wall_mask] = int(p95)
            mid = p05 + 0.52 * (p95 - p05)
            ink = clean < mid
            dark_ratio = float(np.mean(ink[~wall_mask]))

            # CRITICAL REAL vs 3D-FAKE DISCRIMINATOR:
            # Flat 2D Victim: thin black line art -> dark_ratio in [0.10, 0.40]
            # 3D Extruded Fake Victim: thick protruding black sides -> dark_ratio in [0.48, 0.88]
            if dark_ratio < 0.10 or dark_ratio > 0.40:
                continue

            ys, xs = np.where(ink)
            if ys.size < 12:
                continue
            # Reject heavily edge-clipped signs
            if (x == 0 and int(np.sum(xs == 0)) > 3) or ((x + bw) == w and int(np.sum(xs == bw - 1)) > 3):
                continue

            iy0 = max(0, int(ys.min()) - 1)
            iy1 = min(bh, int(ys.max()) + 2)
            ix0 = max(0, int(xs.min()) - 1)
            ix1 = min(bw, int(xs.max()) + 2)
            if (iy1 - iy0) < 7 or (ix1 - ix0) < 6:
                continue

            face_crop = clean[iy0:iy1, ix0:ix1]
            g24 = cv2.GaussianBlur(
                cv2.resize(face_crop, (24, 24), interpolation=cv2.INTER_LINEAR), (3, 3), 0
            ).astype(np.float32)
            g24 -= g24.mean()
            nrm = float(np.linalg.norm(g24))
            if nrm < 1e-4:
                continue
            g24 /= nrm

            best_deg = 0
            best_val = -1.0
            for deg, r24 in self._face_full_rots:
                sc = float(np.sum(g24 * r24))
                if sc > best_val:
                    best_val = sc
                    best_deg = deg

            if best_val < 0.52:
                continue

            g32 = cv2.resize(face_crop, (32, 32), interpolation=cv2.INTER_LINEAR)
            M = cv2.getRotationMatrix2D((16, 16), -best_deg, 1.0)
            upright = cv2.warpAffine(g32, M, (32, 32), borderValue=int(p95))
            ub = cv2.GaussianBlur(upright, (3, 3), 0).astype(np.float32)
            m = ub[16:28, 5:27].copy()
            m -= m.mean()
            mn = float(np.linalg.norm(m))
            if mn < 1e-4:
                continue
            m /= mn
            m_scores = {k: float(np.sum(m * tm)) for k, tm in self._face_mouth_temps.items()}
            best_k = max(m_scores, key=m_scores.get)
            detections.append((best_k, float(x + bw * 0.5), float(area)))

        return detections

    def detect_all(self, bgr: np.ndarray) -> List[Tuple[str, float, float]]:
        """Run both CognitiveTarget and Victim detectors on a 64x64 BGR frame."""
        results = self.detect_cognitive_targets(bgr)
        results.extend(self.detect_victims(bgr))
        return results


# ==============================================================================
# LIDAR OCCUPANCY & EREBUS 4x4 MAP BUILDER
# ==============================================================================
class LidarMapper:
    """Builds a live LiDAR occupancy grid & exact Erebus 4x4-per-tile map matrix."""

    def __init__(self, origin_x: float, origin_z: float):
        # Spawn GPS is center of tile (tx=0, tz=0).
        # Top-left corner of tile (0, 0) is (origin_x - 0.06, origin_z - 0.06).
        self.origin_x = origin_x
        self.origin_z = origin_z

        # Subcell (0.03 m) hit/free counters; wall lines lie on sr % 4 == 0 or sc % 4 == 0
        self.sub_hits: Dict[Tuple[int, int], int] = defaultdict(int)
        self.sub_free: Dict[Tuple[int, int], int] = defaultdict(int)

        # Tile-level data
        self.tile_type: Dict[Tuple[int, int], str] = {(0, 0): "5"}
        self.visited: Set[Tuple[int, int]] = {(0, 0)}
        self.known_tiles: Set[Tuple[int, int]] = {(0, 0)}
        self.obstacle_tiles: Set[Tuple[int, int]] = set()
        self.blocked_edges: Set[Tuple[int, int, int, int]] = set()

        # Detected wall tokens: list of (vx, vz, label, wall_row, wall_col)
        self.wall_tokens: Dict[Tuple[int, int], str] = {}

    def world_to_tile(self, wx: float, wz: float) -> Tuple[int, int]:
        dx = (wx - self.origin_x) + 0.06
        dz = (wz - self.origin_z) + 0.06
        return int(math.floor(dx / TILE_SIZE)), int(math.floor(dz / TILE_SIZE))

    def tile_to_world_center(self, tx: int, tz: int) -> Tuple[float, float]:
        return self.origin_x + tx * TILE_SIZE, self.origin_z + tz * TILE_SIZE

    def world_to_subcell(self, wx: float, wz: float) -> Tuple[int, int]:
        """Return (row, col) on the 0.03 m Erebus grid (tile (0,0) spans rows 0..4, cols 0..4)."""
        dx = (wx - self.origin_x) + 0.06
        dz = (wz - self.origin_z) + 0.06
        return int(round(dz / SUB_SIZE)), int(round(dx / SUB_SIZE))

    def update_from_lidar(
        self,
        rx: float,
        rz: float,
        yaw: float,
        ranges: List[float],
        fov: float,
    ) -> None:
        """Integrate a single 360-deg horizontal LiDAR scan into the occupancy grid."""
        n = len(ranges)
        if n < 16:
            return

        # Subsample every 2nd ray (256 rays/scan -> fast & dense)
        for i in range(0, n, 2):
            r = ranges[i]
            if not math.isfinite(r) or r < 0.025:
                continue

            # Webots Lidar: ray 0 is at +fov/2 (back), sweeping clockwise to -fov/2
            theta = (fov * 0.5) - (i / float(n - 1)) * fov
            ang = yaw + theta
            dx_dir = -math.sin(ang)
            dz_dir = -math.cos(ang)

            # Trace free space up to min(r - 0.02, 0.36)
            max_free = min(r - 0.022, 0.36)
            d = 0.03
            while d < max_free:
                fx = rx + d * dx_dir
                fz = rz + d * dz_dir
                sr, sc = self.world_to_subcell(fx, fz)
                self.sub_free[(sr, sc)] += 1
                # Discover reachable neighbor tiles seen in free space
                if d <= 0.24:
                    ftx, ftz = self.world_to_tile(fx, fz)
                    self.known_tiles.add((ftx, ftz))
                d += 0.025

            # Record hit only within reliable range (<= 0.42 m keeps angular error < 4 mm)
            if r <= 0.42:
                hx = rx + r * dx_dir
                hz = rz + r * dz_dir
                sr, sc = self.world_to_subcell(hx, hz)
                self.sub_hits[(sr, sc)] += 1

    def is_subcell_wall(self, sr: int, sc: int) -> bool:
        hits = self.sub_hits.get((sr, sc), 0)
        if hits < 3:
            return False
        free = self.sub_free.get((sr, sc), 0)
        return hits >= max(3, int(free * 0.35))

    def is_edge_blocked(self, tx: int, tz: int, ntx: int, ntz: int) -> bool:
        """Check if moving from tile (tx, tz) to adjacent tile (ntx, ntz) is blocked by a wall or obstacle."""
        if (tx, tz) == (ntx, ntz):
            return False
        if (tx, tz, ntx, ntz) in self.blocked_edges:
            return True
        if self.tile_type.get((ntx, ntz)) == "2":
            return True
        if (ntx, ntz) in self.obstacle_tiles:
            return True

        # Check the shared tile edge subcells AND interior half-wall subcells
        r0, c0 = tz * 4, tx * 4
        dx, dz = ntx - tx, ntz - tz
        if dz == -1:    # North edge: row r0, cols c0+1..c0+3
            wall_cells = [(r0, c0 + 1), (r0, c0 + 2), (r0, c0 + 3)]
        elif dz == 1:   # South edge: row r0+4, cols c0+1..c0+3
            wall_cells = [(r0 + 4, c0 + 1), (r0 + 4, c0 + 2), (r0 + 4, c0 + 3)]
        elif dx == -1:  # West edge: col c0, rows r0+1..r0+3
            wall_cells = [(r0 + 1, c0), (r0 + 2, c0), (r0 + 3, c0)]
        elif dx == 1:   # East edge: col c0+4, rows r0+1..r0+3
            wall_cells = [(r0 + 1, c0 + 4), (r0 + 2, c0 + 4), (r0 + 3, c0 + 4)]
        else:
            return True

        blocked_cnt = sum(1 for sr, sc in wall_cells if self.is_subcell_wall(sr, sc))
        return blocked_cnt >= 2

    def update_obstacle_tiles(self) -> None:
        """Detect tiles whose interior (non-border) has strong LiDAR obstacle hits."""
        for tx, tz in list(self.known_tiles):
            if (tx, tz) == (0, 0) or (tx, tz) in self.visited:
                continue
            r0, c0 = tz * 4, tx * 4
            # Check center subcell (r0+2, c0+2) and diagonal interior cells
            center_hits = self.sub_hits.get((r0 + 2, c0 + 2), 0)
            inner_hits = (
                self.sub_hits.get((r0 + 1, c0 + 1), 0)
                + self.sub_hits.get((r0 + 1, c0 + 3), 0)
                + self.sub_hits.get((r0 + 3, c0 + 1), 0)
                + self.sub_hits.get((r0 + 3, c0 + 3), 0)
            )
            # Only flag as obstacle if strongly hit in interior (not just half-wall)
            if center_hits >= 8 and inner_hits >= 10:
                self.obstacle_tiles.add((tx, tz))

    def record_floor_type(self, tx: int, tz: int, code: str) -> None:
        if (tx, tz) == (0, 0):
            self.tile_type[(0, 0)] = "5"
            return
        if code == "0":
            self.tile_type.setdefault((tx, tz), "0")
            return
        # Holes and special tiles override plain '0'
        prev = self.tile_type.get((tx, tz), "0")
        if prev == "0" or code == "2":
            self.tile_type[(tx, tz)] = code

    def record_token(self, vx: float, vz: float, label: str) -> None:
        """Place a detected victim/target on the nearest wall subcell."""
        sr, sc = self.world_to_subcell(vx, vz)
        # Snap to nearest wall line (sr % 2 == 0 or sc % 2 == 0)
        if (sr % 2 != 0) and (sc % 2 != 0):
            # Snap whichever coordinate is closer to a tile wall line
            dx = ((vx - self.origin_x) + 0.06) / SUB_SIZE
            dz = ((vz - self.origin_z) + 0.06) / SUB_SIZE
            if abs(dx - round(dx / 2.0) * 2.0) < abs(dz - round(dz / 2.0) * 2.0):
                sc = int(round(dx / 2.0) * 2)
            else:
                sr = int(round(dz / 2.0) * 2)
        existing = self.wall_tokens.get((sr, sc))
        if existing is None:
            self.wall_tokens[(sr, sc)] = label
        elif label not in existing and len(existing) < 2:
            self.wall_tokens[(sr, sc)] = existing + label

    def build_erebus_matrix(self) -> np.ndarray:
        """Build the trimmed 4x4-per-tile Erebus map matrix ready for MapScorer."""
        all_tiles = set(self.known_tiles) | set(self.visited) | set(self.tile_type.keys())
        if not all_tiles:
            all_tiles = {(0, 0)}

        min_tx = min(t[0] for t in all_tiles)
        max_tx = max(t[0] for t in all_tiles)
        min_tz = min(t[1] for t in all_tiles)
        max_tz = max(t[1] for t in all_tiles)

        rows = (max_tz - min_tz + 1) * 4 + 1
        cols = (max_tx - min_tx + 1) * 4 + 1
        mat = np.full((rows, cols), "0", dtype="<U2")

        def set_cell(sr: int, sc: int, val: str) -> None:
            r = sr - min_tz * 4
            c = sc - min_tx * 4
            if 0 <= r < rows and 0 <= c < cols:
                mat[r, c] = val

        # 1. Mark tile walls cleanly (matching MapAnswer.py: full 5-subcell edges where confirmed)
        for tx, tz in all_tiles:
            r0, c0 = tz * 4, tx * 4
            # North wall
            if sum(self.is_subcell_wall(r0, c0 + k) for k in (1, 2, 3)) >= 2:
                for k in range(5):
                    set_cell(r0, c0 + k, "1")
            # South wall
            if sum(self.is_subcell_wall(r0 + 4, c0 + k) for k in (1, 2, 3)) >= 2:
                for k in range(5):
                    set_cell(r0 + 4, c0 + k, "1")
            # West wall
            if sum(self.is_subcell_wall(r0 + k, c0) for k in (1, 2, 3)) >= 2:
                for k in range(5):
                    set_cell(r0 + k, c0, "1")
            # East wall
            if sum(self.is_subcell_wall(r0 + k, c0 + 4) for k in (1, 2, 3)) >= 2:
                for k in range(5):
                    set_cell(r0 + k, c0 + 4, "1")

            # Half-tile internal walls (skip inside obstacle tiles so obstacle isn't double-marked as wall)
            if (tx, tz) not in self.obstacle_tiles:
                for k in (1, 3):
                    if self.is_subcell_wall(r0 + 2, c0 + k):
                        for j in (k - 1, k, k + 1):
                            set_cell(r0 + 2, c0 + j, "1")
                    if self.is_subcell_wall(r0 + k, c0 + 2):
                        for j in (k - 1, k, k + 1):
                            set_cell(r0 + j, c0 + 2, "1")

        # 2. Mark floor tile features at the 4 inner corners (MapAnswer.py convention)
        for (tx, tz), code in self.tile_type.items():
            if code == "0":
                continue
            r0, c0 = tz * 4, tx * 4
            for dr in (1, 3):
                for dc in (1, 3):
                    set_cell(r0 + dr, c0 + dc, code)

        # 3. Mark obstacles ('x') at the 4 inner corners
        for tx, tz in self.obstacle_tiles:
            if (tx, tz) == (0, 0):
                continue
            r0, c0 = tz * 4, tx * 4
            for dr in (1, 3):
                for dc in (1, 3):
                    set_cell(r0 + dr, c0 + dc, "x")

        # 4. Ensure start tile (0, 0) ALWAYS has '5' (required by MapScorer._align!)
        for dr in (1, 3):
            for dc in (1, 3):
                set_cell(dr, dc, "5")

        # 5. Overlay detected victim / target symbols onto wall cells
        for (sr, sc), label in self.wall_tokens.items():
            set_cell(sr, sc, label)

        return mat


# ==============================================================================
# MAIN ROBOT CONTROLLER
# ==============================================================================
class ErebusLidarCamController:
    def __init__(self):
        self.robot = Robot()
        self.ts = int(self.robot.getBasicTimeStep())

        # Motors
        self.w_left = self.robot.getDevice("wheel1 motor")
        self.w_right = self.robot.getDevice("wheel2 motor")
        self.w_left.setPosition(float("inf"))
        self.w_right.setPosition(float("inf"))
        self.set_wheels(0.0, 0.0)

        # Crisp sensor sampling tuned for full-speed (6.28 rad/s) + fast GPU simulation
        self.lidar_period = self.ts * 3       # 48 ms (~21 Hz, ~6 mm travel per scan at max speed)
        self.cam_period = self.ts * 3         # 48 ms (~21 Hz, 3-4 frames per token at max speed)
        self.color_period = self.ts * 2       # 32 ms (~31 Hz, ~4 mm travel per check for holes)

        self.lidar = self.robot.getDevice("lidar")
        self.lidar.enable(self.lidar_period)
        self.lidar_fov = self.lidar.getFov()
        self.lidar_layer = self.lidar.getNumberOfLayers() // 2

        self.cameras = []
        for cam_name, cam_yaw, cam_x, cam_z in CAM_CONFIGS:
            cam = self.robot.getDevice(cam_name)
            if cam is not None:
                cam.enable(self.cam_period)
                self.cameras.append((cam_name, cam, cam_yaw, cam_x, cam_z))

        self.gps = self.robot.getDevice("gps")
        self.gps.enable(self.ts)

        self.imu = self.robot.getDevice("inertial_unit")
        self.imu.enable(self.ts)

        self.colour_sensor = self.robot.getDevice("colour_sensor")
        self.colour_sensor.enable(self.color_period)

        self.emitter = self.robot.getDevice("emitter")
        self.receiver = self.robot.getDevice("receiver")
        self.receiver.enable(self.ts)

        self.detector = TokenDetector()
        self.mapper: Optional[LidarMapper] = None

        # State tracking
        self.step_count = 0
        self.last_yaw = 0.0
        self.prev_rx = 0.0
        self.prev_rz = 0.0
        self.stopped_since: Optional[float] = None
        self.reported_tokens: List[Tuple[float, float, str]] = []
        self.candidate_hits: Dict[str, List[Tuple[float, float, int]]] = defaultdict(list)
        # Pre-seen targets spotted cleanly at 0.088..0.165m before driving within scoring range (0.085m)
        self.preseen_tokens: List[Dict] = []

        # Action state machine
        self.state = "EXPLORE"
        self.return_mode = False
        self.state_until = 0.0
        self.pending_report: Optional[Tuple[float, float, str]] = None
        self.report_votes: Dict[str, int] = defaultdict(int)
        self.report_stationary_votes: int = 0
        self.report_positions: List[Tuple[float, float]] = []

        # Navigation path & stuck detection
        self.current_path: List[Tuple[int, int]] = []
        self.target_tile: Optional[Tuple[int, int]] = None
        self.last_progress_time = 0.0
        self.last_progress_pos: Tuple[float, float] = (0.0, 0.0)
        self.replan_cooldown = 0

        # Game info from supervisor ('G')
        self.score = 0.0
        self.sim_time_left = 480
        self.real_time_left = 600
        self.battery = 100.0
        self.last_game_info_req = -5.0
        self.recharged_tiles: Set[Tuple[int, int]] = set()
        self.map_submitted = False

    def set_wheels(self, vl: float, vr: float) -> None:
        vl = float(np.clip(vl, -MAX_VEL, MAX_VEL))
        vr = float(np.clip(vr, -MAX_VEL, MAX_VEL))
        self.w_left.setVelocity(vl)
        self.w_right.setVelocity(vr)
        # Share commanded velocities with Erebus battery tracker (optional)
        try:
            self.robot.setCustomData(f"{vl:.3f},{vr:.3f}")
        except Exception:
            pass

    def get_pose(self) -> Tuple[float, float, float]:
        pos = self.gps.getValues()
        yaw = self.imu.getRollPitchYaw()[2]
        return float(pos[0]), float(pos[2]), float(yaw)

    def get_lidar_layer(self) -> List[float]:
        return list(self.lidar.getLayerRangeImage(self.lidar_layer))

    def lidar_dist_at_bearing(self, ranges: List[float], bearing_rad: float, half_win: int = 3) -> float:
        """Median LiDAR distance around robot-relative bearing (+left, 0=front, -right)."""
        n = len(ranges)
        if n == 0:
            return 1.0
        b = wrap_angle(bearing_rad)
        # theta_i = fov/2 - i * fov / (n - 1)  =>  i = (fov/2 - b) / fov * (n - 1)
        idx = int(round(((self.lidar_fov * 0.5) - b) / self.lidar_fov * (n - 1))) % n
        vals = []
        for off in range(-half_win, half_win + 1):
            r = ranges[(idx + off) % n]
            if math.isfinite(r) and r > 0.015:
                vals.append(r)
        return float(np.median(vals)) if vals else 1.0

    def sector_min_dist(self, ranges: List[float], deg_start: float, deg_end: float) -> float:
        """Minimum valid LiDAR distance in a bearing sector (degrees, +left, 0=front, -right)."""
        n = len(ranges)
        if n == 0:
            return 1.0
        vals = []
        step_deg = 2.0
        deg = deg_start
        while deg <= deg_end:
            rad = math.radians(deg)
            idx = int(round(((self.lidar_fov * 0.5) - rad) / self.lidar_fov * (n - 1))) % n
            r = ranges[idx]
            if math.isfinite(r) and r > 0.015:
                vals.append(r)
            deg += step_deg
        return min(vals) if vals else 1.0

    def read_floor_rgb(self) -> Tuple[int, int, int]:
        img = self.colour_sensor.getImage()
        if img is None:
            return (240, 240, 240)
        return int(img[2]), int(img[1]), int(img[0])

    def poll_receiver(self) -> None:
        while self.receiver.getQueueLength() > 0:
            data = self.receiver.getBytes()
            self.receiver.nextPacket()
            if len(data) == 1:
                ch = struct.unpack("c", data)[0].decode("utf-8", errors="ignore")
                if ch == "L":
                    print("[NAV] Supervisor relocation detected — replanning from current tile.")
                    self.current_path.clear()
                    self.target_tile = None
                    self.state = "EXPLORE"
            elif len(data) == 20:
                code, score, t_sim, t_real, batt = struct.unpack("c f i i f", data)
                if code == b"G":
                    self.score = score
                    self.sim_time_left = t_sim
                    self.real_time_left = t_real
                    self.battery = batt

    def request_game_info(self, now: float) -> None:
        if now - self.last_game_info_req >= 3.0:
            self.emitter.send(struct.pack("c", b"G"))
            self.last_game_info_req = now

    def already_reported(self, vx: float, vz: float) -> bool:
        for rx, rz, _ in self.reported_tokens:
            if math.hypot(vx - rx, vz - rz) < 0.075:
                return True
        return False

    def intersect_camera_ray_with_lidar(
        self, ranges: List[float], cam_x: float, cam_z: float, ray_bearing: float
    ) -> Optional[Tuple[float, float, float, float]]:
        """Intersect a camera ray starting at robot-local (cam_x, cam_z) along robot-local bearing
        ray_bearing (+left, 0=front, -right) with the 360-deg LiDAR scan.
        Returns (tx_loc, tz_loc, d_cam, d_robot) in robot-local NUE frame, or None."""
        n = len(ranges)
        if n < 16:
            return None
        ux = -math.sin(ray_bearing)
        uz = -math.cos(ray_bearing)
        t_hits: List[float] = []
        for i in range(0, n, 2):
            r = ranges[i]
            if not math.isfinite(r) or r < 0.020 or r > 0.30:
                continue
            theta = (self.lidar_fov * 0.5) - (i / float(n - 1)) * self.lidar_fov
            lx = -r * math.sin(theta)
            lz = -r * math.cos(theta)
            dx = lx - cam_x
            dz = lz - cam_z
            t = dx * ux + dz * uz
            if t < 0.015 or t > 0.22:
                continue
            perp = abs(dx * (-uz) + dz * ux)
            if perp <= max(0.006, t * 0.075):
                t_hits.append(t)
        if not t_hits:
            return None
        t_med = float(np.median(t_hits))
        tx_loc = cam_x + t_med * ux
        tz_loc = cam_z + t_med * uz
        d_robot = math.hypot(tx_loc, tz_loc)
        return tx_loc, tz_loc, t_med, d_robot

    def scan_cameras_for_tokens(
        self, rx: float, rz: float, yaw: float, ranges: List[float], stationary: bool = False
    ) -> Optional[Tuple[float, float, str, int]]:
        """Run CV on pure left & right cameras and fuse with exact LiDAR ray intersection.
        Returns (vx, vz, label, initial_votes) when within Erebus 0.09 m scoring radius, or None."""
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        for _cam_name, cam, cam_yaw, cam_x, cam_z in self.cameras:
            raw = cam.getImage()
            if raw is None:
                continue
            w, h = cam.getWidth(), cam.getHeight()
            bgra = np.frombuffer(raw, np.uint8).reshape((h, w, 4))
            bgr = bgra[:, :, :3].copy()

            dets = self.detector.detect_all(bgr)
            for label, u_px, _area in dets:
                # While driving at max speed, trigger in the leading/central band so braking inertia
                # settles the token right in the center of the camera frame:
                #   camera_left (+90): front/leading edge is right (u=64), trailing is left (u=0)
                #   camera_right (-90): front/leading edge is left (u=0), trailing is right (u=64)
                if not stationary:
                    if cam_yaw > 0.0:
                        if u_px < 18.0 or u_px > (w - 8.0):
                            continue
                    else:
                        if u_px < 8.0 or u_px > (w - 18.0):
                            continue

                half_w = w * 0.5
                ang_in_cam = math.atan(((half_w - 0.5 - u_px) / half_w) * math.tan(CAM_FOV * 0.5))
                bearing = wrap_angle(cam_yaw + ang_in_cam)

                hit = self.intersect_camera_ray_with_lidar(ranges, cam_x, cam_z, bearing)
                if hit is None:
                    continue
                tx_loc, tz_loc, d_cam, d_robot = hit
                if d_cam < 0.018 or d_robot > 0.088:
                    continue

                # Robot-local (tx_loc, tz_loc) -> world (vx, vz) in NUE frame
                vx = rx + tx_loc * cy + tz_loc * sy
                vz = rz - tx_loc * sy + tz_loc * cy

                if self.already_reported(vx, vz):
                    continue

                return (vx, vz, label, 1)

        return None

    def plan_path(
        self, start: Tuple[int, int], goals: Set[Tuple[int, int]]
    ) -> List[Tuple[int, int]]:
        """Dijkstra shortest path on the live LiDAR tile grid (avoids holes, obstacles, and penalizes swamps)."""
        if not goals or self.mapper is None:
            return []
        if start in goals:
            return []

        pq: List[Tuple[float, Tuple[int, int]]] = [(0.0, start)]
        dist: Dict[Tuple[int, int], float] = {start: 0.0}
        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}

        while pq:
            cost, cur = heapq.heappop(pq)
            if cost > dist.get(cur, 1e9):
                continue
            if cur in goals:
                # Reconstruct path excluding start
                path = []
                node: Optional[Tuple[int, int]] = cur
                while node is not None and node != start:
                    path.append(node)
                    node = parent[node]
                path.reverse()
                return path

            cx, cz = cur
            for _, ddx, ddz, _ in DIRS:
                nxt = (cx + ddx, cz + ddz)
                if nxt not in self.mapper.known_tiles and nxt not in self.mapper.visited:
                    continue
                if self.mapper.is_edge_blocked(cx, cz, nxt[0], nxt[1]):
                    continue
                t_type = self.mapper.tile_type.get(nxt, "0")
                step_cost = 6.0 if t_type == "3" else 1.0
                ncost = cost + step_cost
                if ncost < dist.get(nxt, 1e9):
                    dist[nxt] = ncost
                    parent[nxt] = cur
                    heapq.heappush(pq, (ncost, nxt))

        return []

    def submit_map_and_exit(self) -> None:
        if self.map_submitted or self.mapper is None:
            return
        self.set_wheels(0.0, 0.0)
        mat = self.mapper.build_erebus_matrix()
        rows, cols = mat.shape
        print(f"[MAP] Submitting Erebus map matrix ({rows}x{cols}), tokens={len(self.reported_tokens)}, tiles={len(self.mapper.visited)}")
        for row in mat:
            print("  " + "".join(str(c) for c in row))

        shape_bytes = struct.pack("2i", rows, cols)
        flat_bytes = ",".join(mat.flatten()).encode("utf-8")
        self.emitter.send(shape_bytes + flat_bytes)
        self.robot.step(self.ts)
        self.emitter.send(struct.pack("c", b"M"))
        self.robot.step(self.ts)
        self.emitter.send(struct.pack("c", b"E"))
        self.map_submitted = True
        print("[EXIT] Map evaluation ('M') and Exit ('E') sent!")

    def drive_toward_point(
        self, rx: float, rz: float, yaw: float, tx_w: float, tz_w: float, ranges: List[float]
    ) -> bool:
        """Steer smoothly toward world point (tx_w, tz_w) with LiDAR collision protection.
        Returns True when within arrival tolerance."""
        dx = tx_w - rx
        dz = tz_w - rz
        dist = math.hypot(dx, dz)
        if dist < 0.025:
            return True

        # Desired yaw: forward vector is (-sin(yaw), -cos(yaw)) => yaw = atan2(-dx, -dz)
        target_yaw = math.atan2(-dx, -dz)
        err = wrap_angle(target_yaw - yaw)

        front_min = self.sector_min_dist(ranges, -22.0, 22.0)
        left_min = self.sector_min_dist(ranges, 55.0, 105.0)
        right_min = self.sector_min_dist(ranges, -105.0, -55.0)

        # Turn in place for large heading errors
        if abs(err) > 0.42:
            spin = float(np.clip(err * 4.5, -TURN_VEL, TURN_VEL))
            if abs(spin) < 1.8:
                spin = math.copysign(1.8, spin)
            # Turning left increases yaw: wheel1 (left) negative, wheel2 (right) positive
            self.set_wheels(-spin, spin)
            return False

        # Emergency obstacle directly ahead
        if front_min < 0.044:
            self.set_wheels(-3.8, -3.8)
            return False

        # Proportional steering + gentle LiDAR wall-centering cushion at full cruise speed
        base_speed = min(CRUISE_VEL, max(3.2, dist * 80.0))
        if front_min < 0.072:
            base_speed *= 0.72

        wall_push = 0.0
        if left_min < 0.048:
            wall_push -= (0.048 - left_min) * 42.0   # push right (decrease yaw)
        if right_min < 0.048:
            wall_push += (0.048 - right_min) * 42.0  # push left (increase yaw)

        steer = float(np.clip(err * 4.6 + wall_push, -3.2, 3.2))
        self.set_wheels(base_speed - steer, base_speed + steer)
        return False

    def run(self) -> None:
        # Warm up sensors long enough for all sampling periods (LiDAR, cameras, colour, GPS, IMU)
        warmup_steps = max(6, self.cam_period // self.ts + 2)
        for _ in range(warmup_steps):
            if self.robot.step(self.ts) == -1:
                return

        x0, z0, yaw0 = self.get_pose()
        self.mapper = LidarMapper(x0, z0)
        self.last_yaw = yaw0
        self.prev_rx, self.prev_rz = x0, z0
        self.last_progress_pos = (x0, z0)
        self.last_progress_time = self.robot.getTime()

        # Quick startup diagnostic
        ranges = self.get_lidar_layer()
        print(
            f"[INIT] Spawn=({x0:.3f},{z0:.3f}) yaw={yaw0:.2f} "
            f"LiDAR(F={self.lidar_dist_at_bearing(ranges, 0):.3f}, "
            f"L={self.lidar_dist_at_bearing(ranges, math.pi/2):.3f}, "
            f"B={self.lidar_dist_at_bearing(ranges, math.pi):.3f}, "
            f"R={self.lidar_dist_at_bearing(ranges, -math.pi/2):.3f})"
        )

        last_status_print = -5.0
        lidar_step_div = max(1, self.lidar_period // self.ts)
        cam_step_div = max(1, self.cam_period // self.ts)
        cached_ranges = ranges

        while self.robot.step(self.ts) != -1:
            self.step_count += 1
            now = self.robot.getTime()
            self.poll_receiver()
            self.request_game_info(now)

            if self.map_submitted:
                self.set_wheels(0.0, 0.0)
                continue

            rx, rz, yaw = self.get_pose()
            dyaw = abs(wrap_angle(yaw - self.last_yaw))
            step_disp = math.hypot(rx - self.prev_rx, rz - self.prev_rz)
            self.last_yaw = yaw
            self.prev_rx, self.prev_rz = rx, rz

            new_lidar = (self.step_count % lidar_step_div == 0)
            if new_lidar:
                cached_ranges = self.get_lidar_layer()
            ranges = cached_ranges
            cur_tile = self.mapper.world_to_tile(rx, rz)

            # Periodic live status log for monitoring
            if now - last_status_print >= 4.0:
                last_status_print = now
                print(
                    f"[STATUS t={now:5.1f}s] tile={cur_tile} pos=({rx:.3f},{rz:.3f}) "
                    f"visited={len(self.mapper.visited)}/{len(self.mapper.known_tiles)} "
                    f"tokens={len(self.reported_tokens)} score={self.score:.1f} batt={self.battery:.1f}% state={self.state}"
                )

            # Mark tile visited once reasonably inside it
            tcx, tcz = self.mapper.tile_to_world_center(*cur_tile)
            if math.hypot(rx - tcx, rz - tcz) < 0.045:
                self.mapper.visited.add(cur_tile)
                self.mapper.known_tiles.add(cur_tile)

            # 1. Update LiDAR occupancy map on fresh scans when not spinning rapidly
            if new_lidar and dyaw < 0.06:
                self.mapper.update_from_lidar(rx, rz, yaw, ranges, self.lidar_fov)
                if self.step_count % (lidar_step_div * 5) == 0:
                    self.mapper.update_obstacle_tiles()

            # 2. Floor colour sensor check (mounted at front bumper for early black-hole detection)
            r_col, g_col, b_col = self.read_floor_rgb()
            floor_code = classify_floor_rgb(r_col, g_col, b_col)
            fx = rx - COLOUR_SENSOR_OFFSET * math.sin(yaw)
            fz = rz - COLOUR_SENSOR_OFFSET * math.cos(yaw)
            sensor_tile = self.mapper.world_to_tile(fx, fz)

            if floor_code == "2":
                # EMERGENCY HOLE AVOIDANCE!
                # Never mark the tile the robot is safely standing on; project ahead into the actual hole tile.
                hole_tile = sensor_tile
                if hole_tile == cur_tile:
                    hx = rx - 0.065 * math.sin(yaw)
                    hz = rz - 0.065 * math.cos(yaw)
                    hole_tile = self.mapper.world_to_tile(hx, hz)
                self.mapper.record_floor_type(hole_tile[0], hole_tile[1], "2")
                if self.state != "BACKUP_HOLE":
                    print(f"[HOLE] Black hole detected at tile {hole_tile}! Backing up.")
                    self.state = "BACKUP_HOLE"
                    self.state_until = now + 0.24
                    self.current_path.clear()
                    self.target_tile = None
            elif floor_code != "0":
                # Record non-hole floor markers only when sensor point is well inside tile (avoids border bleed)
                stcx, stcz = self.mapper.tile_to_world_center(*sensor_tile)
                if math.hypot(fx - stcx, fz - stcz) < 0.036:
                    self.mapper.record_floor_type(sensor_tile[0], sensor_tile[1], floor_code)

            # Recharge on cyan contact tile once robot CENTER is squarely inside the tile
            if (
                self.mapper.tile_type.get(cur_tile) == "k"
                and self.battery < 45.0
                and cur_tile not in self.recharged_tiles
                and math.hypot(rx - tcx, rz - tcz) < 0.030
                and self.state == "EXPLORE"
            ):
                print(f"[BATTERY] Recharging on contact tile {cur_tile} (battery={self.battery:.1f}%)...")
                self.recharged_tiles.add(cur_tile)
                self.state = "RECHARGE"
                self.state_until = now + 10.8

            # 3. Handle active special states
            if self.state == "BACKUP_HOLE":
                self.set_wheels(-6.28, -6.28)
                if now >= self.state_until:
                    self.set_wheels(0.0, 0.0)
                    self.state = "RETURN_HOME" if self.return_mode else "EXPLORE"
                    self.last_progress_time = now
                continue

            if self.state == "BACKUP_STUCK":
                self.set_wheels(-4.5, -2.5)
                if now >= self.state_until:
                    self.set_wheels(0.0, 0.0)
                    self.state = "RETURN_HOME" if self.return_mode else "EXPLORE"
                    self.last_progress_time = now
                continue

            if self.state == "RECHARGE":
                self.set_wheels(0.0, 0.0)
                if now >= self.state_until or self.battery >= 99.0:
                    print(f"[BATTERY] Recharge complete (battery={self.battery:.1f}%).")
                    self.state = "RETURN_HOME" if self.return_mode else "EXPLORE"
                    self.last_progress_time = now
                continue

            if self.state == "REPORT_TOKEN":
                # Hold completely still >= 1.12s AFTER coming to a full halt (satisfies Erebus >=1.0s stop rule
                # even when braking from full 6.28 rad/s speed!) and verify on stationary frames.
                self.set_wheels(0.0, 0.0)
                if step_disp < 0.0005 and dyaw < 0.005:
                    if self.stopped_since is None:
                        self.stopped_since = now
                else:
                    self.stopped_since = None

                if self.step_count % cam_step_div == 0:
                    verify = self.scan_cameras_for_tokens(rx, rz, yaw, ranges, stationary=True)
                    if verify is not None and self.pending_report is not None:
                        vx, vz, lbl, _ = verify
                        if math.hypot(vx - self.pending_report[0], vz - self.pending_report[1]) < 0.055:
                            self.report_votes[lbl] += 1
                            self.report_stationary_votes += 1
                            self.report_positions.append((vx, vz))

                stop_done = (
                    (self.stopped_since is not None and (now - self.stopped_since) >= 1.12)
                    or (now >= self.state_until)
                )
                if stop_done:
                    if self.report_stationary_votes >= 2 and self.report_positions:
                        best_lbl = max(self.report_votes, key=self.report_votes.get)
                        avg_x = sum(p[0] for p in self.report_positions) / len(self.report_positions)
                        avg_z = sum(p[1] for p in self.report_positions) / len(self.report_positions)
                        if not self.already_reported(avg_x, avg_z):
                            pkt = struct.pack(
                                "i i c",
                                int(round(avg_x * 100.0)),
                                int(round(avg_z * 100.0)),
                                best_lbl.encode("utf-8"),
                            )
                            self.emitter.send(pkt)
                            self.reported_tokens.append((avg_x, avg_z, best_lbl))
                            self.mapper.record_token(avg_x, avg_z, best_lbl)
                            print(
                                f"[REPORT] Sent token '{best_lbl}' at ({avg_x:.3f}, {avg_z:.3f}) "
                                f"votes={dict(self.report_votes)} | total={len(self.reported_tokens)}"
                            )
                    else:
                        print(f"[VISION] Unconfirmed transient candidate discarded ({dict(self.report_votes)})")
                    self.pending_report = None
                    self.report_votes.clear()
                    self.report_stationary_votes = 0
                    self.report_positions.clear()
                    self.stopped_since = None
                    self.state = "RETURN_HOME" if self.return_mode else "EXPLORE"
                    self.last_progress_time = now
                continue

            # 4. Run Left & Right camera token detection on each new camera frame
            if (self.step_count % cam_step_div == 0) and dyaw < 0.08:
                found = self.scan_cameras_for_tokens(rx, rz, yaw, ranges, stationary=False)
                if found is not None:
                    vx, vz, lbl, init_v = found
                    self.pending_report = (vx, vz, lbl)
                    self.report_votes.clear()
                    self.report_stationary_votes = 0
                    self.report_positions.clear()
                    self.stopped_since = None
                    self.report_votes[lbl] = init_v
                    self.report_positions.append((vx, vz))
                    self.state = "REPORT_TOKEN"
                    self.state_until = now + 1.55
                    self.set_wheels(0.0, 0.0)
                    print(f"[VISION] Candidate '{lbl}' at ({vx:.3f}, {vz:.3f}) — stopping to verify & score...")
                    continue

            # 5. Check emergency time/battery return & map submission triggers
            if self.sim_time_left <= 12 or self.real_time_left <= 15 or self.battery <= 6.0:
                print("[SAFETY] Low time/battery — submitting map immediately!")
                self.submit_map_and_exit()
                continue

            should_return = (
                self.return_mode
                or self.sim_time_left <= 55
                or self.real_time_left <= 65
                or self.battery <= 20.0
            )
            if should_return and not self.return_mode:
                print(
                    f"[RETURN] Returning to Start Tile (0,0) "
                    f"(sim_left={self.sim_time_left}s, batt={self.battery:.1f}%)"
                )
                self.return_mode = True
                self.state = "RETURN_HOME"
                self.current_path.clear()
                self.target_tile = None

            if self.return_mode and cur_tile == (0, 0) and math.hypot(rx - x0, rz - z0) < 0.04:
                self.submit_map_and_exit()
                continue

            # 6. Stuck detection (prevent hitting 20s Lack of Progress; ignore active turns)
            if math.hypot(rx - self.last_progress_pos[0], rz - self.last_progress_pos[1]) > 0.025 or dyaw > 0.02:
                self.last_progress_pos = (rx, rz)
                self.last_progress_time = now
            elif now - self.last_progress_time > 5.5:
                print(f"[NAV] Stuck near tile {cur_tile} -> target {self.target_tile}; backing up.")
                if (
                    self.target_tile is not None
                    and self.target_tile != (0, 0)
                    and abs(cur_tile[0] - self.target_tile[0]) + abs(cur_tile[1] - self.target_tile[1]) == 1
                ):
                    self.mapper.blocked_edges.add((cur_tile[0], cur_tile[1], self.target_tile[0], self.target_tile[1]))
                self.current_path.clear()
                self.target_tile = None
                self.last_progress_time = now
                self.state = "BACKUP_STUCK"
                self.state_until = now + 0.28
                continue

            # 7. Frontier planning / path following
            # Discover immediate open neighbors around current tile directly from LiDAR
            for _, ddx, ddz, dir_yaw in DIRS:
                nxt = (cur_tile[0] + ddx, cur_tile[1] + ddz)
                rel_b = wrap_angle(dir_yaw - yaw)
                d_dir = self.lidar_dist_at_bearing(ranges, rel_b, half_win=4)
                if d_dir > 0.095:
                    self.mapper.known_tiles.add(nxt)

            if self.replan_cooldown > 0:
                self.replan_cooldown -= 1

            # Drop path ONLY if target_tile is an adjacent tile whose shared wall just became blocked
            if (
                self.target_tile is not None
                and self.target_tile != cur_tile
                and abs(cur_tile[0] - self.target_tile[0]) + abs(cur_tile[1] - self.target_tile[1]) == 1
                and self.mapper.is_edge_blocked(
                    cur_tile[0], cur_tile[1], self.target_tile[0], self.target_tile[1]
                )
            ):
                self.current_path.clear()
                self.target_tile = None

            if not self.target_tile:
                if not self.current_path:
                    if self.return_mode:
                        self.current_path = self.plan_path(cur_tile, {(0, 0)})
                        if not self.current_path and cur_tile != (0, 0):
                            # Clear soft stuck blocks and retry path home before giving up
                            if self.mapper.blocked_edges:
                                self.mapper.blocked_edges.clear()
                                self.current_path = self.plan_path(cur_tile, {(0, 0)})
                            if not self.current_path:
                                print("[RETURN] No path home found — submitting map now!")
                                self.submit_map_and_exit()
                                continue
                    else:
                        frontiers = {
                            t for t in self.mapper.known_tiles
                            if t not in self.mapper.visited
                            and t not in self.mapper.obstacle_tiles
                            and self.mapper.tile_type.get(t) != "2"
                        }
                        self.current_path = self.plan_path(cur_tile, frontiers)
                        if not self.current_path:
                            if len(self.mapper.visited) >= 4:
                                print(f"[NAV] Exploration complete ({len(self.mapper.visited)} tiles)! Returning to start.")
                                self.return_mode = True
                                self.state = "RETURN_HOME"
                                self.current_path = self.plan_path(cur_tile, {(0, 0)})
                            else:
                                # Spin slowly to scan surroundings if very early
                                self.set_wheels(-1.8, 1.8)
                                continue

                if self.current_path:
                    self.target_tile = self.current_path.pop(0)

            if self.target_tile is not None:
                wx_t, wz_t = self.mapper.tile_to_world_center(*self.target_tile)
                arrived = self.drive_toward_point(rx, rz, yaw, wx_t, wz_t, ranges)
                if arrived:
                    self.mapper.visited.add(self.target_tile)
                    self.target_tile = None


if __name__ == "__main__":
    controller = ErebusLidarCamController()
    controller.run()
