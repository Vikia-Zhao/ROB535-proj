"""Road selection and the road-frame <-> CARLA world transform.

Road frame (see config.py): origin on the centre line between the ego lane and the oncoming
lane at the ego start, +x along the ego lane direction, +y to the LEFT, angles counter-clockwise
(right-handed, seen from above). CARLA is left-handed (+y to the RIGHT, yaw clockwise), so with
``a = yaw_deg`` (CARLA yaw of the road +x axis):

    world_xy = origin_xy + x * (cos a, sin a) + y * (sin a, -cos a)
    carla_yaw = a - degrees(theta)          theta = road-frame heading (CCW)

The chosen road is cached in ``data/road.json`` so that every episode uses the same stretch.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROAD_JSON = PROJECT_ROOT / "data" / "road.json"

MAP_SEARCH_ORDER = ("Town10HD_Opt", "Town15", "Town12")
STRAIGHT_BEHIND = 40.0  # straight road required behind the ego start (m)
STRAIGHT_AHEAD = 200.0  # ... and ahead of it (m)
GRID_X_STEP = 2.0
GRID_YS = np.arange(-10.0, 10.01, 1.0)


def _wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def _adiff(a, b):
    return abs(_wrap_deg(a - b))


# ---------------------------------------------------------------------------------------
# Road frame
# ---------------------------------------------------------------------------------------


@dataclass
class RoadFrame:
    map_name: str
    origin: np.ndarray  # (3,) world xyz of the road-frame origin (on the centre line)
    yaw_deg: float  # CARLA yaw of +x
    lane_width: float  # measured ego-lane width
    info: dict  # everything stored in road.json
    grid_x0: float = 0.0
    grid_z: np.ndarray | None = None  # (nx, ny) ground z on GRID_X_STEP x GRID_YS

    # -- transforms -------------------------------------------------------------------
    @property
    def _cs(self):
        a = math.radians(self.yaw_deg)
        return math.cos(a), math.sin(a)

    def to_world_xy(self, x, y):
        c, s = self._cs
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return self.origin[0] + x * c + y * s, self.origin[1] + x * s - y * c

    def to_road_xy(self, X, Y):
        c, s = self._cs
        dx = np.asarray(X, dtype=float) - self.origin[0]
        dy = np.asarray(Y, dtype=float) - self.origin[1]
        return dx * c + dy * s, dx * s - dy * c

    def to_world_yaw_deg(self, theta):
        return self.yaw_deg - np.degrees(theta)

    def to_road_yaw(self, yaw_deg):
        return np.radians(_wrap_deg(self.yaw_deg - np.asarray(yaw_deg, dtype=float)))

    # -- terrain ----------------------------------------------------------------------
    def ground_z(self, x, y):
        """Bilinear ground height (m) at road-frame (x, y); clamped outside the grid."""
        g = self.grid_z
        fx = np.clip((np.asarray(x, dtype=float) - self.grid_x0) / GRID_X_STEP, 0, g.shape[0] - 1.001)
        fy = np.clip((np.asarray(y, dtype=float) - GRID_YS[0]) / (GRID_YS[1] - GRID_YS[0]), 0,
                     g.shape[1] - 1.001)
        i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
        u, v = fx - i, fy - j
        return ((1 - u) * (1 - v) * g[i, j] + u * (1 - v) * g[i + 1, j] + (1 - u) * v * g[i, j + 1]
                + u * v * g[i + 1, j + 1])

    def slope(self, x, y=-1.75, h=2.0):
        return (self.ground_z(x + h, y) - self.ground_z(x - h, y)) / (2 * h)

    def carla_transform(self, carla, x, y, theta, z_off=0.0, pitch=True):
        """carla.Transform for a road-frame pose (origin of the actor `z_off` above ground)."""
        X, Y = self.to_world_xy(x, y)
        z = float(self.ground_z(x, y)) + z_off
        p = 0.0
        if pitch:
            p = math.degrees(math.atan(float(self.slope(x, y)))) * math.cos(float(theta))
        return carla.Transform(
            carla.Location(float(X), float(Y), z),
            carla.Rotation(pitch=p, yaw=float(self.to_world_yaw_deg(theta)), roll=0.0),
        )

    def describe(self):
        d = dict(self.info)
        d.pop("ground_z", None)
        return d


def road_from_dict(d) -> RoadFrame:
    frame = RoadFrame(
        map_name=d["map"], origin=np.array(d["origin"], float), yaw_deg=float(d["yaw_deg"]),
        lane_width=float(d["lane_width_ego"]), info=d, grid_x0=float(d["ground_z"]["x0"]),
    )
    frame.grid_z = np.array(d["ground_z"]["z"], float)
    return frame


def load_road(path=ROAD_JSON):
    path = Path(path)
    if not path.exists():
        return None
    return road_from_dict(json.loads(path.read_text()))


# ---------------------------------------------------------------------------------------
# Road search
# ---------------------------------------------------------------------------------------


def _chain(w, n=5):
    out, w = [], w.get_right_lane()
    while w is not None and len(out) < n:
        out.append((str(w.lane_type).replace("LaneType.", ""), float(w.lane_width)))
        w = w.get_right_lane()
    return out


def _edge_profile(chain, first_width):
    """(inner, outer) distance from the lane edge to the first sidewalk lane, or None."""
    d = 0.0
    for kind, width in chain:
        if kind == "Sidewalk":
            return d, d + width
        if kind in ("Driving", "Biking", "Bidirectional"):
            return None
        d += width
    return None


def _straight_ok(carla, w, yaw0, p0, right, tol_lat=0.5, tol_yaw=3.0):
    if w.is_junction or w.lane_type != carla.LaneType.Driving:
        return False
    if _adiff(w.transform.rotation.yaw, yaw0) > tol_yaw:
        return False
    left = w.get_left_lane()
    if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * w.lane_id > 0:
        return False
    d = w.transform.location - p0
    return abs(d.x * right.x + d.y * right.y) <= tol_lat


def _window_ok(carla, wp, behind, ahead, step=5.0):
    yaw0, p0, right = wp.transform.rotation.yaw, wp.transform.location, wp.transform.get_right_vector()
    n_b, n_a = int(behind // step), int(ahead // step)
    for s in [i * step for i in range(-n_b, n_a + 1)]:
        if s == 0:
            continue
        nxt = wp.next(s) if s > 0 else wp.previous(-s)
        if len(nxt) != 1 or not _straight_ok(carla, nxt[0], yaw0, p0, right):
            return False
    return True


def search_road(carla, world_map, config, behind=STRAIGHT_BEHIND, ahead=STRAIGHT_AHEAD):
    """All start waypoints (ego lane) with a straight two-way stretch, best first."""
    out = []
    for wp in world_map.generate_waypoints(10.0):
        if wp.is_junction or wp.lane_type != carla.LaneType.Driving:
            continue
        left = wp.get_left_lane()
        if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id > 0:
            continue
        if not _window_ok(carla, wp, behind, ahead):
            continue
        cr, cl = _chain(wp), _chain(left)
        ego_side, onc_side = _edge_profile(cr, wp.lane_width), _edge_profile(cl, left.lane_width)
        n_lane_each = 2 if (cr and cr[0][0] == "Driving") or (cl and cl[0][0] == "Driving") else 1
        slopes = []
        prev = wp.transform.location.z
        for s in np.arange(5.0, ahead + 1e-6, 5.0):
            z = wp.next(float(s))[0].transform.location.z
            slopes.append(abs(z - prev) / 5.0)
            prev = z
        score = (
            (0.0 if ego_side and onc_side else 100.0)
            + 10.0 * abs(wp.lane_width - config.lane_width)
            + 10.0 * abs(left.lane_width - config.lane_width)
            + (0.0 if n_lane_each == 1 else 50.0)
            + 20.0 * max(slopes)
        )
        out.append((score, wp, left, cr, cl, ego_side, onc_side, max(slopes)))
    out.sort(key=lambda r: r[0])
    return out


def _build_road_dict(carla, world, world_map, config, cand):
    score, wp, left, cr, cl, ego_side, onc_side, max_slope = cand
    lw, lwl = float(wp.lane_width), float(left.lane_width)
    tf = wp.transform
    fwd, lft = tf.get_forward_vector(), tf.get_right_vector()
    lft = carla.Vector3D(-lft.x, -lft.y, 0.0)  # left unit vector
    org = carla.Location(tf.location.x + lft.x * lw / 2, tf.location.y + lft.y * lw / 2, tf.location.z)
    yaw = float(tf.rotation.yaw)
    # centre-line z profile along the ego lane (used as ground-truth fallback)
    d = {
        "map": world_map.name.split("/")[-1],
        "start_location": [tf.location.x, tf.location.y, tf.location.z],
        "origin": [org.x, org.y, org.z],
        "yaw_deg": yaw,
        "road_id": wp.road_id, "lane_id": wp.lane_id,
        "lane_width_ego": lw, "lane_width_oncoming": lwl,
        "ego_right_chain": cr, "oncoming_right_chain": cl,
        "ego_side_sidewalk_y": None, "oncoming_side_sidewalk_y": None,
        "straight_behind_m": STRAIGHT_BEHIND, "straight_ahead_m": STRAIGHT_AHEAD,
        "max_abs_slope": max_slope, "search_score": score,
    }
    if ego_side:
        d["ego_side_sidewalk_y"] = [-(lw + ego_side[0]), -(lw + ego_side[1])]  # inner, outer (y<0)
    if onc_side:
        d["oncoming_side_sidewalk_y"] = [lwl + onc_side[0], lwl + onc_side[1]]
    return d


def build_ground_grid(carla, world, d):
    """Sample the terrain under the stretch (ground_projection) -> d['ground_z']."""
    a = math.radians(d["yaw_deg"])
    c, s = math.cos(a), math.sin(a)
    o = d["origin"]
    xs = np.arange(-STRAIGHT_BEHIND - 20.0, STRAIGHT_AHEAD + 40.0 + 1e-6, GRID_X_STEP)
    prof = []
    start = carla.Location(*d["start_location"])
    wm = world.get_map()
    wp0 = wm.get_waypoint(start)
    z_prof = {}
    for x in xs:
        if x == 0:
            z_prof[x] = start.z
            continue
        n = wp0.next(float(x)) if x > 0 else wp0.previous(float(-x))
        z_prof[x] = n[0].transform.location.z if len(n) == 1 else None
    # fill the z profile where the road ends (outside the validated stretch)
    known = [(x, z) for x, z in z_prof.items() if z is not None]
    kx, kz = zip(*known)
    zr = np.interp(xs, kx, kz)
    grid = np.zeros((len(xs), len(GRID_YS)))
    misses = 0
    for i, x in enumerate(xs):
        for j, y in enumerate(GRID_YS):
            X, Y = o[0] + x * c + y * s, o[1] + x * s - y * c
            hit = world.ground_projection(carla.Location(X, Y, float(zr[i]) + 2.0), 6.0)
            if hit is not None and abs(hit.location.z - zr[i]) < 1.0:
                grid[i, j] = hit.location.z
            else:
                grid[i, j] = zr[i]
                misses += 1
        prof.append(zr[i])
    d["ground_z"] = {"x0": float(xs[0]), "step": GRID_X_STEP, "ys": GRID_YS.tolist(), "z": grid.tolist(),
                     "projection_misses": misses}
    return d


def select_road(carla, client, config, map_names=MAP_SEARCH_ORDER, path=ROAD_JSON, log=print):
    """Search the maps in order, cache the best stretch of the first map that has one."""
    available = {m.split("/")[-1] for m in client.get_available_maps()}
    for name in map_names:
        if name not in available:
            continue
        world = client.get_world()
        if world.get_map().name.split("/")[-1] != name:
            world = client.load_world(name)
        cands = search_road(carla, world.get_map(), config)
        log(f"[road] {name}: {len(cands)} straight two-way candidates")
        if not cands:
            continue
        d = _build_road_dict(carla, world, world.get_map(), config, cands[0])
        build_ground_grid(carla, world, d)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(d))
        return road_from_dict(d)
    raise RuntimeError("no straight two-way road found on any map")
