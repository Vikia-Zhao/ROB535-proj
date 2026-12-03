import random
import time
import carla
import argparse
import queue
import csv
from pathlib import Path

import cv2
import numpy as np


def angle_diff_deg(a, b):
    diff = (a - b + 180.0) % 360.0 - 180.0
    return abs(diff)


def find_straight_waypoint(carla_map, step=2.0, lookahead=28.0, max_yaw_diff=6.0):
    candidates = carla_map.generate_waypoints(step)
    random.shuffle(candidates)
    for wp in candidates:
        nxt_list = wp.next(lookahead)
        if not nxt_list:
            continue
        nxt = nxt_list[0]
        if angle_diff_deg(wp.transform.rotation.yaw, nxt.transform.rotation.yaw) <= max_yaw_diff:
            mid_list = wp.next(lookahead * 0.5)
            if mid_list and angle_diff_deg(wp.transform.rotation.yaw, mid_list[0].transform.rotation.yaw) <= max_yaw_diff:
                return wp
    return candidates[0] if candidates else None


def main():
    parser = argparse.ArgumentParser(description="Record the existing dynamic CARLA scenario.")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs" / "carla_test.mp4")
    args = parser.parse_args()
    fps = 20
    count = round(args.seconds * fps)
    if count < 1:
        parser.error("--seconds must give at least one frame")
    random.seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or args.output.with_suffix(".csv").exists():
        raise FileExistsError("Output already exists; choose another --output path.")
    client = carla.Client("localhost", 2000)
    client.set_timeout(20.0)

    world = client.get_world()
    orig_settings = world.get_settings()

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)

    spawned = []
    controller = None
    camera = None
    writer = None
    images = queue.Queue()
    states = {}
    written = 0
    complete = False
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / fps
        settings.no_rendering_mode = False
        world.apply_settings(settings)

        carla_map = world.get_map()
        bp_lib = world.get_blueprint_library()

        road_wp = find_straight_waypoint(carla_map)
        if road_wp is None:
            raise RuntimeError("Could not find a waypoint on the current map.")

        veh_bps = [bp for bp in bp_lib.filter("vehicle.*")
                   if bp.has_attribute("number_of_wheels")
                   and bp.get_attribute("number_of_wheels").as_int() == 4]
        if not veh_bps:
            raise RuntimeError("No vehicle blueprints found.")

        # 1. Spawn ego vehicle on the straight road
        ego_bp = random.choice(veh_bps)
        if ego_bp.has_attribute("role_name"):
            ego_bp.set_attribute("role_name", "hero")

        ego_tf = carla.Transform(
            road_wp.transform.location + carla.Location(z=0.3),
            road_wp.transform.rotation,
        )
        ego = world.try_spawn_actor(ego_bp, ego_tf)
        if ego is None:
            for sp in carla_map.get_spawn_points():
                ego = world.try_spawn_actor(ego_bp, sp)
                if ego is not None:
                    break
        if ego is None:
            raise RuntimeError("Failed to spawn ego vehicle.")
        spawned.append(ego)
        road_wp = carla_map.get_waypoint(ego.get_location())
        ego.set_autopilot(True, tm.get_port())

        # 2. Spawn nearby vehicles along the straight road
        surrounding_offsets = [14.0, 26.0, -10.0]
        for dist_ahead in surrounding_offsets:
            sample_wps = road_wp.next(dist_ahead) if dist_ahead > 0 else road_wp.previous(abs(dist_ahead))
            if not sample_wps:
                continue
            target_wp = sample_wps[0]
            candidate_wps = [target_wp]
            if target_wp.lane_id != 0:
                left_wp = target_wp.get_left_lane()
                right_wp = target_wp.get_right_lane()
                if left_wp and left_wp.lane_type == carla.LaneType.Driving:
                    candidate_wps.append(left_wp)
                if right_wp and right_wp.lane_type == carla.LaneType.Driving:
                    candidate_wps.append(right_wp)

            for c_wp in candidate_wps:
                npc_bp = random.choice(veh_bps)
                npc_tf = carla.Transform(
                    c_wp.transform.location + carla.Location(z=0.3),
                    c_wp.transform.rotation,
                )
                npc = world.try_spawn_actor(npc_bp, npc_tf)
                if npc is not None:
                    spawned.append(npc)
                    npc.set_autopilot(True, tm.get_port())
                    break

        # 3. Spawn pedestrian right at the road edge ~18m ahead and walk across the road
        cross_wps = road_wp.next(18.0)
        cross_base_wp = cross_wps[0] if cross_wps else road_wp
        base_tf = cross_base_wp.transform
        right_vec = base_tf.get_right_vector()
        half_lane = max(cross_base_wp.lane_width * 0.5, 1.8)

        # Start just inside/at the right edge of the road so the path cuts right across the lane
        candidate_locs = []
        for lat_mult in (0.75, 0.5, 0.95, -0.75, -0.5):
            for z_off in (0.25, 0.55, 0.9):
                loc = base_tf.location + right_vec * (half_lane * lat_mult) + carla.Location(z=z_off)
                candidate_locs.append(loc)

        ped_bps = list(bp_lib.filter("walker.pedestrian.*"))
        random.shuffle(ped_bps)

        ped = None
        ped_spawn_loc = None
        for ped_bp in ped_bps[:8]:
            if ped_bp.has_attribute("is_invincible"):
                ped_bp.set_attribute("is_invincible", "false")
            cross_yaw = base_tf.rotation.yaw - 90.0
            for loc in candidate_locs:
                ped = world.try_spawn_actor(ped_bp, carla.Transform(loc, carla.Rotation(yaw=cross_yaw)))
                if ped is not None:
                    ped_spawn_loc = loc
                    break
            if ped is not None:
                break

        if ped is not None:
            spawned.append(ped)
            ctrl_bp = bp_lib.find("controller.ai.walker")
            controller = world.try_spawn_actor(ctrl_bp, carla.Transform(), attach_to=ped)
            if controller is not None:
                spawned.append(controller)

        print("ped:", ped, "controller:", controller)
        if ped is not None:
            print("ped_spawn_loc:", ped.get_transform().location)

        # Reuse the front-facing RGB configuration from capture_carla_image.py.
        camera_bp = bp_lib.find("sensor.camera.rgb")
        for key, value in {"image_size_x": "640", "image_size_y": "360", "fov": "90", "sensor_tick": "0.0"}.items():
            camera_bp.set_attribute(key, value)
        camera = world.spawn_actor(camera_bp, carla.Transform(carla.Location(x=1.5, z=1.7)), attach_to=ego)
        spawned.append(camera)
        camera.listen(images.put)
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
        if not writer.isOpened():
            raise RuntimeError("Could not open MP4 video writer")

        tracked = [a for a in spawned if a.type_id.startswith(("vehicle.", "walker.pedestrian."))]
        spectator = world.get_spectator()
        world.tick()
        if controller is not None and ped_spawn_loc is not None:
            controller.start()
            end_ped_loc = base_tf.location - right_vec * (half_lane * 2.2) + carla.Location(z=ped_spawn_loc.z)
            controller.go_to_location(end_ped_loc)
            controller.set_max_speed(1.5)

        # GPU camera frames may arrive a few ticks late. Match by frame ID,
        # rather than blocking for a new image before advancing simulation.
        wanted = []
        buffered = {}
        with args.output.with_suffix(".csv").open("w", newline="") as file:
            log = csv.writer(file)
            log.writerow(["video_frame", "sim_frame", "timestamp", "actor_id", "actor_type", "is_ego", "x", "y", "z", "yaw_deg", "vx", "vy", "vz", "extent_x", "extent_y", "bbox_offset_x", "bbox_offset_y"])
            for step in range(count + 40):
                frame = world.tick()
                if step < count:
                    snapshot = world.get_snapshot()
                    if snapshot.frame != frame:
                        raise RuntimeError("World snapshot frame mismatch; stop other ticking clients")
                    wanted.append(frame)
                    rows = []
                    for actor in tracked:
                        state = snapshot.find(actor.id)
                        if state is None:
                            continue
                        tf = state.get_transform()
                        vel = state.get_velocity()
                        box = actor.bounding_box
                        rows.append([step, frame, snapshot.timestamp.elapsed_seconds, actor.id, actor.type_id, int(actor.id == ego.id), tf.location.x, tf.location.y, tf.location.z, tf.rotation.yaw, vel.x, vel.y, vel.z, box.extent.x, box.extent.y, box.location.x, box.location.y])
                    states[frame] = rows
                ego_tf = ego.get_transform()
                spectator.set_transform(carla.Transform(ego_tf.location - ego_tf.get_forward_vector() * 13 + carla.Location(z=6.5), carla.Rotation(pitch=-20, yaw=ego_tf.rotation.yaw)))
                while True:
                    try:
                        image = images.get_nowait()
                    except queue.Empty:
                        break
                    if image.frame in states:
                        buffered[image.frame] = image
                while written < len(wanted) and wanted[written] in buffered:
                    f = wanted[written]
                    image = buffered.pop(f)
                    bgr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(360, 640, 4)[:, :, :3]
                    writer.write(np.ascontiguousarray(bgr))
                    log.writerows(states.pop(f))
                    written += 1
                    if written % fps == 0:
                        print(f"Recorded {written}/{count} frames", flush=True)
                if written == count:
                    break
            if written != count:
                raise RuntimeError(f"Incomplete recording: {written}/{count} matched frames. Use a new output name to retry.")
        complete = True
        print("Video:", args.output.resolve())
        print("Trajectory:", args.output.with_suffix(".csv").resolve())

    finally:
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
        if writer is not None:
            writer.release()
        if not complete:
            print(f"Recording incomplete ({written}/{count} frames); do not use as a complete sample.")
        if controller is not None and controller.is_alive:
            try:
                controller.stop()
            except Exception:
                pass
        for actor in reversed(spawned):
            if actor is not None and actor.is_alive:
                try:
                    actor.destroy()
                except Exception:
                    pass
        tm.set_synchronous_mode(False)
        world.apply_settings(orig_settings)
        time.sleep(0.2)


if __name__ == "__main__":
    main()