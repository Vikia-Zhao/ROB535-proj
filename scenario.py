import random
import time
import carla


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
    client = carla.Client("localhost", 2000)
    client.set_timeout(20.0)

    world = client.get_world()
    orig_settings = world.get_settings()

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)

    spawned = []
    controller = None
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05  # 20 Hz
        world.apply_settings(settings)

        carla_map = world.get_map()
        bp_lib = world.get_blueprint_library()

        road_wp = find_straight_waypoint(carla_map)
        if road_wp is None:
            raise RuntimeError("Could not find a waypoint on the current map.")

        veh_bps = list(bp_lib.filter("vehicle.*"))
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

        spectator = world.get_spectator()
        world.tick()

        if controller is not None and ped_spawn_loc is not None:
            controller.start()
            # Walk across the road width toward the opposite side
            end_ped_loc = base_tf.location - right_vec * (half_lane * 2.2) + carla.Location(z=ped_spawn_loc.z)
            controller.go_to_location(end_ped_loc)
            controller.set_max_speed(1.5)

        num_steps = 600
        for step in range(num_steps):
            world.tick()

            ego_tf = ego.get_transform()
            ego_loc = ego_tf.location
            ego_spd = ego.get_velocity().length()

            fwd = ego_tf.get_forward_vector()
            cam_loc = ego_loc - fwd * 13.0 + carla.Location(z=6.5)
            cam_rot = carla.Rotation(pitch=-20.0, yaw=ego_tf.rotation.yaw, roll=0.0)
            spectator.set_transform(carla.Transform(cam_loc, cam_rot))

            world.debug.draw_point(ego_loc + carla.Location(z=2.2), size=0.18, life_time=0.15)
            for actor in spawned:
                if actor is not None and actor.is_alive and actor.id != ego.id:
                    if "vehicle" in actor.type_id:
                        a_loc = actor.get_transform().location
                        world.debug.draw_point(a_loc + carla.Location(z=2.2), size=0.15, life_time=0.15)

            ped_dist = -1.0
            if ped is not None and ped.is_alive:
                ped_loc = ped.get_transform().location
                ped_dist = ego_loc.distance(ped_loc)
                world.debug.draw_line(
                    ped_loc,
                    ped_loc + carla.Location(z=3.0),
                    thickness=0.12,
                    color=carla.Color(255, 255, 0),
                    life_time=0.15,
                )

            if step % 20 == 0:
                print(
                    f"step={step:03d} ego_speed={ego_spd:.2f}m/s "
                    f"ped_dist={ped_dist:.2f}m"
                )

    finally:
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