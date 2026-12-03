"""Record a controlled two-car CARLA scene (20 Hz, synchronized RGB + states)."""
import argparse
import csv
import math
import queue
import random
from pathlib import Path

import carla
import cv2
import numpy as np

FPS, WIDTH, HEIGHT = 20, 640, 360


def angle_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def road_pairs(world, seed):
    points = list(world.get_map().generate_waypoints(4.0))
    random.Random(seed).shuffle(points)
    for wp in points:
        if wp.is_junction:
            continue
        chain = [wp]
        for _ in range(8):
            nxt = chain[-1].next(5.0)
            if len(nxt) != 1:
                break
            p = nxt[0]
            if (p.is_junction or p.road_id != wp.road_id or p.lane_id != wp.lane_id
                    or angle_diff(p.transform.rotation.yaw, wp.transform.rotation.yaw) > 5
                    or abs(p.transform.rotation.pitch) > 5):
                break
            chain.append(p)
        if len(chain) == 9:
            yield wp, chain[2]  # target starts 10 m ahead on the same lane


def lifted(wp):
    tf = wp.transform
    return carla.Transform(tf.location + carla.Location(z=0.35), tf.rotation)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['stationary', 'moving'], default='moving')
    p.add_argument('--seconds', type=float, default=5.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'outputs' / 'simple_test.mp4')
    args = p.parse_args()
    count = round(args.seconds * FPS)
    if not 1 <= count <= 200:
        p.error('Choose a duration between one frame and 10 seconds.')
    out = args.output.resolve()
    csv_path = out.with_suffix('.csv')
    if out.suffix.lower() != '.mp4' or out.exists() or csv_path.exists():
        p.error('Choose a new .mp4 output path; existing files are not overwritten.')
    out.parent.mkdir(parents=True, exist_ok=True)
    client = carla.Client('localhost', 2000)
    client.set_timeout(30.0)
    world = client.get_world()
    original = world.get_settings()
    actors, camera, writer = [], None, None
    images = queue.Queue()
    written = 0
    complete = False
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1 / FPS
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        library = world.get_blueprint_library()
        for a, b in road_pairs(world, args.seed):
            bp = library.find('vehicle.dodge.charger')
            if bp.has_attribute('role_name'):
                bp.set_attribute('role_name', 'hero')
            ego = world.try_spawn_actor(bp, lifted(a))
            if ego is None:
                continue
            actors.append(ego)
            bp = library.find('vehicle.dodge.charger')
            if bp.has_attribute('role_name'):
                bp.set_attribute('role_name', 'npc')
            if bp.has_attribute('color'):
                bp.set_attribute('color', '255,0,0')
            target = world.try_spawn_actor(bp, lifted(b))
            if target is not None:
                actors.append(target)
                break
            ego.destroy()
            actors.pop()
        else:
            raise RuntimeError('No free straight-road vehicle pair found; try another --seed.')
        print('Ego:', ego.id, 'Target:', target.id, 'Mode:', args.mode, flush=True)
        hold = carla.VehicleControl(brake=1.0, hand_brake=True)
        ego.apply_control(hold)
        target.apply_control(hold)
        for _ in range(20):
            world.tick()
        bp = library.find('sensor.camera.rgb')
        for key, value in {'image_size_x': WIDTH, 'image_size_y': HEIGHT, 'fov': 90, 'sensor_tick': 0}.items():
            bp.set_attribute(key, str(value))
        camera = world.spawn_actor(bp, carla.Transform(carla.Location(x=1.5, z=1.7)), attach_to=ego)
        actors.append(camera)
        camera.listen(images.put)
        tf = ego.get_transform()
        world.get_spectator().set_transform(carla.Transform(tf.location - tf.get_forward_vector()*8 + carla.Location(z=5), carla.Rotation(pitch=-20, yaw=tf.rotation.yaw)))
        for _ in range(12):
            world.tick()
        while not images.empty():
            images.get_nowait()
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (WIDTH, HEIGHT))
        if not writer.isOpened():
            raise RuntimeError('MP4 writer failed.')
        wanted, pending, buffered = [], {}, {}
        with csv_path.open('w', newline='') as f:
            log = csv.writer(f)
            log.writerow(['video_frame','sim_frame','timestamp','actor_id','actor_type','is_ego','x','y','z','yaw_deg','vx','vy','vz','extent_x','extent_y','bbox_offset_x','bbox_offset_y'])
            for step in range(count + 40):
                if args.mode == 'moving':
                    speed = target.get_velocity().length()
                    target.apply_control(carla.VehicleControl(throttle=0.30 if speed < 3.0 else 0.0, brake=0.15 if speed > 3.5 else 0.0))
                frame = world.tick()
                if step < count:
                    snap = world.get_snapshot()
                    if snap.frame != frame:
                        raise RuntimeError('Another client is ticking CARLA.')
                    rows = []
                    for actor in (ego, target):
                        s = snap.find(actor.id)
                        if s is None:
                            raise RuntimeError('Actor missing from snapshot.')
                        t, v, box = s.get_transform(), s.get_velocity(), actor.bounding_box
                        rows.append([step,frame,snap.timestamp.elapsed_seconds,actor.id,actor.type_id,int(actor.id==ego.id),t.location.x,t.location.y,t.location.z,t.rotation.yaw,v.x,v.y,v.z,box.extent.x,box.extent.y,box.location.x,box.location.y])
                    # Approximate geometric visibility: target origin in horizontal camera cone.
                    et, tt = snap.find(ego.id).get_transform(), snap.find(target.id).get_transform()
                    yaw = math.radians(et.rotation.yaw)
                    dx, dy = tt.location.x-et.location.x, tt.location.y-et.location.y
                    forward = dx*math.cos(yaw)+dy*math.sin(yaw)-1.5
                    lateral = -dx*math.sin(yaw)+dy*math.cos(yaw)
                    if forward <= 0 or abs(lateral) >= forward:
                        raise RuntimeError(f'Target outside approximate horizontal FOV at frame {step}.')
                    wanted.append(frame)
                    pending[frame] = rows
                    if step % FPS == 0:
                        print(f'Frame {step}: target forward={forward:.1f} m, lateral={lateral:.1f} m, speed={target.get_velocity().length():.2f} m/s', flush=True)
                while True:
                    try:
                        im = images.get_nowait()
                    except queue.Empty:
                        break
                    if im.frame in pending:
                        buffered[im.frame] = im
                while written < len(wanted) and wanted[written] in buffered:
                    key = wanted[written]
                    im = buffered.pop(key)
                    rgb = np.frombuffer(im.raw_data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)
                    writer.write(np.ascontiguousarray(rgb[:,:,:3]))
                    log.writerows(pending.pop(key))
                    written += 1
                if written == count:
                    break
            if written != count:
                raise RuntimeError(f'Only {written}/{count} synchronized frames recorded.')
        complete = True
    finally:
        if camera is not None:
            try:
                camera.stop()
            except Exception as exc:
                print('Camera cleanup:', exc)
        if writer is not None:
            writer.release()
        for actor in reversed(actors):
            try:
                if actor.is_alive:
                    actor.destroy()
            except Exception as exc:
                print('Actor cleanup:', exc)
        world.apply_settings(original)
        if not complete:
            print('Incomplete output; do not use. Retry with a new output filename.')
    print(f'SUCCESS: {written} frames; {out}\nCSV: {csv_path}')


if __name__ == '__main__':
    main()
