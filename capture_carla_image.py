import carla
import random
import queue
from pathlib import Path


# =========================
# Configuration
# =========================

HOST = "localhost"
PORT = 2000

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 360
CAMERA_FOV = 90

FIXED_DELTA_SECONDS = 0.05
RANDOM_SEED = 42
NUM_STEPS = 20

OUTPUT_FILENAME = "carla_test.png"


def main():

    random.seed(RANDOM_SEED)

    # Connect to CARLA server
    client = carla.Client(HOST, PORT)
    client.set_timeout(20.0)

    world = client.get_world()
    carla_map = world.get_map()
    original_settings = world.get_settings()
    bp_lib = world.get_blueprint_library()

    actors = []
    image_queue = queue.Queue()

    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Connected to CARLA")
    print("Server version:", client.get_server_version())
    print("Map:", carla_map.name)

    try:

        # =========================
        # 1. Configure simulation
        # =========================

        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA_SECONDS
        settings.no_rendering_mode = False

        world.apply_settings(settings)

        # =========================
        # 2. Select vehicle blueprint
        # =========================

        veh_bps = list(bp_lib.filter("vehicle.*"))

        if not veh_bps:
            raise RuntimeError("No vehicle blueprints found.")

        ego_bp = random.choice(veh_bps)

        if ego_bp.has_attribute("role_name"):
            ego_bp.set_attribute("role_name", "hero")

        print("Selected ego vehicle:", ego_bp.id)

        # =========================
        # 3. Spawn ego vehicle
        # =========================

        spawn_points = carla_map.get_spawn_points()
        random.shuffle(spawn_points)

        ego = None

        for spawn_point in spawn_points:

            ego = world.try_spawn_actor(
                ego_bp,
                spawn_point
            )

            if ego is not None:
                break

        if ego is None:
            raise RuntimeError("Failed to spawn ego vehicle.")

        actors.append(ego)

        print("Ego vehicle spawned:", ego.id)

        # Keep ego vehicle stationary
        ego.apply_control(
            carla.VehicleControl(
                throttle=0.0,
                brake=1.0,
                hand_brake=True
            )
        )

        world.tick()

        # =========================
        # 4. Spawn NPC vehicle
        # =========================

        ego_tf = ego.get_transform()
        forward = ego_tf.get_forward_vector()

        npc_bp = bp_lib.find(ego_bp.id)

        if npc_bp.has_attribute("role_name"):
            npc_bp.set_attribute("role_name", "npc")

        # Give NPC a red color when supported
        if npc_bp.has_attribute("color"):
            colors = npc_bp.get_attribute("color").recommended_values

            if colors:
                npc_bp.set_attribute("color", random.choice(colors))

        npc = None

        for distance in [10.0, 15.0, 20.0]:

            npc_loc = (
                ego_tf.location
                + forward * distance
                + carla.Location(z=0.3)
            )

            npc_tf = carla.Transform(
                npc_loc,
                ego_tf.rotation
            )

            npc = world.try_spawn_actor(
                npc_bp,
                npc_tf
            )

            if npc is not None:

                actors.append(npc)

                print("NPC spawned:", npc.id)
                print("NPC blueprint:", npc_bp.id)
                print("NPC initial distance:", distance, "m")

                break

        if npc is None:
            raise RuntimeError("Failed to spawn NPC vehicle.")

        # Keep NPC vehicle stationary
        npc.apply_control(
            carla.VehicleControl(
                throttle=0.0,
                brake=1.0,
                hand_brake=True
            )
        )

        # =========================
        # 5. Configure RGB camera
        # =========================

        camera_bp = bp_lib.find("sensor.camera.rgb")

        camera_bp.set_attribute(
            "image_size_x",
            str(IMAGE_WIDTH)
        )

        camera_bp.set_attribute(
            "image_size_y",
            str(IMAGE_HEIGHT)
        )

        camera_bp.set_attribute(
            "fov",
            str(CAMERA_FOV)
        )

        camera_bp.set_attribute(
            "sensor_tick",
            "0.0"
        )

        camera_tf = carla.Transform(
            carla.Location(
                x=1.5,
                y=0.0,
                z=1.7
            ),
            carla.Rotation(
                pitch=0.0,
                yaw=0.0,
                roll=0.0
            )
        )

        camera = world.spawn_actor(
            camera_bp,
            camera_tf,
            attach_to=ego
        )

        actors.append(camera)

        camera.listen(image_queue.put)

        print("RGB camera attached")

        # =========================
        # 6. Configure spectator
        # =========================

        spectator = world.get_spectator()

        ego_tf = ego.get_transform()
        forward = ego_tf.get_forward_vector()

        spectator_loc = (
            ego_tf.location
            - forward * 8.0
            + carla.Location(z=5.0)
        )

        spectator_rot = carla.Rotation(
            pitch=-20.0,
            yaw=ego_tf.rotation.yaw,
            roll=0.0
        )

        spectator.set_transform(
            carla.Transform(
                spectator_loc,
                spectator_rot
            )
        )

        # =========================
        # 7. Capture camera frame
        # =========================

        image = None

        print("Capturing camera frames...")

        # Allow the renderer and camera to warm up
        for step in range(NUM_STEPS):

            frame = world.tick()

            # Keep the latest available camera frame
            # without blocking the simulation tick.
            while True:
                try:
                    candidate = image_queue.get_nowait()

                    if image is None or candidate.frame > image.frame:
                        image = candidate

                except queue.Empty:
                    break

        # Wait for a camera frame if none has arrived yet
        if image is None:
            image = image_queue.get(timeout=20.0)

        # Retrieve any newer buffered frames
        while True:
            try:
                candidate = image_queue.get_nowait()

                if candidate.frame > image.frame:
                    image = candidate

            except queue.Empty:
                break

        # =========================
        # 8. Save image
        # =========================

        output_path = output_dir / OUTPUT_FILENAME

        image.save_to_disk(str(output_path))

        ego_loc = ego.get_location()
        npc_loc = npc.get_location()

        print()
        print("=" * 50)
        print("IMAGE CAPTURE SUCCESSFUL")
        print("=" * 50)

        print("Image saved:", output_path)
        print("Image frame:", image.frame)
        print("Image width:", image.width)
        print("Image height:", image.height)
        print("Ego vehicle:", ego.type_id)
        print("NPC vehicle:", npc.type_id)
        print("Actual NPC distance:", ego_loc.distance(npc_loc))

        print("=" * 50)

    finally:

        # =========================
        # 9. Clean up
        # =========================

        print("Cleaning up actors...")

        for actor in reversed(actors):

            try:

                if actor.is_alive:

                    if actor.type_id.startswith("sensor."):
                        actor.stop()

                    actor.destroy()

            except Exception as e:

                print("Cleanup warning:", e)

        world.apply_settings(original_settings)

        print("Simulation settings restored.")


if __name__ == "__main__":
    main()
