import math

from carla_safety.controller import LateralController, LongitudinalController, PedalMap


def simulate_speed(controller, target, steps=400, dt=0.05, v0=0.0):
    pedal = PedalMap()
    v = v0
    for _ in range(steps):
        throttle, brake = controller.step(target, 0.0, v, dt)
        accel = throttle * pedal.throttle_gain - brake * pedal.brake_gain - pedal.coast(v)
        if throttle == 0 and brake == 0:
            accel = -pedal.coast(v)
        v = max(0.0, v + accel * dt)
    return v


def test_longitudinal_tracks_speed():
    c = LongitudinalController()
    assert abs(simulate_speed(c, 8.0) - 8.0) < 0.2
    assert abs(simulate_speed(c, 3.0, v0=8.0) - 3.0) < 0.2


def test_longitudinal_pedals_bounded_and_hold_brake():
    c = LongitudinalController()
    t, b = c.step(8.0, 5.0, 0.0, 0.05)
    assert 0 <= t <= 1 and b == 0
    t, b = c.step(0.0, -5.0, 8.0, 0.05)
    assert t == 0 and 0 < b <= 1
    t, b = c.step(0.0, 0.0, 0.0, 0.05)
    assert t == 0 and b > 0


def test_lateral_steers_back_to_lane():
    lc = LateralController(lane_y=-1.75)
    assert lc.step(0, -1.75, 0.0, 5.0) == 0.0
    assert lc.step(0, -2.5, 0.0, 5.0) > 0  # too far right (-y) -> steer left (+)
    assert lc.step(0, -1.0, 0.0, 5.0) < 0
    assert abs(lc.step(0, 5.0, 1.5, 1.0)) <= 1.0
    # closed loop bicycle converges
    x, y, yaw, v, dt = 0.0, -2.6, 0.0, 6.0, 0.05
    for _ in range(300):
        delta = lc.step(x, y, yaw, v) * math.radians(70)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += v / lc.wheelbase * math.tan(delta) * dt
    assert abs(y + 1.75) < 0.05
