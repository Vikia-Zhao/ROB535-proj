"""Procedural MJCF assets; no external meshes or asset downloads are needed."""

import math


def car_body(name, color, *, dynamic=False):
    joints = (
        (
            '<joint name="ego_x" type="slide" axis="1 0 0"/>'
            '<joint name="ego_y" type="slide" axis="0 1 0"/>'
            '<joint name="ego_yaw" type="hinge" axis="0 0 1"/>'
            '<inertial pos="0 0 0" mass="1200" diaginertia="600 2300 2500"/>'
        )
        if dynamic
        else ""
    )
    wheels = "".join(
        f'<geom type="cylinder" pos="{x} {y} 0.37" size="0.36 0.13" '
        'euler="90 0 0" rgba="0.045 0.055 0.07 1" contype="0" conaffinity="0"/>'
        for x in (-1.35, 1.35)
        for y in (-0.85, 0.85)
    )
    lights = "".join(
        f'<geom type="box" pos="2.16 {y} 0.68" size="0.015 0.21 0.09" '
        'rgba="1 0.94 0.65 1" contype="0" conaffinity="0"/>'
        for y in (-0.55, 0.55)
    )
    return f'''<body name="{name}" pos="0 0 0" {'mocap="true"' if not dynamic else ""}>
      {joints}<geom name="{name}_hull" type="box" pos="0 0 0.75" size="2.15 0.86 0.42"
        rgba="{color}" group="{"2" if dynamic else "0"}" contype="1" conaffinity="1"/>
      <geom type="box" pos="-0.25 0 1.27" size="1.08 0.73 0.27" rgba="0.1 0.19 0.25 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="-0.28 0 1.56" size="0.78 0.74 0.025" rgba="{color}" contype="0" conaffinity="0"/>
      {wheels}{lights}</body>'''


def scene_xml(dt=0.02):
    geoms = []

    def box(pos, size, color):
        geoms.append(
            f'<geom type="box" pos="{pos}" size="{size}" rgba="{color}" contype="0" conaffinity="0"/>'
        )

    box("45 0 -0.08", "65 3.6 0.08", "0.13 0.16 0.20 1")
    for y in (-4.4, 4.4):
        box(f"45 {y} 0.03", "65 0.8 0.06", "0.58 0.61 0.63 1")
        box(f"45 {math.copysign(3.64, y)} 0.07", "65 0.055 0.09", "0.88 0.89 0.85 1")
    for x in range(-15, 110, 6):
        if abs(x - 43) > 3:
            for y in (-0.1, 0.1):
                box(f"{x} {y} 0.014", "1.8 0.035 0.012", "0.98 0.76 0.27 1")
    for y in (-3.35, 3.35):
        box(f"45 {y} 0.015", "65 0.045 0.01", "0.94 0.94 0.9 1")
    for y in (-2.85, -1.90, -0.95, 0, 0.95, 1.90, 2.85):
        box(f"43 {y} 0.025", "1.7 0.28 0.015", "0.96 0.96 0.91 1")
    box("39.3 -1.8 0.025", "0.1 1.4 0.015", "0.97 0.97 0.93 1")
    box("46.7 1.8 0.025", "0.1 1.4 0.015", "0.97 0.97 0.93 1")
    for x in (-5, 14, 35, 57, 77, 97):
        for y in (-8, 8):
            geoms.append(
                f'<geom type="cylinder" pos="{x} {y} 1.2" size="0.18 1.2" rgba="0.3 0.22 0.16 1" contype="0" conaffinity="0"/>'
            )
            geoms.append(
                f'<geom type="ellipsoid" pos="{x} {y} 3.4" size="1.65 1.65 2" rgba="0.16 0.36 0.26 1" contype="0" conaffinity="0"/>'
            )
    for x, height in ((4, 4), (23, 6), (65, 4.5), (91, 5)):
        box(f"{x} 15 {height / 2}", f"6 3 {height / 2}", "0.49 0.56 0.61 1")
        for window_x in (x - 3, x, x + 3):
            box(f"{window_x} 11.98 2.6", "0.8 0.03 0.8", "0.18 0.29 0.37 1")
    for y in (-4.8, 4.8):
        geoms.append(
            f'<geom type="cylinder" pos="39 {y} 1.6" size="0.045 1.6" rgba="0.3 0.34 0.36 1" contype="0" conaffinity="0"/>'
        )
        box(f"39 {y} 3", "0.55 0.055 0.55", "0.12 0.42 0.75 1")
    return f'''<mujoco model="Predictive semantic safety - crosswalk">
    <compiler angle="degree"/><option timestep="{dt}" gravity="0 0 -9.81" integrator="Euler"/>
    <visual><global offwidth="1280" offheight="720"/><quality shadowsize="2048"/><map znear="0.1" zfar="300"/></visual>
    <asset><texture type="skybox" builtin="gradient" rgb1="0.5 0.65 0.78" rgb2="0.85 0.89 0.91" width="512" height="512"/></asset>
    <default><joint damping="0" armature="0"/><geom friction="0.7 0.02 0.002"/></default>
    <worldbody><light pos="30 -20 45" dir="0 0 -1" diffuse="0.8 0.8 0.8" castshadow="true"/>
      <geom type="plane" size="160 80 0.1" rgba="0.28 0.40 0.29 1" contype="0" conaffinity="0"/>
      {"".join(geoms)}
      {car_body("ego", "0.12 0.65 0.85 1", dynamic=True)}
      {car_body("lead", "0.95 0.58 0.16 1")}
      {car_body("oncoming", "0.50 0.41 0.75 1")}
      <body name="pedestrian" mocap="true" pos="43 -5.4 0">
        <geom name="pedestrian_hull" type="capsule" fromto="0 0 0.3 0 0 1.2" size="0.27" rgba="0.89 0.24 0.33 1"/>
        <geom type="sphere" pos="0 0 1.7" size="0.22" rgba="0.73 0.51 0.35 1" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="-0.15 0 0.5 -0.15 0 0.1" size="0.10" rgba="0.15 0.19 0.25 1" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="0.15 0 0.5 0.15 0 0.1" size="0.10" rgba="0.15 0.19 0.25 1" contype="0" conaffinity="0"/>
      </body>
    </worldbody><actuator><motor name="drive" joint="ego_x" gear="1200" ctrllimited="true" ctrlrange="-5.5 2"/></actuator>
    </mujoco>'''
