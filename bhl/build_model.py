#!/usr/bin/env python3
"""Build the MuJoCo models used for training and testing.

    python bhl/build_model.py legs       BHL v1.0 legs and trunk, with a 5 lb weight on each shoulder
    python bhl/build_model.py hybrid     BHL v1.0 legs under the BHL v1.5 torso and arms

Inputs are Berkeley-Humanoid-Lite-Assets' biped URDF and bug-free-happiness' bhl_hybrid URDF, cloned beside this repo.
Both keep the leg frames, limits and inertias of the model on the robot computer. This adds what simulation needs: a
free base, v1.0 joint armature and friction, a floor, torque actuators in the robot's joint order and sensors.
"""
import argparse
import re
import shutil
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPOS = HERE.parent.parent
LITE = REPOS / "Berkeley-Humanoid-Lite-Assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite"
URDF = {"hybrid": REPOS / "bug-free-happiness/bhl_hybrid/urdf/bhl_hybrid.urdf",
        "legs": LITE / "urdf/berkeley_humanoid_lite_biped.urdf"}
SHOULDER = (0.0, 0.133, 0.764028)       # v1.0 shoulder pitch joint in the base frame (right side: -y)
WEIGHT, WEIGHT_RADIUS, WEIGHT_HALF = 2.268, 0.07, 0.0095      # 5 lb steel plate
PARTS = ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
LEGS = [f"leg_{s}_{p}_joint" for s in ("left", "right") for p in PARTS]       # order used on the robot
ARMS = [f"{s}_{p}" for s in ("left", "right") for p in
        ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "wrist_yaw", "wrist_roll", "wrist_pitch")]
ARMATURE, FRICTIONLOSS = 0.005, 0.1     # Berkeley's v1.0 MJCF defaults


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("robot", choices=tuple(URDF))
    p.add_argument("--urdf", type=Path)
    a = p.parse_args(); robot = a.robot; urdf = (a.urdf or URDF[robot]).resolve()
    actuated = LEGS + (ARMS if robot == "hybrid" else [])
    out = HERE / "model"; meshes = out / f"meshes_{robot}"
    shutil.rmtree(meshes, ignore_errors=True); meshes.mkdir(parents=True)
    text = urdf.read_text()
    for name in set(re.findall(r'filename="[^"]*?([^/"]+\.stl)"', text)):
        shutil.copyfile(urdf.parent.parent / "meshes" / name, meshes / name)
    text = re.sub(r'filename="[^"]*?([^/"]+\.stl)"', r'filename="\1"', text)
    head = ('<mujoco><compiler meshdir="%s" strippath="true" fusestatic="false" discardvisual="false" '
            'balanceinertia="true" boundmass="1e-5" boundinertia="1e-9"/></mujoco>' % meshes)
    start = text.index(">", text.index("<robot")) + 1
    spec = mujoco.MjSpec.from_string(text[:start] + head + text[start:])
    spec.modelname = f"bhl_{robot}"
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.body("base").add_freejoint(name="base_freejoint")

    if robot == "legs":
        for side, sign in (("left", 1), ("right", -1)):
            b = spec.body("base").add_body(name=f"weight_{side}", pos=[SHOULDER[0], sign*(SHOULDER[1] + WEIGHT_HALF), SHOULDER[2]])
            b.add_geom(name=f"weight_{side}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[WEIGHT_RADIUS, WEIGHT_HALF, 0],
                       quat=[.70710678, .70710678, 0, 0], mass=WEIGHT, rgba=[.12, .13, .15, 1])

    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            j.armature, j.frictionloss = ARMATURE, FRICTIONLOSS
            j.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
    # Collisions: everything touches the floor (bit 1); left and right leg touch each other (bits 2, 4).
    for g in spec.geoms:
        if g.contype == 0 and g.conaffinity == 0:
            g.group = 2
            continue
        body = g.parent.name
        g.group, g.conaffinity, g.contype = 3, 0, 1
        if body.startswith("weight"): g.group = 1
        if body.startswith("leg_left"):
            g.contype, g.conaffinity = 1 | 2, 4
        elif body.startswith("leg_right"):
            g.contype, g.conaffinity = 1 | 4, 2
    for side in ("left", "right"):
        for g in spec.body(f"leg_{side}_ankle_roll").geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_BOX:
                g.name = f"foot_{side}"

    w = spec.worldbody
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[.82, .84, .87], rgb2=[.70, .73, .78], width=300, height=300)
    mat = spec.add_material(name="grid", texrepeat=[2, 2], texuniform=True, reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[.85, .9, .96], rgb2=[.55, .65, .78], width=256, height=256)
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05], material="grid", contype=1, conaffinity=1)
    w.add_light(pos=[1, -1, 3], dir=[-.3, .3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True)
    spec.visual.headlight.ambient = [.45, .45, .45]; spec.visual.headlight.diffuse = [.45, .45, .45]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720

    for name in actuated:
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gainprm[0] = 1.0
    S, O = mujoco.mjtSensor, mujoco.mjtObj
    spec.body("base").add_site(name="imu_site", pos=[0.061722, 0, 0.685], group=4)
    spec.add_sensor(name="quat", type=S.mjSENS_FRAMEQUAT, objtype=O.mjOBJ_XBODY, objname="base")
    spec.add_sensor(name="gyro", type=S.mjSENS_GYRO, objtype=O.mjOBJ_SITE, objname="imu_site")
    spec.add_sensor(name="linvel", type=S.mjSENS_VELOCIMETER, objtype=O.mjOBJ_SITE, objname="imu_site")
    spec.add_sensor(name="com", type=S.mjSENS_SUBTREECOM, objtype=O.mjOBJ_BODY, objname="base")
    for side in ("left", "right"):
        foot = f"leg_{side}_ankle_roll"
        g = spec.geom(f"foot_{side}")
        spec.body(foot).add_site(name=f"touch_{side}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=g.pos, quat=g.quat,
                                 size=np.array(g.size) + 0.01, group=4)
        spec.add_sensor(name=f"touch_{side}", type=S.mjSENS_TOUCH, objtype=O.mjOBJ_SITE, objname=f"touch_{side}")
        spec.add_sensor(name=f"footpos_{side}", type=S.mjSENS_FRAMEPOS, objtype=O.mjOBJ_GEOM, objname=f"foot_{side}")
        spec.add_sensor(name=f"footvel_{side}", type=S.mjSENS_FRAMELINVEL, objtype=O.mjOBJ_GEOM, objname=f"foot_{side}")

    model = spec.compile(); target = out / f"{robot}.xml"
    target.write_text(spec.to_xml().replace(str(meshes), meshes.name))
    check = mujoco.MjModel.from_xml_path(str(target))
    print(f"wrote {target}: {check.nu} actuated joints, {check.body_mass.sum():.2f} kg")
    assert check.nu == len(actuated) and abs(check.body_mass.sum() - model.body_mass.sum()) < 1e-6


if __name__ == "__main__":
    main()
