#!/usr/bin/env python3
"""Live left-leg encoder-offset tuner for Berkeley Humanoid Lite / Recoil.

Place this file in ~/Berkeley-Humanoid-Lite and run:
    python tune_left_leg_offsets.py

Dependencies (in the robot's existing virtual environment):
    python -m pip install mujoco numpy PyYAML python-can

Reads Recoil's geared joint position in radians; only CAN SDO READ requests
are sent. No position targets, enable/mode commands, watchdog feeds, or
firmware offset writes are sent. Support the robot, stop other CAN programs,
and put the actuators in their already-established idle state before use.

q_model = direction * measured_position_rad - offset_rad

S saves left_leg_calibration_1.yaml, _2.yaml, ... without overwriting.
The highest numerical version is loaded if its mapping matches JOINTS.
A mapping mismatch is ignored: left-leg offsets start at zero in a new numbered
file, and the old file is preserved. Right-leg offsets are retained.
Edit JOINTS to change IDs/signs.
With no numbered file,
the latest right_leg_calibration_N.yaml is imported first, then calibration.yaml
is considered, or a zero-offset file is created. S saves a combined 12-offset
file named left_leg_calibration_N.yaml; use that combined file going forward.
Zero offsets are starting values, NOT a measurement of the robot's zero pose.
The older left_leg_sim_offsets_deg pose-only format is not imported.

Keys (focus the MuJoCo window):
  1..6       select hip roll/yaw/pitch, knee pitch, ankle pitch/roll
  Up/Down    increase/decrease selected OFFSET (increasing reduces q_model)
  Z / X / C  step = 0.1 / 1.0 / 0.5 degrees
  0          set selected q_model to zero at the CURRENT physical pose
             Only use if that physical joint is at the MODEL'S zero angle.
  R          restore selected offset from the file loaded at startup
  S          save next numbered file (live mode, all six reads healthy)
  P          print all six joint readings and model limits
  A          toggle yellow selected-joint axis / red anchor marker
  D          print actual world joint anchors and axes for displayed pose
  T          toggle MODEL TEST / LIVE; test arrows change simulated angles
             only. Model test starts at left-leg zero, 0/R reset selection.
  Q          close (press S first to save; closing does not autosave)

Optional:
  --seed /absolute/path/calibration.yaml   explicitly import that file
  --calibration-dir /path                 numbered-file directory
  --xml /path/model.xml                   choose exact MJCF
  --meshdir /path/meshes                  resolve broken mesh file paths
  --model-only                           check geometry with no CAN or saves

Files use the controller's position_offsets list: left six, then right six,
in radians. Existing right offsets and unrelated YAML keys are preserved.
With no seed, right offsets are zero placeholders, not a whole-robot calibration.
Saved calibration never proves physical model accuracy. Check several poses.
Encoder readings can change after a power cycle; verify the saved offsets again.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import queue
import re
import struct
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent
DEFAULT_XML = (ROOT / "source/berkeley_humanoid_lite_assets/data/robots/"
               "berkeley_humanoid/berkeley_humanoid_lite/mjcf/"
               "berkeley_humanoid_lite_biped.xml")
# Label, MJCF joint name, CAN ID, direction, controller offset index.
# User-agreed hip ID swap; left signs follow the original lowlevel controller.
# Direction signs still require physical verification. This tuner reads only the right leg.
JOINTS = (
    ("Hip roll", "leg_left_hip_roll_joint", 3, -1, 0),
    ("Hip yaw", "leg_left_hip_yaw_joint", 1, +1, 1),
    ("Hip pitch", "leg_left_hip_pitch_joint", 5, -1, 2),
    ("Knee pitch", "leg_left_knee_pitch_joint", 7, -1, 3),
    ("Ankle pitch", "leg_left_ankle_pitch_joint", 11, -1, 4),
    ("Ankle roll", "leg_left_ankle_roll_joint", 13, +1, 5),
)
DIRECTIONS = np.array([j[3] for j in JOINTS], dtype=float)
VERSION_RE = re.compile(r"left_leg_calibration_([1-9][0-9]*)\.yaml$")
FORMULA = "q_rad = direction * measured_position_rad - offset_rad"


def versions(folder):
    found = []
    for path in folder.glob("left_leg_calibration_*.yaml"):
        match = VERSION_RE.fullmatch(path.name)
        if match:
            found.append((int(match[1]), path))
    return sorted(found)


class MappingMismatch(ValueError):
    """Saved calibration cannot be used with the current joint mapping."""


def validate_offsets(document):
    if not isinstance(document, dict) or "position_offsets" not in document:
        raise ValueError("Expected position_offsets: [12 offsets in radians]. "
                         "Simulation pose files are not encoder calibrations.")
    values = document["position_offsets"]
    if (not isinstance(values, list) or len(values) != 12 or
            any(isinstance(v, bool) or not isinstance(v, (float, int))
                or not math.isfinite(v) for v in values)):
        raise ValueError("position_offsets must contain exactly 12 finite numbers.")
    meta = document.get("left_leg_tuner", {})
    if not isinstance(meta, dict):
        raise ValueError("left_leg_tuner metadata must be a mapping.")
    if meta.get("units", "radians") != "radians":
        raise ValueError("Calibration units must be radians.")
    if meta.get("formula", FORMULA) != FORMULA:
        raise ValueError("Calibration uses a different offset formula.")
    expected = [[j[1], j[2], j[3], j[4]] for j in JOINTS]
    if meta.get("joint_mapping", expected) != expected:
        raise MappingMismatch("Saved CAN/sign/joint mapping differs from this script.\n"
                         f"Saved:    {meta.get('joint_mapping')!r}\n"
                         f"Expected: {expected!r}\n"
                         "This calibration will not be applied.")
    # This return is required on EVERY successful validation path.
    # Metadata left_leg_tuner.offsets is not used; position_offsets is canonical.
    return np.array(values, dtype=float)


def calibration_source(folder, seed=None):
    if seed is not None:
        return seed.expanduser().resolve()
    numbered = versions(folder)
    if numbered:
        return numbered[-1][1]
    # First left-leg session starts from the completed right-leg calibration.
    right_sources = []
    for directory in dict.fromkeys([folder.resolve(), ROOT.resolve()]):
        found = []
        for path in directory.glob("right_leg_calibration_*.yaml"):
            match = re.fullmatch(r"right_leg_calibration_([1-9][0-9]*)\.yaml", path.name)
            if match:
                found.append((int(match[1]), path))
        if found:
            right_sources.append(max(found)[1])
    if len(right_sources) > 1:
        raise ValueError("Right-leg files found in two directories; choose --seed:\n" +
                         "\n".join(map(str, right_sources)))
    if right_sources:
        return right_sources[0]
    candidates = [folder / "calibration.yaml", ROOT / "calibration.yaml",
                  ROOT / "source/berkeley_humanoid_lite_lowlevel/calibration.yaml",
                  ROOT / "source/berkeley_humanoid_lite_lowlevel/scripts/calibration.yaml"]
    candidates = list(dict.fromkeys(p.resolve() for p in candidates if p.is_file()))
    if len(candidates) > 1:
        raise ValueError("Multiple seed files found; choose one with --seed:\n" +
                         "\n".join(map(str, candidates)))
    return candidates[0] if candidates else None


class Calibration:
    def __init__(self, folder, seed, xml, can_channel):
        self.folder = folder.resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        source = calibration_source(self.folder, seed)
        reset_left = False
        if source:
            self.document = yaml.safe_load(source.read_text(encoding="utf-8"))
            try:
                self.offsets = validate_offsets(self.document)
            except MappingMismatch:
                print(f"Ignoring incompatible LEFT-leg offsets in: {source}")
                print("Resetting only left offsets; retaining all six right offsets.")
                self.document = copy.deepcopy(self.document)
                self.document.pop("left_leg_tuner", None)
                self.offsets = validate_offsets(self.document)
                self.offsets[:6] = 0.0
                reset_left = True
            else:
                print(f"Loaded: {source}")
        if source is None:
            self.document = {"position_offsets": [0.0] * 12,
                             "left_leg_tuner": {"right_offsets_origin": "zero_placeholders"}}
            self.offsets = np.zeros(12, dtype=float)
        if not isinstance(self.offsets, np.ndarray) or self.offsets.shape != (12,):
            raise RuntimeError("validate_offsets() must return a 12-element NumPy array.")
        self.loaded_offsets = self.offsets.copy()
        self.saved_offsets = self.offsets.copy()
        self.last_path = source
        self.xml = xml.resolve()
        self.xml_hash = hashlib.sha256(self.xml.read_bytes()).hexdigest()
        self.can_channel = can_channel
        meta = self.document.get("left_leg_tuner", {})
        old_hash = meta.get("model_xml_sha256")
        if old_hash and old_hash != self.xml_hash:
            print("MODEL XML CHANGED since this calibration was saved. Recheck geometry.")
        if meta.get("right_offsets_origin") == "zero_placeholders":
            print("Right-leg offsets are ZERO PLACEHOLDERS; no completed right calibration was imported.")
        if source is None or reset_left:
            self.save("initialized_zero_offsets" if source is None else "reset_left_mapping")

    def save(self, reason="manual_save"):
        if not np.isfinite(self.offsets).all():
            raise ValueError("Cannot save non-finite offsets.")
        document = copy.deepcopy(self.document)
        document["position_offsets"] = self.offsets.tolist()
        meta = document.setdefault("left_leg_tuner", {})
        meta.update({"schema_version": 1, "units": "radians", "formula": FORMULA,
                     "joint_mapping": [[j[1], j[2], j[3], j[4]] for j in JOINTS],
                     "can_channel": self.can_channel, "saved_utc": datetime.now(timezone.utc).isoformat(),
                     "loaded_from": str(self.last_path) if self.last_path else None,
                     "model_xml": str(self.xml), "model_xml_sha256": self.xml_hash,
                     "physical_model_match": "unverified", "save_reason": reason})
        # Publish a complete, flushed file with an exclusive hard link: never
        # overwrite a prior version, even if another tuner saves concurrently.
        fd, temporary = tempfile.mkstemp(prefix=".left_leg_", suffix=".tmp", dir=self.folder)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                yaml.safe_dump(document, stream, sort_keys=False)
                stream.flush()
                os.fsync(stream.fileno())
            while True:
                existing = versions(self.folder)
                number = existing[-1][0] + 1 if existing else 1
                target = self.folder / f"left_leg_calibration_{number}.yaml"
                try:
                    os.link(temporary, target)
                    break
                except FileExistsError:
                    continue
        finally:
            os.unlink(temporary)
        self.document, self.last_path = document, target
        self.saved_offsets = self.offsets.copy()
        print(f"\nSaved: {target}", flush=True)
        return target


class RecoilReader:
    """Read-only equivalent of recoil.Bus.read_position_measured, with a deadline.

    Recoil >=1.1.1: position register 0x060; read SDO function 12,
    response function 11; response is a four-byte little-endian float.
    This is output-joint radians: DO NOT divide by the gearbox ratio again.
    Only one CAN reader/configuration program may query SDOs during this run:
    this firmware's response does not echo the requested register number.
    """
    def __init__(self, channel):
        import can
        self.can = can
        self.bus = can.Bus(interface="socketcan", channel=channel,
                           receive_own_messages=False,
                           can_filters=[{"can_id": (11 << 7) | j[2],
                                         "can_mask": 0x7FF, "extended": False} for j in JOINTS])

    def read_position(self, device_id, timeout=0.03):
        # Discard queued old SDO replies before sending a new read request.
        end = time.monotonic() + timeout
        while self.bus.recv(timeout=0) is not None:
            if time.monotonic() >= end:
                raise RuntimeError("Unexpected continuous SDO traffic; stop other CAN tools.")
        request = self.can.Message(arbitration_id=(12 << 7) | device_id,
                                   is_extended_id=False, data=struct.pack("<BH", 0x40, 0x060))
        self.bus.send(request, timeout=timeout)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            message = self.bus.recv(timeout=max(0.0, deadline - time.monotonic()))
            if message is None:
                break
            if (message.arbitration_id == ((11 << 7) | device_id)
                    and not message.is_extended_id and not message.is_error_frame
                    and not message.is_remote_frame and len(message.data) == 4):
                value = struct.unpack("<f", message.data)[0]
                return value if math.isfinite(value) else None
        return None

    def sample(self, previous):
        raw = previous.copy()
        healthy = np.zeros(6, dtype=bool)
        for i, joint in enumerate(JOINTS):
            value = self.read_position(joint[2])
            if value is not None:
                raw[i], healthy[i] = value, True
        return raw, healthy

    def close(self):
        self.bus.shutdown()


def load_model(xml, meshdir=None):
    import mujoco
    if not xml.is_file():
        raise FileNotFoundError(f"MJCF not found: {xml}\nPlace the script in the repo root or use --xml.")
    try:
        if meshdir is None:
            return mujoco.MjModel.from_xml_path(str(xml))
    except ValueError as error:
        # Only repair asset lookup. Other model compilation failures must surface.
        if not any(word in str(error).lower() for word in ("opening file", "not found", "could not open")):
            raise
        print(f"Native asset lookup failed; resolving mesh paths: {error}")
    tree = ET.parse(xml)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("strippath", "false").lower() == "true":
        raise ValueError("Resolve mesh paths in the MJCF first: compiler strippath=true is unsupported here.")
    directories = [meshdir.resolve()] if meshdir else []
    if compiler is not None:
        directory = compiler.get("meshdir", compiler.get("assetdir", ""))
        directories.append((xml.parent / directory).resolve())
    directories.extend([xml.parent, xml.parent.parent / "meshes"])
    for mesh in root.findall(".//asset/mesh"):
        filename = mesh.get("file")
        if not filename:
            continue
        original = Path(filename)
        exact = {((d / original).resolve()) for d in directories if (d / original).is_file()}
        if original.is_absolute() and original.is_file():
            exact = {original.resolve()}
        if not exact:
            exact = {(d / original.name).resolve() for d in directories if (d / original.name).is_file()}
        if len(exact) != 1:
            raise FileNotFoundError(f"Cannot uniquely resolve mesh {filename!r}. Use --meshdir /actual/mesh/folder.")
        mesh.set("file", str(exact.pop()))
    # Keep includes and non-mesh assets relative to the ORIGINAL XML folder.
    # Only file paths are changed; bodies, joint frames, axes and meshes are not.
    fd, temporary = tempfile.mkstemp(prefix=".tuner_model_", suffix=".xml", dir=xml.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(ET.tostring(root, encoding="unicode"))
        return mujoco.MjModel.from_xml_path(temporary)
    finally:
        os.unlink(temporary)


def joint_addresses(model):
    import mujoco
    ids = []
    for _, name, _, _, _ in JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0 or model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Expected hinge joint not found: {name}")
        ids.append(jid)
    return np.array(ids), np.array([model.jnt_qposadr[j] for j in ids])


def apply_pose(model, data, addresses, angles):
    import mujoco
    # Preserve the XML base quaternion/reference pose. No hardcoded qpos slice,
    # dynamics stepping, angle wrapping, joint clamping, or model-frame edits.
    data.qpos[:] = model.qpos0
    data.qpos[addresses] = angles
    data.qvel[:] = 0
    data.ctrl[:] = 0
    mujoco.mj_forward(model, data)


def print_geometry(model, data, ids):
    print("\nDisplayed-pose WORLD coordinates; anchors in metres:")
    for joint, jid in zip(JOINTS, ids):
        anchor = np.array2string(data.xanchor[jid], precision=5, suppress_small=True)
        axis = np.array2string(data.xaxis[jid], precision=5, suppress_small=True)
        print(f"  {joint[0]:12s} ID {joint[2]:2d}  anchor={anchor}  axis={axis}")


def draw_axis(viewer, data, jid, enabled):
    import mujoco
    scene = viewer.user_scn
    scene.ngeom = 0
    if not enabled:
        return
    anchor, axis = data.xanchor[jid], data.xaxis[jid]
    geom = scene.geoms[0]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                       np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1., .85, 0., 1.]))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .003,
                         anchor - .09 * axis, anchor + .09 * axis)
    mujoco.mjv_initGeom(scene.geoms[1], mujoco.mjtGeom.mjGEOM_SPHERE,
                       np.array([.007] * 3), anchor.copy(), np.eye(3).ravel(), np.array([1., .1, .1, 1.]))
    scene.ngeom = 2


def run(args):
    import mujoco
    import mujoco.viewer
    xml = args.xml.expanduser().resolve()
    model = load_model(xml, args.meshdir)
    data = mujoco.MjData(model)
    ids, addresses = joint_addresses(model)
    store = None if args.model_only else Calibration(args.calibration_dir, args.seed, xml, args.can)
    offsets = store.offsets[:6] if store else np.zeros(6)
    test_angles, raw = np.zeros(6), np.full(6, np.nan)
    healthy = np.zeros(6, dtype=bool)
    selected, step, testing, axes, running = 0, .5, args.model_only, True, True
    keys = queue.SimpleQueue()  # Viewer thread queues keys; main thread owns state.
    reader = None
    print(__doc__)
    print(f"MJCF: {xml}\nModel match to the physical robot: UNVERIFIED.")
    apply_pose(model, data, addresses, test_angles)
    print_geometry(model, data, ids)
    try:
        if not args.model_only:
            reader = RecoilReader(args.can)
            raw, healthy = reader.sample(raw)
            if not healthy.all():
                missing = [j[2] for j, good in zip(JOINTS, healthy) if not good]
                raise RuntimeError(f"No valid position from {args.can} IDs {missing}. "
                                   "Check CAN/power and stop other CAN tools; no pose was assumed.")
            apply_pose(model, data, addresses, DIRECTIONS * raw - offsets)
        with mujoco.viewer.launch_passive(model, data, key_callback=keys.put) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = data.xanchor[ids[0]] + np.array([0., 0., -.2])
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.5, 135, -15
            last_print = 0.
            while running and viewer.is_running():
                started = time.monotonic()
                if reader:
                    raw, healthy = reader.sample(raw)
                while not keys.empty():
                    key = keys.get()
                    letter = chr(key).upper() if 0 <= key < 256 else ""
                    if letter in ("1", "2", "3", "4", "5", "6"):
                        selected = int(letter) - 1
                    elif letter in ("Z", "X", "C"):
                        step = {"Z": .1, "X": 1., "C": .5}[letter]
                    elif key in (265, 264):
                        if testing:
                            test_angles[selected] += math.radians(step) * (1 if key == 265 else -1)
                        elif healthy.all():
                            offsets[selected] += math.radians(step) * (1 if key == 265 else -1)
                        else:
                            print("\nOffset edit blocked: encoder read missing.")
                    elif letter == "0":
                        if testing:
                            test_angles[selected] = 0.
                        elif healthy.all():
                            offsets[selected] = DIRECTIONS[selected] * raw[selected]
                            print(f"\n{JOINTS[selected][0]}: current physical pose assigned model angle ZERO.")
                    elif letter == "R":
                        if testing:
                            test_angles[selected] = 0.
                        else:
                            offsets[selected] = store.loaded_offsets[selected]
                    elif letter == "T":
                        if args.model_only:
                            print("\nModel-only run: restart without --model-only for live tuning.")
                        else:
                            testing = not testing
                            test_angles[:] = 0.
                            print("\nMODEL TEST: arrows change simulated angles only; S disabled."
                                  if testing else "\nLIVE: arrows change encoder offsets.")
                    elif letter == "A":
                        axes = not axes
                    elif letter == "S":
                        if testing or not healthy.all():
                            print("\nSave blocked: return to LIVE with all six encoder reads healthy.")
                        else:
                            try:
                                store.save()
                            except OSError as error:
                                print(f"\nSAVE FAILED (changes remain in memory): {error}")
                    elif letter in ("D", "P"):
                        current = test_angles if testing else DIRECTIONS * raw - offsets
                        with viewer.lock():
                            apply_pose(model, data, addresses, current)
                            if letter == "D":
                                print_geometry(model, data, ids)
                        if letter == "P":
                            print("\nJoint         ID   raw(deg)  offset(deg) angle(deg)  model range(deg)  read")
                            for i, (label, _, motor, _, _) in enumerate(JOINTS):
                                limits = np.degrees(model.jnt_range[ids[i]])
                                print(f"{label:12s} {motor:2d} {np.degrees(raw[i]):+10.2f} "
                                      f"{np.degrees(offsets[i]):+11.2f} {np.degrees(current[i]):+10.2f} "
                                      f"[{limits[0]:+.1f}, {limits[1]:+.1f}] "
                                      f"{'OK' if healthy[i] else 'MISSING'}")
                    elif letter == "Q":
                        running = False
                angles = test_angles if testing else DIRECTIONS * raw - offsets
                with viewer.lock():
                    apply_pose(model, data, addresses, angles)
                    draw_axis(viewer, data, ids[selected], axes)
                viewer.sync()
                if time.monotonic() - last_print >= .2:
                    jid = ids[selected]
                    outside = (model.jnt_limited[jid] and not
                               model.jnt_range[jid, 0] <= angles[selected] <= model.jnt_range[jid, 1])
                    missing = [j[2] for j, ok in zip(JOINTS, healthy) if not ok]
                    status = "MODEL TEST" if testing else f"STALE IDs {missing}" if missing else "LIVE"
                    dirty = store is not None and not np.array_equal(store.offsets, store.saved_offsets)
                    print(f"\r{status} | Selected {selected + 1}: {JOINTS[selected][0]:12s} | "
                          f"raw={np.degrees(raw[selected]):+8.2f}deg | "
                          f"offset={np.degrees(offsets[selected]):+8.2f}deg | "
                          f"angle={np.degrees(angles[selected]):+8.2f}deg | step={step:.1f}deg "
                          f"{'OUTSIDE MODEL RANGE ' if outside else ''}"
                          f"{'UNSAVED' if dirty else ''}          ", end="", flush=True)
                    last_print = time.monotonic()
                time.sleep(max(0., .04 - (time.monotonic() - started)))
    finally:
        if reader:
            reader.close()
        print()
        if store:
            print(f"Last saved/loaded file: {store.last_path}")
            if not np.array_equal(store.offsets, store.saved_offsets):
                print("Unsaved changes were not written. Use S before closing next time.")


def main():
    parser = argparse.ArgumentParser(description="Live encoder-offset tuner; numbered YAML saves.")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--meshdir", type=Path)
    parser.add_argument("--calibration-dir", type=Path, default=ROOT)
    parser.add_argument("--seed", type=Path, help="Explicitly import this file instead of resuming latest.")
    parser.add_argument("--can", default="can0")
    parser.add_argument("--model-only", action="store_true", help="Model test without CAN/calibration files.")
    parser.add_argument("--check-calibration", action="store_true",
                        help="Validate and print saved offsets without MuJoCo, CAN, or writing files.")
    args = parser.parse_args()
    try:
        if args.check_calibration:
            source = calibration_source(args.calibration_dir.expanduser().resolve(), args.seed)
            if source is None:
                print("No calibration found. The live run will create a zero-offset starting file.")
                return
            document = yaml.safe_load(source.read_text(encoding="utf-8"))
            try:
                offsets = validate_offsets(document)
            except MappingMismatch:
                print(f"Incompatible calibration: {source}")
                print("The live run will reset LEFT offsets only, preserve RIGHT offsets, and create a new numbered file.")
                print("No files changed by this check.")
                return
            copied = offsets.copy()
            print(f"Calibration load OK: {source}")
            print("12 finite offsets loaded in radians; array copy OK. No files changed.")
            for label, _, motor, direction, index in JOINTS:
                print(f"{label:12s} ID={motor:2d} sign={direction:+d} "
                      f"offset={copied[index]:+.6f}rad ({math.degrees(copied[index]):+.2f}deg)")
            return
        run(args)
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as error:
        traceback.print_exc()
        parser.exit(1, f"\nERROR: {error}\n")


if __name__ == "__main__":
    main()
