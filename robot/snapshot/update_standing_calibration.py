#!/usr/bin/env python3
"""Merge independently selected leg calibrations. No hardware imports or access.

Run from the repository root. By default, choose the highest numeric suffix
for each leg in --calibration-dir (default current directory). Explicit --left
and --right paths override automatic selection. Stop all robot controllers first;
restart them after updating, since running controllers retain offsets in memory.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re
import tempfile

import yaml

DEFAULT_OUTPUT = 'source/berkeley_humanoid_lite_lowlevel/scripts/motor/standing_preflight/standing_setup/calibration_standing.yaml'
NAMES = ['hip_roll', 'hip_yaw', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll']
SPECS = {
    'left': ([3, 1, 5, 7, 11, 13], [-1, 1, -1, -1, -1, 1], 0, 'can0'),
    'right': ([4, 2, 6, 8, 12, 14], [-1, 1, 1, 1, 1, -1], 6, 'can1'),
}


def latest(directory, side):
    pattern = re.compile(rf'{side}_leg_calibration_(\d+)\.yaml')
    found = []
    for path in directory.iterdir():
        match = pattern.fullmatch(path.name)
        if match and path.is_file():
            found.append((int(match[1]), path))
    if not found:
        raise ValueError(f'No {side}_leg_calibration_N.yaml in {directory}; use --{side} PATH')
    number = max(n for n, _ in found)
    matches = [p for n, p in found if n == number]
    if len(matches) != 1:
        raise ValueError(f'Ambiguous {side} version {number}; use --{side} PATH')
    return matches[0].resolve()


def read_leg(path, side):
    raw = path.read_bytes()
    document = yaml.safe_load(raw)
    if not isinstance(document, dict):
        raise ValueError(f'{path}: expected YAML mapping')
    offsets = document.get('position_offsets')
    if not isinstance(offsets, list) or len(offsets) != 12:
        raise ValueError(f'{path}: expected 12 position_offsets')
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in offsets):
        raise ValueError(f'{path}: offsets must be finite numbers')
    ids, signs, start, bus = SPECS[side]
    expected = [[f'leg_{side}_{name}_joint', ident, sign, start+i]
                for i, (name, ident, sign) in enumerate(zip(NAMES, ids, signs))]
    meta = document.get(side + '_leg_tuner')
    if not isinstance(meta, dict) or meta.get('joint_mapping') != expected:
        raise ValueError(f'{path}: {side} mapping differs from the installed controller; nothing written')
    if (meta.get('units') != 'radians' or meta.get('can_channel') != bus
            or meta.get('formula') != 'q_rad = direction * measured_position_rad - offset_rad'):
        raise ValueError(f'{path}: incompatible units, formula, or CAN bus')
    meta = copy.deepcopy(meta)
    # These describe the original combined file, not this newly merged one.
    meta.pop('left_offsets_origin', None)
    meta.pop('right_offsets_origin', None)
    return offsets[start:start+6], meta, hashlib.sha256(raw).hexdigest()


def update(left, right, output, dry_run=False):
    left, right, output = (Path(p).expanduser().resolve() for p in (left, right, output))
    if output in (left, right):
        raise ValueError('Output must not overwrite an input calibration')
    lv, lm, lh = read_leg(left, 'left')
    rv, rm, rh = read_leg(right, 'right')
    merged = dict(position_offsets=lv+rv, left_leg_tuner=lm, right_leg_tuner=rm,
                  calibration_sources=dict(left=str(left), right=str(right),
                      left_sha256=lh, right_sha256=rh,
                      merged_utc=datetime.now(timezone.utc).isoformat(),
                      selection='left indices 0:6 from left file; right indices 6:12 from right file'))
    payload = yaml.safe_dump(merged, sort_keys=False).encode()
    print(f'Left source:  {left}\nRight source: {right}\nOutput:       {output}')
    print('Offsets in degrees (values are saved in radians):')
    for side, values in [('left', lv), ('right', rv)]:
        for name, value in zip(NAMES, values):
            print(f'  {side:5} {name:12} {math.degrees(value):+10.4f}')
    if dry_run:
        print('PREVIEW ONLY: nothing written.')
        return merged
    # All inputs have been validated before creating or replacing anything.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.calibration_', delete=False) as f:
        temporary = Path(f.name)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    try:
        if output.exists():
            old = output.read_bytes()
            version = 1
            while True:
                backup = output.with_name(f'{output.stem}.backup_{version}{output.suffix}')
                try:
                    with backup.open('xb') as f:
                        f.write(old)
                        f.flush()
                        os.fsync(f.fileno())
                    break
                except FileExistsError:
                    version += 1
            print(f'Backup:       {backup}')
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print('UPDATED. Restart the controller/preflight to load these offsets. No motor commands sent.')
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-dir', type=Path, default=Path.cwd())
    parser.add_argument('--left', type=Path)
    parser.add_argument('--right', type=Path)
    parser.add_argument('--output', type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    directory = args.calibration_dir.expanduser().resolve()
    left = args.left or latest(directory, 'left')
    right = args.right or latest(directory, 'right')
    update(left, right, args.output, args.dry_run)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(f'ERROR: {exc}')
