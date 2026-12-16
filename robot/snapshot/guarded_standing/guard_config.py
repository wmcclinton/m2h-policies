from pathlib import Path
import numpy as np
import yaml

FORMULA = "q_rad = direction * measured_position_rad - offset_rad"
LABELS = ("hip_roll","hip_yaw","hip_pitch","knee_pitch","ankle_pitch","ankle_roll")
NAMES = [f"leg_{side}_{name}_joint" for side in ("left","right") for name in LABELS]

def load_calibration(path):
    doc = yaml.safe_load(path.read_text())
    offsets = np.asarray(doc['position_offsets'], dtype=float)
    if offsets.shape != (12,) or not np.isfinite(offsets).all():
        raise ValueError('Calibration must provide 12 finite radian offsets.')
    mapping = []
    for side, start in [('left',0),('right',6)]:
        meta = doc[f'{side}_leg_tuner']
        if meta.get('units') != 'radians' or meta.get('formula') != FORMULA:
            raise ValueError(f'{side}: invalid calibration units/formula')
        channel = meta['can_channel']
        if channel != ('can0' if side == 'left' else 'can1'):
            raise ValueError(f'{side}: expected can0/can1 routing, found {channel}')
        entries = meta['joint_mapping']
        if len(entries) != 6:
            raise ValueError(f'{side}: expected six joint mappings')
        for expected, entry in zip(range(start,start+6), entries):
            name, motor, sign, index = entry
            if name != NAMES[expected] or index != expected or sign not in (-1,1):
                raise ValueError(f'Unexpected joint order/sign/index: {entry}')
            if not isinstance(motor,int) or not 1 <= motor <= 127:
                raise ValueError(f'Invalid CAN ID: {motor}')
            mapping.append((channel,motor,sign,index,name))
    if len({(m[0],m[1]) for m in mapping}) != 12:
        raise ValueError('Duplicate CAN IDs on the same bus')
    return offsets, mapping


def confirmed_calibration(path):
    offsets, mapping = load_calibration(path)
    expected_ids=[3,1,5,7,11,13,4,2,6,8,12,14]
    expected_signs=[-1,1,-1,-1,-1,1,-1,1,1,1,1,-1]
    if [row[1] for row in mapping]!=expected_ids or [row[2] for row in mapping]!=expected_signs:
        raise ValueError('Calibration mapping differs from the user-confirmed hardware IDs/signs')
    return offsets, mapping
