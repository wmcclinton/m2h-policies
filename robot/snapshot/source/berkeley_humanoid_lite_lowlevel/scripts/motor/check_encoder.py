import math
import time

import berkeley_humanoid_lite_lowlevel.recoil as recoil
from berkeley_humanoid_lite_lowlevel.recoil import Parameter as P


JOINTS = [
    ("Left hip roll",     "can0", 1),
    ("Left hip yaw",      "can0", 3),
    ("Left hip pitch",    "can0", 5),
    ("Left knee pitch",   "can0", 7),
    ("Left ankle pitch",  "can0", 11),
    ("Left ankle roll",   "can0", 13),

    ("Right hip roll",    "can1", 2),
    ("Right hip yaw",     "can1", 4),
    ("Right hip pitch",   "can1", 6),
    ("Right knee pitch",  "can1", 8),
    ("Right ankle pitch", "can1", 12),
    ("Right ankle roll",  "can1", 14),
]


def test_joint(name, channel, node):
    print("\n" + "=" * 80)
    print(f"Testing: {name}")
    print(f"CAN: {channel}, ID: {node}")
    print("Move this joint slowly back and forth.")
    print("Press Ctrl+C to finish this joint.")
    print("=" * 80)

    bus = recoil.Bus(channel=channel, bitrate=1_000_000)

    minimum = None
    maximum = None
    initial = None
    previous_raw = None
    changed_samples = 0
    total_samples = 0

    cpr = None
    ratio = None

    try:
        while True:
            raw = bus._read_parameter_u32(
                node, P.ENCODER_POSITION_RAW
            )
            rotations = bus._read_parameter_i32(
                node, P.ENCODER_N_ROTATIONS
            )
            motor_position = bus._read_parameter_f32(
                node, P.ENCODER_POSITION
            )
            joint_position = bus.read_position_measured(node)
            error = bus._read_parameter_u32(node, P.ERROR)

            cpr = bus.read_encoder_cpr(node)
            ratio = bus.read_gear_ratio(node)

            if raw is None or joint_position is None:
                print(
                    "\rNo encoder response",
                    end="",
                    flush=True,
                )
                time.sleep(0.1)
                continue

            raw = int(raw) & 0xFFFF
            joint_position = float(joint_position)

            if initial is None:
                initial = joint_position
                minimum = joint_position
                maximum = joint_position

            minimum = min(minimum, joint_position)
            maximum = max(maximum, joint_position)

            if previous_raw is not None and raw != previous_raw:
                changed_samples += 1

            previous_raw = raw
            total_samples += 1

            motor_text = (
                f"{float(motor_position):+.5f}"
                if motor_position is not None
                else "None"
            )

            turns_text = (
                str(int(rotations))
                if rotations is not None
                else "None"
            )

            error_text = (
                f"0x{int(error):04X}"
                if error is not None
                else "None"
            )

            minimum_degrees = math.degrees(minimum)
            maximum_degrees = math.degrees(maximum)
            position_degrees = math.degrees(joint_position)
            span_degrees = maximum_degrees - minimum_degrees

            print(
                f"\rraw={raw:4d}  "
                f"turns={turns_text:>4s}  "
                f"motor={motor_text:>10s} rad  "
                f"joint={joint_position:+.5f} rad "
                f"({position_degrees:+7.2f} deg)  "
                f"range=[{minimum_degrees:+7.2f}, "
                f"{maximum_degrees:+7.2f}] deg  "
                f"span={span_degrees:6.2f} deg  "
                f"error={error_text}",
                end="",
                flush=True,
            )

            time.sleep(0.05)

    except KeyboardInterrupt:
        print()

    finally:
        bus.stop()

    if total_samples == 0:
        status = "NO RESPONSE"
    elif changed_samples == 0:
        status = "FROZEN"
    elif math.degrees(maximum - minimum) < 0.5:
        status = "VERY SMALL MOVEMENT"
    else:
        status = "PASS"

    print("\nResult")
    print("-" * 50)
    print(f"Joint:          {name}")
    print(f"CAN and ID:     {channel}, ID {node}")
    print(f"Status:         {status}")

    if minimum is not None:
        print(
            f"Minimum:        {minimum:+.6f} rad "
            f"({math.degrees(minimum):+.3f} deg)"
        )
        print(
            f"Maximum:        {maximum:+.6f} rad "
            f"({math.degrees(maximum):+.3f} deg)"
        )
        print(
            f"Observed range: {maximum - minimum:.6f} rad "
            f"({math.degrees(maximum - minimum):.3f} deg)"
        )

    print(f"Encoder CPR:    {cpr}")
    print(f"Gear ratio:     {ratio}")
    print("-" * 50)


def main():
    while True:
        print("\nSelect a joint:\n")

        for index, (name, channel, node) in enumerate(JOINTS, start=1):
            print(
                f"{index:2d}. {name:20s} "
                f"({channel}, ID {node})"
            )

        print(" q. Quit")
        selection = input("\nSelection: ").strip().lower()

        if selection in ("q", "quit", "exit"):
            break

        try:
            index = int(selection) - 1
        except ValueError:
            print("Invalid selection.")
            continue

        if not 0 <= index < len(JOINTS):
            print("Invalid selection.")
            continue

        test_joint(*JOINTS[index])


if __name__ == "__main__":
    main()