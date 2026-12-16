"""Check whether the Berkeley Humanoid Lite leg CAN buses are swapped.

This script only sends Recoil ping frames. It does not enable the motors or
change controller configuration.
"""

import argparse
import sys

import berkeley_humanoid_lite_lowlevel.recoil as recoil


LEFT_IDS = (1, 3, 5, 7, 11, 13)
RIGHT_IDS = (2, 4, 6, 8, 12, 14)


def probe(channel: str, timeout: float) -> set[int]:
    """Return the expected leg IDs that answer on one CAN interface."""
    bus = recoil.Bus(channel=channel, bitrate=1_000_000)
    responding: set[int] = set()
    try:
        for device_id in LEFT_IDS + RIGHT_IDS:
            if bus.ping(device_id, timeout=timeout):
                responding.add(device_id)
    finally:
        bus.stop()
    return responding


def format_ids(ids: set[int]) -> str:
    return ", ".join(str(device_id) for device_id in sorted(ids)) or "none"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Detect correct or swapped lower-body CAN interfaces."
    )
    parser.add_argument("--left-interface", default="can0")
    parser.add_argument("--right-interface", default="can1")
    parser.add_argument("--timeout", type=float, default=0.1)
    args = parser.parse_args()

    try:
        first = probe(args.left_interface, args.timeout)
        second = probe(args.right_interface, args.timeout)
    except Exception as error:
        print(f"CAN probe failed: {error}", file=sys.stderr)
        return 1

    left = set(LEFT_IDS)
    right = set(RIGHT_IDS)

    first_left = first & left
    first_right = first & right
    second_left = second & left
    second_right = second & right

    print(f"{args.left_interface}: responding IDs:  {format_ids(first)}")
    print(f"{args.right_interface}: responding IDs: {format_ids(second)}")

    correct_score = len(first_left) + len(second_right)
    swapped_score = len(first_right) + len(second_left)

    if correct_score == 12 and swapped_score == 0:
        print("RESULT: CORRECT — can0/left and can1/right match humanoid.py")
        return 0

    if swapped_score == 12 and correct_score == 0:
        print("RESULT: SWAPPED — exchange the adapters or swap the bus names in humanoid.py")
        return 2

    if correct_score > 0 and swapped_score == 0:
        print("RESULT: PARTIALLY CORRECT — interfaces are oriented correctly, but some controllers are missing")
        print(f"Missing left IDs:  {format_ids(left - first_left)}")
        print(f"Missing right IDs: {format_ids(right - second_right)}")
        return 1

    if swapped_score > 0 and correct_score == 0:
        print("RESULT: PARTIALLY SWAPPED — detected legs are on the opposite interfaces")
        print(f"Missing left IDs:  {format_ids(left - second_left)}")
        print(f"Missing right IDs: {format_ids(right - first_right)}")
        return 2

    if not first and not second:
        print("RESULT: NO CONTROLLERS FOUND — check CAN power, bitrate, wiring, and interface state")
        return 1

    print("RESULT: MIXED/AMBIGUOUS — IDs from both legs appear on an unexpected interface")
    print("Check cabling and duplicate/misassigned controller IDs before enabling motors.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
