
#!/usr/bin/env python3

import argparse
import subprocess
import sys
from pathlib import Path


def ping_motor(ping_script, channel, motor_id, timeout):
    cmd = [
        sys.executable,
        str(ping_script),
        "-c",
        channel,
        "--id",
        str(motor_id),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        output = (result.stdout + result.stderr).strip()

        if result.returncode == 0 and "Motor is online" in output:
            return True, output

        return False, output

    except subprocess.TimeoutExpired:
        return False, "Timeout"


def main():
    parser = argparse.ArgumentParser(
        description="Check which CAN motors are online."
    )

    parser.add_argument(
        "-c",
        "--channel",
        default="can0",
        help="CAN interface, e.g. can0",
    )

    parser.add_argument(
        "--min-id",
        type=int,
        default=1,
        help="First motor ID to test",
    )

    parser.add_argument(
        "--max-id",
        type=int,
        default=20,
        help="Last motor ID to test",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=1.0,
        help="Timeout per motor in seconds",
    )

    args = parser.parse_args()

    ping_script = Path(__file__).with_name("ping.py")

    if not ping_script.exists():
        print(f"ERROR: Cannot find {ping_script}")
        sys.exit(1)

    print(f"Testing motors on {args.channel}")
    print(f"IDs {args.min_id} through {args.max_id}")
    print("-" * 40)

    online = []
    offline = []

    for motor_id in range(args.min_id, args.max_id + 1):
        ok, output = ping_motor(
            ping_script,
            args.channel,
            motor_id,
            args.timeout,
        )

        if ok:
            online.append(motor_id)
            print(f"[ONLINE ] Motor {motor_id}")
        else:
            offline.append(motor_id)
            print(f"[OFFLINE] Motor {motor_id}")

    print()
    print("=" * 40)
    print("SUMMARY")
    print("=" * 40)

    print(f"Online motors : {len(online)}")
    print(f"Offline motors: {len(offline)}")

    if online:
        print("Online IDs :", ", ".join(map(str, online)))

    if offline:
        print("Offline IDs:", ", ".join(map(str, offline)))

    if offline:
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
