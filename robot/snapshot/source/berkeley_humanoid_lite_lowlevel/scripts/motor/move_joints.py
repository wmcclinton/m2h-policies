import math
import select
import struct
import sys
import termios
import time
import tty

import berkeley_humanoid_lite_lowlevel.recoil as recoil

P = recoil.Parameter
F = recoil.Function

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

# Conservative defaults. Holding under gravity may exceed these limits.
MOVE_KP = 20
MOVE_KD = 0.05
MOVE_TORQUE_LIMIT = 5

HOLD_KP = 10
HOLD_KD = 0.05
HOLD_TORQUE_LIMIT = 3

STEP = math.radians(5)
TRAVEL = math.radians(80)

# Stop if an uncommanded holding joint drifts this far.
HOLD_DRIFT_LIMIT = math.radians(10)
POSITION_MARGIN = math.radians(10)

# Nominal cycle period; actual rate depends on CAN replies.
PERIOD = 0.02
REPLY_TIMEOUT = 0.02
MAX_CYCLE_TIME = 0.20

# One telemetry request per interval, rotating among participants.
TELEMETRY_INTERVAL = 0.10


def finite(value, label):
    if value is None or not math.isfinite(float(value)):
        raise RuntimeError(f"Missing/invalid {label}: {value!r}")
    return float(value)


def keys_available():
    result = []
    while select.select([sys.stdin], [], [], 0)[0]:
        key = sys.stdin.read(1)
        if not key:
            raise RuntimeError("Terminal disconnected")
        result.append(key.lower())
    return result


def receive_expected(bus, node, function, size):
    deadline = time.monotonic() + REPLY_TIMEOUT

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Reply timeout: ID {node}, function {function}"
            )

        frame = bus.receive(timeout=remaining)
        if frame is None:
            raise RuntimeError(
                f"Reply timeout: ID {node}, function {function}"
            )

        if frame.device_id != node or frame.func_id != function:
            continue

        if len(frame.data) != size:
            raise RuntimeError(
                f"ID {node}: expected {size} bytes, "
                f"received {len(frame.data)}"
            )

        return frame.data


def read_parameter(bus, node, parameter, fmt):
    bus.feed(node)
    bus.transmit(
        recoil.CANFrame(
            node,
            F.RECEIVE_SDO,
            size=3,
            data=struct.pack("<BH", 0x02 << 5, parameter),
        )
    )
    data = receive_expected(bus, node, F.TRANSMIT_SDO, 4)
    return struct.unpack(fmt, data)[0]


def read_float(bus, node, parameter):
    return finite(
        read_parameter(bus, node, parameter, "<f"),
        f"ID {node}, parameter 0x{parameter:03X}",
    )


def read_integer(bus, node, parameter):
    return int(read_parameter(bus, node, parameter, "<I"))


def write_checked(bus, node, parameter, value):
    bus._write_parameter_f32(node, parameter, value)
    actual = read_float(bus, node, parameter)

    if not math.isclose(actual, value, rel_tol=1e-4, abs_tol=1e-6):
        raise RuntimeError(
            f"ID {node}: parameter 0x{parameter:03X} mismatch: "
            f"wanted {value}, received {actual}"
        )


def exchange_position(bus, node, target):
    bus.feed(node)
    bus.transmit_pdo_2(node, target, 0.0)
    data = receive_expected(bus, node, F.TRANSMIT_PDO_2, 8)
    position, velocity = struct.unpack("<ff", data)
    return (
        finite(position, f"ID {node} position"),
        finite(velocity, f"ID {node} velocity"),
    )


def verify_error(bus, node):
    error = read_integer(bus, node, P.ERROR)

    # Allow a previously latched watchdog flag.
    # Actual operating mode is checked separately.
    if error & ~0x0040:
        raise RuntimeError(f"ID {node}: fault 0x{error:04X}")

    return error


def configure_disabled_motor(bus, node, kd, torque_limit):
    # KP remains zero until every participating motor is ready.
    write_checked(bus, node, P.POSITION_CONTROLLER_POSITION_KP, 0.0)
    write_checked(bus, node, P.POSITION_CONTROLLER_POSITION_KI, 0.0)
    write_checked(bus, node, P.POSITION_CONTROLLER_VELOCITY_KP, kd)
    write_checked(
        bus, node, P.POSITION_CONTROLLER_TORQUE_LIMIT, torque_limit
    )
    write_checked(bus, node, P.POSITION_CONTROLLER_TORQUE_TARGET, 0.0)
    write_checked(bus, node, P.POSITION_CONTROLLER_VELOCITY_TARGET, 0.0)


def stop_all(bus, nodes):
    # Send stop requests to ALL participants before waiting for replies.
    for _ in range(3):
        for node in nodes:
            try:
                bus.set_mode(node, recoil.Mode.IDLE)
            except Exception as exc:
                print(f"\nID {node}: IDLE send failed: {exc}")
        time.sleep(0.02)

    unconfirmed = []
    for node in nodes:
        try:
            mode = read_integer(bus, node, P.MODE) & 0xFF
            if mode != recoil.Mode.IDLE:
                unconfirmed.append(node)
        except Exception:
            unconfirmed.append(node)

    return unconfirmed


def run_test(selected, hold_others):
    name, channel, selected_node = selected
    participants = [
        joint for joint in JOINTS
        if joint[1] == channel
        and (hold_others or joint[2] == selected_node)
    ]
    nodes = [joint[2] for joint in participants]

    print(f"\nMoving: {name} ({channel}, ID {selected_node})")
    print("Participating controllers:")
    for joint_name, _, node in participants:
        role = "MOVE" if node == selected_node else "HOLD"
        print(f"  ID {node:2d}: {joint_name:20s} {role}")

    print("\nSuspend the robot; support the leg during initialization.")
    print("All participating encoders must already be verified.")
    print("Stop every other motor-control program.")
    print("A/D: direct -/+2 degree setpoint change.")
    print("R: direct return to startup position.")
    print("Space/Q/Ctrl+C: request IDLE for every participant.")
    print("No speed ramp. Steps can cause abrupt motion.")
    print("The opposite leg is not commanded by this script.")

    if input("\nType ARM to continue: ").strip() != "ARM":
        return

    bus = recoil.Bus(channel=channel, bitrate=1_000_000)
    terminal = None
    settings_changed = False

    starts = {}
    targets = {}
    positions = {}
    modes = {}
    errors = {}
    limits = {}
    enabled = []

    try:
        # Disable the whole selected group before configuration.
        for node in nodes:
            bus.set_mode(node, recoil.Mode.IDLE)
        time.sleep(0.05)

        for joint_name, _, node in participants:
            if not bus.ping(node):
                raise RuntimeError(f"ID {node}: no ping response")

            mode = read_integer(bus, node, P.MODE) & 0xFF
            if mode != recoil.Mode.IDLE:
                raise RuntimeError(f"ID {node}: IDLE not confirmed")

            modes[node] = mode
            errors[node] = verify_error(bus, node)

            ratio = read_float(
                bus, node, P.POSITION_CONTROLLER_GEAR_RATIO
            )
            if not math.isclose(ratio, -15.0, abs_tol=0.001):
                raise RuntimeError(
                    f"ID {node}: expected ratio -15, received {ratio}"
                )

            lower = read_parameter(
                bus, node,
                P.POSITION_CONTROLLER_POSITION_LIMIT_LOWER, "<f"
            )
            upper = read_parameter(
                bus, node,
                P.POSITION_CONTROLLER_POSITION_LIMIT_UPPER, "<f"
            )

            if math.isnan(lower) or math.isnan(upper) or lower >= upper:
                raise RuntimeError(f"ID {node}: invalid position limits")

            limits[node] = (lower, upper)
            print(f"ID {node}: ready; error=0x{errors[node]:04X}")

        # Configure all motors while IDLE.
        settings_changed = True
        for node in nodes:
            moving = node == selected_node
            configure_disabled_motor(
                bus,
                node,
                MOVE_KD if moving else HOLD_KD,
                MOVE_TORQUE_LIMIT if moving else HOLD_TORQUE_LIMIT,
            )

        # Capture each hold position after configuration.
        for node in nodes:
            position = read_float(
                bus, node, P.POSITION_CONTROLLER_POSITION_MEASURED
            )
            lower, upper = limits[node]
            margin = TRAVEL if node == selected_node else 0.0

            if not lower <= position - margin <= position + margin <= upper:
                raise RuntimeError(
                    f"ID {node}: startup target conflicts with limits"
                )

            starts[node] = position
            targets[node] = position
            positions[node] = position

        # Establish targets in POSITION mode with KP still zero.
        for node in nodes:
            # Feed all previously enabled motors during setup.
            for active_node in enabled:
                bus.feed(active_node)

            bus.feed(node)
            bus.set_mode(node, recoil.Mode.POSITION)
            enabled.append(node)

            position, _ = exchange_position(bus, node, starts[node])
            if abs(position - starts[node]) > POSITION_MARGIN:
                raise RuntimeError(
                    f"ID {node}: movement during initialization"
                )

            modes[node] = read_integer(bus, node, P.MODE) & 0xFF
            if modes[node] != recoil.Mode.POSITION:
                raise RuntimeError(f"ID {node}: POSITION mode rejected")

        # Enable proportional gains after all targets are established.
        for node in nodes:
            for active_node in enabled:
                bus.feed(active_node)

            kp = MOVE_KP if node == selected_node else HOLD_KP
            write_checked(
                bus, node, P.POSITION_CONTROLLER_POSITION_KP, kp
            )

        terminal = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

        minimum = maximum = starts[selected_node]
        torque_command = None
        torque_estimate = None

        # One bounded telemetry transaction at a time.
        telemetry = []
        for node in nodes:
            telemetry.append((node, "mode", P.MODE, "<I"))
            telemetry.append((node, "error", P.ERROR, "<I"))

        telemetry.extend([
            (
                selected_node, "command",
                P.POSITION_CONTROLLER_TORQUE_SETPOINT, "<f"
            ),
            (
                selected_node, "estimate",
                P.POSITION_CONTROLLER_TORQUE_MEASURED, "<f"
            ),
        ])

        telemetry_index = 0
        next_telemetry = time.monotonic()
        next_display = 0.0

        print("\nEnabled. Space stops ALL participating motors.")
        print("Tcmd/Test refer to the selected motor.")
        print("Torque values update more slowly when holding the whole leg.\n")

        while True:
            tick = time.monotonic()
            keys = keys_available()

            if any(key in (" ", "q", "\x03") for key in keys):
                break

            if "a" in keys:
                targets[selected_node] -= STEP
            elif "d" in keys:
                targets[selected_node] += STEP
            elif "r" in keys:
                targets[selected_node] = starts[selected_node]

            targets[selected_node] = max(
                starts[selected_node] - TRAVEL,
                min(
                    starts[selected_node] + TRAVEL,
                    targets[selected_node],
                ),
            )

            for node in nodes:
                bus.feed(node)

            # Sequential request/reply exchanges avoid concurrent
            # reads competing for the same CAN socket.
            worst_hold_drift = 0.0

            for node in nodes:
                position, _ = exchange_position(bus, node, targets[node])
                positions[node] = position
                drift = abs(position - starts[node])

                if node == selected_node:
                    if drift > TRAVEL + POSITION_MARGIN:
                        raise RuntimeError(
                            f"ID {node}: outside movement envelope"
                        )
                else:
                    worst_hold_drift = max(worst_hold_drift, drift)
                    if drift > HOLD_DRIFT_LIMIT:
                        raise RuntimeError(
                            f"ID {node}: holding joint drifted "
                            f"{math.degrees(drift):.2f} degrees"
                        )

                if time.monotonic() - tick > MAX_CYCLE_TIME:
                    raise RuntimeError("Control cycle took too long")

            position = positions[selected_node]
            minimum = min(minimum, position)
            maximum = max(maximum, position)

            if tick >= next_telemetry:
                for node in nodes:
                    bus.feed(node)

                node, label, parameter, fmt = telemetry[telemetry_index]
                value = read_parameter(bus, node, parameter, fmt)

                if label == "mode":
                    modes[node] = int(value) & 0xFF
                    if modes[node] != recoil.Mode.POSITION:
                        raise RuntimeError(
                            f"ID {node}: left POSITION mode"
                        )
                elif label == "error":
                    errors[node] = int(value)
                    if errors[node] & ~0x0040:
                        raise RuntimeError(
                            f"ID {node}: fault 0x{errors[node]:04X}"
                        )
                elif label == "command":
                    torque_command = finite(value, "commanded torque")
                else:
                    torque_estimate = finite(value, "estimated torque")

                telemetry_index = (telemetry_index + 1) % len(telemetry)
                next_telemetry = time.monotonic() + TELEMETRY_INTERVAL

            if time.monotonic() - tick > MAX_CYCLE_TIME:
                raise RuntimeError("Control/telemetry cycle took too long")

            if tick >= next_display:
                tc = "--" if torque_command is None else f"{torque_command:+.3f}"
                te = "--" if torque_estimate is None else f"{torque_estimate:+.3f}"

                print(
                    f"\rpos={math.degrees(position-starts[selected_node]):+6.2f} "
                    f"cmd={math.degrees(targets[selected_node]-starts[selected_node]):+6.2f} "
                    f"span={math.degrees(maximum-minimum):5.2f}deg | "
                    f"Tcmd={tc:>7} Test={te:>7}Nm | "
                    f"hold drift={math.degrees(worst_hold_drift):5.2f}deg    ",
                    end="", flush=True,
                )
                next_display = time.monotonic() + 0.1

            time.sleep(max(0.0, PERIOD - (time.monotonic() - tick)))

    except KeyboardInterrupt:
        print("\nKeyboard stop.")
    except Exception as exc:
        print(f"\nStopped: {exc}")
    finally:
        try:
            unconfirmed = stop_all(bus, nodes)
        finally:
            try:
                if terminal is not None:
                    termios.tcsetattr(sys.stdin, termios.TCSANOW, terminal)
            finally:
                bus.stop()

        if unconfirmed:
            print(
                f"\nIDLE NOT CONFIRMED for IDs {unconfirmed}. "
                "Use the physical power disconnect."
            )
        else:
            print("\nIDLE confirmed for all participating motors.")

        if settings_changed:
            print(
                "Temporary settings remain in RAM; nothing saved to flash.\n"
                "Reload normal configuration before other control programs."
            )


def main():
    if not sys.stdin.isatty():
        print("Run this file in an interactive terminal.")
        return

    print("Single-joint movement with optional same-leg hold\n")
    for index, (name, channel, node) in enumerate(JOINTS, 1):
        print(f"{index:2}. {name:20} {channel} ID {node}")

    choice = input("\nJoint number, or Q: ").strip()
    if choice.lower() == "q":
        return

    try:
        index = int(choice) - 1
        if not 0 <= index < len(JOINTS):
            raise ValueError
    except ValueError:
        print("Invalid selection.")
        return

    answer = input(
        "Hold the other five motors on the same leg? [y/N]: "
    ).strip().lower()

    run_test(JOINTS[index], answer in ("y", "yes"))


if __name__ == "__main__":
    main()