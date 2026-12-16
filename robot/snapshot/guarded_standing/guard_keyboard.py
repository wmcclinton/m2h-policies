import os
import sys
import select
import termios
import tty
import time
import logging

class Keyboard:
    """Discard ANSI escape sequences, including sequences split across reads."""
    def __init__(self):
        self.state = 'normal'

    def decode(self, data):
        commands = ''
        for byte in data:
            if self.state == 'osc':
                if byte == 7:
                    self.state = 'normal'
                elif byte == 27:
                    self.state = 'osc_escape'
                continue
            if self.state == 'osc_escape':
                self.state = 'normal' if byte == 92 else 'osc'
                continue
            if self.state in ('csi', 'ss3'):
                if 0x40 <= byte <= 0x7e:
                    self.state = 'normal'
                continue
            if self.state == 'escape':
                self.state = 'normal'
                if byte in (91, 79, 93):
                    self.state = {91: 'csi', 79: 'ss3', 93: 'osc'}[byte]
                    continue
            if byte == 27:
                self.state = 'escape'
            elif chr(byte).lower() in 'irqx':
                commands += chr(byte).lower()
        return commands

    def poll(self, timeout=0):
        if not select.select([sys.stdin], [], [], timeout)[0]:
            return ''
        data = os.read(sys.stdin.fileno(), 64)
        logging.info('Terminal bytes: %r', data)
        if not data:
            raise EOFError('Terminal input closed (EOF)')
        return self.decode(data)


def keyboard_test():
    if not sys.stdin.isatty():
        raise RuntimeError('Use an interactive terminal')
    saved = termios.tcgetattr(sys.stdin)
    keyboard = Keyboard()
    try:
        tty.setcbreak(sys.stdin.fileno())
        print('KEYBOARD TEST ONLY: no robot imports, CAN, serial or motor commands.')
        print('Press i, then arrow keys, then q. Arrows are ignored. Ends after 30 seconds.')
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            keys = keyboard.poll(0.1)
            if keys:
                print(f'Keys recognized: {keys!r}', flush=True)
            if 'q' in keys or 'x' in keys:
                logging.info('EXIT: keyboard stop %r', keys)
                print('EXIT: keyboard stop')
                return
        logging.info('EXIT: keyboard test reached 30 seconds')
        print('EXIT: keyboard test reached 30 seconds')
    except BaseException as exc:
        logging.exception('EXIT: %s', type(exc).__name__)
        raise
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, saved)

