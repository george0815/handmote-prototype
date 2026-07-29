"""Output backends that Dolphin can bind to.

UinputPad — virtual absolute-axis gamepad via /dev/uinput. Dolphin's evdev
backend sees it as "Handmote". Needs write access to /dev/uinput (udev rule,
see README).

PipePad — Dolphin's Linux pipe input backend: a FIFO in
~/.local/share/dolphin-emu/Pipes/. Zero permissions needed, but axes only
exist as GameCube-style names (MAIN X/Y works fine for Wiimote IR too).
Protocol (Source/Core/InputCommon/ControllerInterface/Pipes/Pipes.cpp):
    SET MAIN <x> <y>        x,y in 0..1
    PRESS A / RELEASE A     buttons: A B X Y Z START L R D_*
"""

import errno
import os


class BasePad:
    def set_pointer(self, x, y):  # x, y in 0..1
        raise NotImplementedError

    def set_button(self, name, pressed):
        """name in {"A", "B"} or a motion event: SW_UP/DOWN/LEFT/RIGHT/
        FWD/BACK, SHAKE — bound to Dolphin's Motion Simulation groups,
        which synthesize the full arc-shaped accel games check for."""
        raise NotImplementedError

    def set_tilt(self, roll, pitch):  # -1..1 each, 0 = level
        raise NotImplementedError

    def close(self):
        pass


class NullPad(BasePad):
    def set_pointer(self, x, y):
        pass

    def set_button(self, name, pressed):
        pass

    def set_tilt(self, roll, pitch):
        pass


class UinputPad(BasePad):
    AXIS_MAX = 32767

    def __init__(self):
        from evdev import UInput, AbsInfo, ecodes as e

        self._e = e
        absinfo = AbsInfo(
            value=self.AXIS_MAX // 2, min=0, max=self.AXIS_MAX,
            fuzz=0, flat=0, resolution=0,
        )
        cap = {
            e.EV_ABS: [(e.ABS_X, absinfo), (e.ABS_Y, absinfo),
                       (e.ABS_RX, absinfo), (e.ABS_RY, absinfo)],
            e.EV_KEY: [e.BTN_SOUTH, e.BTN_EAST, e.BTN_START,
                       e.BTN_NORTH, e.BTN_WEST, e.BTN_TL, e.BTN_TR,
                       e.BTN_TL2, e.BTN_TR2, e.BTN_MODE],
        }
        self._btn = {"A": e.BTN_SOUTH, "B": e.BTN_EAST, "START": e.BTN_START,
                     "SW_UP": e.BTN_NORTH, "SW_DOWN": e.BTN_WEST,
                     "SW_LEFT": e.BTN_TL, "SW_RIGHT": e.BTN_TR,
                     "SW_FWD": e.BTN_TL2, "SW_BACK": e.BTN_TR2,
                     "SHAKE": e.BTN_MODE}
        self._ui = UInput(cap, name="Handmote", vendor=0x1209, product=0x4841)

    def set_pointer(self, x, y):
        e = self._e
        self._ui.write(e.EV_ABS, e.ABS_X, int(x * self.AXIS_MAX))
        self._ui.write(e.EV_ABS, e.ABS_Y, int(y * self.AXIS_MAX))
        self._ui.syn()

    def set_button(self, name, pressed):
        e = self._e
        self._ui.write(e.EV_KEY, self._btn[name], 1 if pressed else 0)
        self._ui.syn()

    def set_tilt(self, roll, pitch):
        e = self._e
        self._ui.write(e.EV_ABS, e.ABS_RX,
                       int((roll + 1.0) / 2.0 * self.AXIS_MAX))
        self._ui.write(e.EV_ABS, e.ABS_RY,
                       int((pitch + 1.0) / 2.0 * self.AXIS_MAX))
        self._ui.syn()

    def close(self):
        self._ui.close()


class PipePad(BasePad):
    def __init__(self, name="handmote"):
        flatpak_data = os.path.expanduser(
            "~/.var/app/org.DolphinEmu.dolphin-emu/data/dolphin-emu")
        if os.path.isdir(flatpak_data):
            pipes_dir = os.path.join(flatpak_data, "Pipes")
        else:
            pipes_dir = os.path.expanduser("~/.local/share/dolphin-emu/Pipes")
        os.makedirs(pipes_dir, exist_ok=True)
        self.path = os.path.join(pipes_dir, name)
        if not os.path.exists(self.path):
            os.mkfifo(self.path)
        self._fd = None

    def _write(self, line):
        # A FIFO with no reader raises ENXIO on open / EPIPE on write;
        # keep retrying silently until Dolphin attaches.
        if self._fd is None:
            try:
                self._fd = os.open(self.path, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as ex:
                if ex.errno == errno.ENXIO:
                    return False
                raise
        try:
            os.write(self._fd, line.encode())
            return True
        except OSError as ex:
            if ex.errno in (errno.EPIPE, errno.EAGAIN):
                if ex.errno == errno.EPIPE:
                    os.close(self._fd)
                    self._fd = None
                return False
            raise

    # motion events mapped onto the pipe protocol's fixed button set
    BTN_MAP = {"SW_UP": "X", "SW_DOWN": "Y", "SW_LEFT": "L",
               "SW_RIGHT": "R", "SW_FWD": "Z", "SW_BACK": "D_DOWN",
               "SHAKE": "D_UP"}

    @property
    def connected(self):
        return self._fd is not None

    def set_pointer(self, x, y):
        self._write(f"SET MAIN {x:.4f} {y:.4f}\n")

    def set_button(self, name, pressed):
        name = self.BTN_MAP.get(name, name)
        self._write(f"{'PRESS' if pressed else 'RELEASE'} {name}\n")

    def set_tilt(self, roll, pitch):
        self._write(f"SET C {(roll + 1) / 2:.4f} {(pitch + 1) / 2:.4f}\n")

    def close(self):
        if self._fd is not None:
            os.close(self._fd)


def make_pad(backend: str) -> BasePad:
    if backend == "uinput":
        return UinputPad()
    if backend == "pipe":
        return PipePad()
    return NullPad()
