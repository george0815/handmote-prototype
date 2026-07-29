"""DSU / CemuHook UDP motion server.

Dolphin (Controllers → Alternate Input Sources) polls this as a client:
it sends ListPorts every second and PadDataRequest to subscribe; we stream
100-byte PadData packets back at a fixed rate. Wire format cribbed from
Dolphin's Source/Core/InputCommon/ControllerInterface/DualShockUDPClient/
DualShockUDPProto.h (packed little-endian, CRC32 over the message with the
CRC field zeroed, protocol version 1001).

Axis conventions (per Dolphin's client mapping):
    accel (g):     up = -Y   left = +X   forward = +Z
    gyro (deg/s):  pitch up, yaw right, roll right are positive
"""

import socket
import struct
import threading
import time
import zlib

PROTOCOL_VERSION = 1001
SERVER_UID = 0x48414E44  # "HAND"
MAC = bytes((0x00, 0x48, 0x4D, 0x54, 0x00, 0x01))
CLIENT_TIMEOUT_S = 5.0

MSG_VERSION = 0x100000
MSG_PORTS = 0x100001
MSG_DATA = 0x100002

HEADER = struct.Struct("<4sHHII")  # magic, version, length, crc32, uid

PORTINFO_TAIL = struct.Struct("<IBBBB6sBB")
PADDATA_TAIL = struct.Struct(
    "<I"        # message type
    "BBBB6sB"   # pad id, state, model, connection, mac, battery
    "B"         # active
    "I"         # hid packet counter
    "BBBB"      # buttons1, buttons2, ps, touch-button
    "BBBB"      # left stick x/y(inv), right stick x/y(inv)
    "BBBB"      # analog dpad L D R U
    "BBBB"      # analog square cross circle triangle
    "BBBB"      # analog r1 l1, trigger r2 l2
    "BBhh"      # touch 1
    "BBhh"      # touch 2
    "Q"         # accelerometer timestamp (us)
    "ffffff"    # accel x y z (g), gyro pitch yaw roll (deg/s)
)


def _packet(magic, tail):
    header = HEADER.pack(magic, PROTOCOL_VERSION, len(tail), 0, SERVER_UID)
    crc = zlib.crc32(header + tail)
    return HEADER.pack(magic, PROTOCOL_VERSION, len(tail), crc, SERVER_UID) + tail


class DSUServer:
    """sample_fn() -> (ax, ay, az, gpitch, gyaw, groll) is called on the
    sender thread at `rate` Hz — keep it cheap and thread-safe."""

    def __init__(self, sample_fn, host="127.0.0.1", port=26760, rate=100):
        self.sample_fn = sample_fn
        self.rate = rate
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((host, port))
        self._sock.settimeout(0.5)
        self._clients = {}  # addr -> expiry time
        self._lock = threading.Lock()
        self._counter = 0
        self._t0 = time.monotonic()
        self._running = True
        self._rx = threading.Thread(target=self._recv_loop, daemon=True)
        self._tx = threading.Thread(target=self._send_loop, daemon=True)
        self._rx.start()
        self._tx.start()

    @property
    def client_count(self):
        now = time.monotonic()
        with self._lock:
            return sum(1 for exp in self._clients.values() if exp > now)

    def _recv_loop(self):
        while self._running:
            try:
                data, addr = self._sock.recvfrom(128)
            except socket.timeout:
                continue
            except OSError:
                return
            if len(data) < HEADER.size + 4 or data[:4] != b"DSUC":
                continue
            (msg_type,) = struct.unpack_from("<I", data, HEADER.size)
            if msg_type == MSG_VERSION:
                tail = struct.pack("<IHxx", MSG_VERSION, PROTOCOL_VERSION)
                self._sock.sendto(_packet(b"DSUS", tail), addr)
            elif msg_type == MSG_PORTS:
                (count,) = struct.unpack_from("<I", data, HEADER.size + 4)
                ids = data[HEADER.size + 8:HEADER.size + 8 + min(count, 4)]
                for pad_id in ids:
                    connected = pad_id == 0
                    tail = PORTINFO_TAIL.pack(
                        MSG_PORTS, pad_id,
                        2 if connected else 0,   # state: connected
                        2 if connected else 0,   # model: full gyro
                        1 if connected else 0,   # connection: usb
                        MAC if connected else bytes(6),
                        5 if connected else 0,   # battery: full
                        0)
                    self._sock.sendto(_packet(b"DSUS", tail), addr)
            elif msg_type == MSG_DATA:
                with self._lock:
                    self._clients[addr] = time.monotonic() + CLIENT_TIMEOUT_S

    def _send_loop(self):
        period = 1.0 / self.rate
        next_t = time.monotonic()
        while self._running:
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
            now = time.monotonic()
            with self._lock:
                dead = [a for a, exp in self._clients.items() if exp < now]
                for a in dead:
                    del self._clients[a]
                targets = list(self._clients)
            if not targets:
                continue
            ax, ay, az, gp, gy, gr = self.sample_fn()
            self._counter += 1
            tail = PADDATA_TAIL.pack(
                MSG_DATA,
                0, 2, 2, 1, MAC, 5,          # pad 0, connected, full gyro, usb
                1,                            # active
                self._counter,
                0, 0, 0, 0,                   # no buttons
                128, 128, 128, 128,           # sticks centered
                0, 0, 0, 0,
                0, 0, 0, 0,
                0, 0, 0, 0,
                0, 0, 0, 0,                   # no touches
                0, 0, 0, 0,
                int((now - self._t0) * 1e6),
                ax, ay, az, gp, gy, gr)
            pkt = _packet(b"DSUS", tail)
            for addr in targets:
                try:
                    self._sock.sendto(pkt, addr)
                except OSError:
                    pass

    def close(self):
        self._running = False
        self._sock.close()
        self._rx.join(1)
        self._tx.join(1)
