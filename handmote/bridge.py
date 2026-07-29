"""UDP bridge to the dolphin-handmote fork's HandTracking backend.

Sends one 24-byte packet per camera frame to 127.0.0.1:26762. Layout
(little-endian) mirrors BridgePacket in
Source/Core/InputCommon/ControllerInterface/HandTracking/HandTracking.cpp:

    u32   magic 'HMT1'
    float x, y      pointer 0..1
    float roll      palm roll, rad
    float pitch     palm pitch, rad
    u32   flags     see FLAG_* below
"""

import socket
import struct

MAGIC = 0x31544D48  # 'HMT1' little-endian
PACKET = struct.Struct("<IffffI")

FLAG_PINCH = 1 << 0
FLAG_MPINCH = 1 << 1
FLAG_FIST = 1 << 2
FLAG_SHAKE = 1 << 3
FLAG_TRACKING = 1 << 4
SWING_FLAGS = {
    "UP": 1 << 5,
    "DOWN": 1 << 6,
    "LEFT": 1 << 7,
    "RIGHT": 1 << 8,
    "FWD": 1 << 9,
    "BACK": 1 << 10,
}


class Bridge:
    def __init__(self, host="127.0.0.1", port=26762):
        self._addr = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, x, y, roll, pitch, *, tracking, pinch=False, mpinch=False,
             fist=False, shake=False, swing_dir=None):
        flags = 0
        if pinch:
            flags |= FLAG_PINCH
        if mpinch:
            flags |= FLAG_MPINCH
        if fist:
            flags |= FLAG_FIST
        if shake:
            flags |= FLAG_SHAKE
        if tracking:
            flags |= FLAG_TRACKING
        if swing_dir:
            flags |= SWING_FLAGS.get(swing_dir, 0)
        self._sock.sendto(
            PACKET.pack(MAGIC, float(x), float(y), float(roll), float(pitch),
                        flags), self._addr)

    def close(self):
        self._sock.close()
