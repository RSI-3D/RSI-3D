"""Length-delimited binary handoff. No worker-supplied Python is loaded by the host."""

import json
import struct


def take(link, size):
    buf = bytearray(size)
    target = memoryview(buf)
    while target:
        n = link.recv_into(target)
        if n == 0:
            raise EOFError("Disconnected worker")
        target = target[n:]
    return buf


def send(link, blob):
    link.sendall(struct.pack("!Q", len(blob)))
    link.sendall(blob)


def recv(link, maximum):
    (size,) = struct.unpack("!Q", take(link, 8))
    if not 0 < size <= maximum:
        raise ValueError("Bad transfer length")
    return take(link, size)


def message(link, data):
    send(link, json.dumps(data, allow_nan=False).encode())


def get(link):
    return json.loads(recv(link, 256 * 1024))


def expect(link, token):
    if take(link, len(token)) != token:
        raise ValueError("Invalid worker handshake")
