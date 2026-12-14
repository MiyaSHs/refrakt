# SPDX-License-Identifier: MIT-0
"""Minimal Source RCON client for a local listen server (127.0.0.1:27015).

    TF2_RCON_PASSWORD_FILE=file python3 rcon.py "cmd 1" "cmd 2" "@sleep2" ...

Client-side console commands (cl_drawhud, spec_mode, setang, +forward) also run on
a listen server. `@sleepN` waits N seconds between commands.
"""
import os
import socket
import struct
import sys
import time


def pkt(i, t, s):
    b = struct.pack("<ii", i, t) + s.encode() + b"\0\0"
    return struct.pack("<i", len(b)) + b


def recv(s):
    n = struct.unpack("<i", s.recv(4))[0]
    d = b""
    while len(d) < n:
        d += s.recv(n - len(d))
    i, t = struct.unpack("<ii", d[:8])
    return i, t, d[8:-2].decode(errors="replace")


def main():
    pw = os.environ.get("TF2_RCON_PASSWORD") or open(os.environ["TF2_RCON_PASSWORD_FILE"]).read().strip()
    port = int(os.environ.get("TF2_RCON_PORT", "27015"))
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.sendall(pkt(1, 3, pw))
    while True:
        i, t, _ = recv(s)
        if t == 2:
            break
    if i == -1:
        sys.exit("auth failed")
    for k, cmd in enumerate(sys.argv[1:]):
        if cmd.startswith("@sleep"):
            time.sleep(float(cmd[6:]))
            continue
        s.sendall(pkt(10 + k, 2, cmd))
        s.sendall(pkt(999, 0, ""))  # empty response marks the end of this command's output
        out = ""
        while True:
            i, t, body = recv(s)
            if i == 999:
                break
            out += body
        if out.strip():
            print(out.rstrip())


if __name__ == "__main__":
    main()
