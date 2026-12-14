# SPDX-License-Identifier: MIT-0
"""Print modules and each thread's RIP (module+offset) of a Windows minidump: minidump_threads.py FILE.dmp"""
import struct, sys
d = open(sys.argv[1], 'rb').read()
sig, ver, n, rva = struct.unpack_from('<4sIII', d, 0)
streams = {}
for i in range(n):
    t, size, r = struct.unpack_from('<III', d, rva + 12 * i)
    streams[t] = (size, r)
mods = []
if 4 in streams:
    _, r = streams[4]
    cnt, = struct.unpack_from('<I', d, r)
    for i in range(cnt):
        o = r + 4 + i * 108
        base, size = struct.unpack_from('<QI', d, o)
        nrva, = struct.unpack_from('<I', d, o + 20)
        ln, = struct.unpack_from('<I', d, nrva)
        name = d[nrva + 4:nrva + 4 + ln].decode('utf-16le')
        mods.append((base, size, name))
def where(a):
    for b, s, nm in mods:
        if b <= a < b + s: return f"{nm.split(chr(92))[-1]}+0x{a-b:X}"
    return "?"
if 6 in streams:
    _, r = streams[6]
    tid, = struct.unpack_from('<I', d, r)
    code, flags, rec, addr, np = struct.unpack_from('<IIQQI', d, r + 8)
    info = struct.unpack_from('<4Q', d, r + 8 + 32)
    print(f"thread {tid} code 0x{code:08X} at 0x{addr:X} = {where(addr)} params {[hex(x) for x in info[:np]]}")
    # context: rip/rsp
    csize, crva = struct.unpack_from('<II', d, r + 8 + 152)
    rsp, = struct.unpack_from('<Q', d, crva + 0x98); rip, = struct.unpack_from('<Q', d, crva + 0xF8)
    print(f"rip {where(rip)} rsp 0x{rsp:X}")
    # scan stack memory for return addresses into modules
    if 5 in streams:
        _, mr = streams[5]
        cnt, = struct.unpack_from('<I', d, mr)
        for i in range(cnt):
            start, = struct.unpack_from('<Q', d, mr + 4 + i * 16)
            sz, drva = struct.unpack_from('<II', d, mr + 4 + i * 16 + 8)
            if start <= rsp < start + sz:
                off = rsp - start; seen = 0
                for k in range(off, min(sz, off + 0x800), 8):
                    v, = struct.unpack_from('<Q', d, drva + k)
                    w = where(v)
                    if w != "?" and seen < 25:
                        print("  stack", w); seen += 1
for b, s, nm in mods:
    if any(k in nm.lower() for k in ("framewarp", "dxgi", "cyberpunk2077.exe")): print(f"module {nm} 0x{b:X} size 0x{s:X}")
print("streams", sorted(streams))
mem = []
if 5 in streams:
    _, mr = streams[5]
    cnt, = struct.unpack_from('<I', d, mr)
    for i in range(cnt):
        start, = struct.unpack_from('<Q', d, mr + 4 + i * 16)
        sz, drva = struct.unpack_from('<II', d, mr + 4 + i * 16 + 8)
        mem.append((start, sz, drva))
if 3 in streams:
    _, r = streams[3]
    cnt, = struct.unpack_from('<I', d, r)
    for i in range(cnt):
        o = r + 4 + i * 48
        tid, = struct.unpack_from('<I', d, o)
        sstart, = struct.unpack_from('<Q', d, o + 24)
        ssz, srva = struct.unpack_from('<II', d, o + 32)
        csz, crva = struct.unpack_from('<II', d, o + 40)
        rip, = struct.unpack_from('<Q', d, crva + 0xF8); rsp, = struct.unpack_from('<Q', d, crva + 0x98)
        frames = []
        if sstart <= rsp < sstart + ssz:
            for k in range(rsp - sstart, min(ssz, rsp - sstart + 0x3000), 8):
                v, = struct.unpack_from('<Q', d, srva + k)
                w = where(v)
                if w != "?" and ("FrameWarp" in w or "Cyberpunk" in w or "dxgi" in w):
                    frames.append(w)
        if True:
            print(f"thread {tid} rip {where(rip)}"); [print("   ", f) for f in frames[:12]]
