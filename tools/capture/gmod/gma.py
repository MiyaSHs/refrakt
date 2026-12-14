# SPDX-License-Identifier: MIT-0
"""Minimal Garry's Mod .gma reader / extractor (also LZMA-compressed legacy workshop .bin).

    python3 -I gma.py list  FILE.gma
    python3 -I gma.py extract FILE.gma OUT_DIR [--only-ext mdl,vvd,...]

Paths are lower-cased and sanitised (no absolute paths, no '..'): the archives are untrusted.
Format: "GMAD", u8 version, u64 steamid, u64 timestamp, [version > 1: NUL-terminated strings
until an empty one], name, description, author (NUL-terminated), i32 addon version, then entries
(u32 index != 0, path, i64 size, u32 crc) closed by u32 0, then the file bodies in entry order.
"""
import io
import lzma
import os
import struct
import sys


def _cstr(f):
    b = bytearray()
    while True:
        c = f.read(1)
        if not c or c == b"\0":
            return b.decode("utf-8", "replace")
        b += c


def open_gma(path):
    data = open(path, "rb").read()
    if data[:4] != b"GMAD":
        try:  # legacy workshop .bin: LZMA "alone" stream (some lack the end marker: use the header size)
            size = struct.unpack("<Q", data[5:13])[0]
            dec = lzma.LZMADecompressor(lzma.FORMAT_ALONE)
            data = dec.decompress(data, max_length=size if size != 2**64 - 1 else -1)
        except lzma.LZMAError:
            raise ValueError(f"{path}: not a GMA")
        if data[:4] != b"GMAD":
            raise ValueError(f"{path}: not a GMA after LZMA")
    return io.BytesIO(data)


def read_header(f):
    f.read(4)
    ver = f.read(1)[0]
    f.read(16)
    if ver > 1:
        while _cstr(f):
            pass
    name, desc, author = _cstr(f), _cstr(f), _cstr(f)
    f.read(4)
    entries = []
    while True:
        (idx,) = struct.unpack("<I", f.read(4))
        if idx == 0:
            break
        p = _cstr(f)
        size, _crc = struct.unpack("<qI", f.read(12))
        entries.append((p, size))
    return {"name": name, "author": author, "desc": desc}, entries, f.tell()


def safe_rel(p):
    p = p.replace("\\", "/").lower()
    parts = [x for x in p.split("/") if x not in ("", ".")]
    if not parts or any(x == ".." for x in parts) or ":" in parts[0]:
        return None
    return "/".join(parts)


def extract(path, out, only_ext=None):
    f = open_gma(path)
    info, entries, off = read_header(f)
    buf = f.getbuffer()
    out_real = os.path.realpath(out)
    n = 0
    for p, size in entries:
        rel = safe_rel(p)
        body = buf[off:off + size]
        off += size
        if rel is None or (only_ext and rel.rsplit(".", 1)[-1] not in only_ext):
            continue
        dst = os.path.realpath(os.path.join(out, rel))
        if not dst.startswith(out_real + os.sep):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as fo:
            fo.write(body)
        n += 1
    return info, n


def main():
    cmd, path = sys.argv[1], sys.argv[2]
    if cmd == "list":
        info, entries, _ = read_header(open_gma(path))
        print(info["name"], "by", info["author"])
        for p, s in entries:
            print(s, p)
    elif cmd == "extract":
        only = None
        if "--only-ext" in sys.argv:
            only = set(sys.argv[sys.argv.index("--only-ext") + 1].split(","))
        info, n = extract(path, sys.argv[3], only)
        print(f"{info['name']}: {n} files")


if __name__ == "__main__":
    main()
