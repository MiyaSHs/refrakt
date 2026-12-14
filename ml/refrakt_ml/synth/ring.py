# SPDX-License-Identifier: MIT-0
"""Shared-memory frame ring: the synthetic studio renders straight into RAM, a trainer reads (no disk).

Layout (one POSIX shm segment /dev/shm/<name>, plus a lock file /dev/shm/<name>.lock for state changes):
  header  64 B: magic 'RFKRING1', slots, w, h, closed flag, frames written, frames dropped
  per slot (fixed size): state int32 (0 empty, 1 writing, 2 ready, 3 reading), meta length int32, seq int64,
           rgb uint8 HxWx3 (post applied, final pixels), inv float32 HxW (1 / view z, 0 = nothing drawn; every
           pixel is drawn in studio scenes), mask uint8 HxW (0 backdrop, 1..n characters), meta JSON (<= 16 KB,
           the same record as a dataset meta.jsonl line)
Producer: `python -m refrakt_ml.synth.studio online --name refrakt-synth --slots 256 [--overwrite]`.
Consumer (trainer side): `r = Ring.attach("refrakt-synth"); s = r.get(timeout=1.0)` -> dict or None.
Each frame is handed out once (oldest ready first). With --overwrite the producer drops the oldest unread frame
when the ring is full (`dropped` counter); otherwise it waits for the reader.
1024x576: ~2.9 MB per slot -> 256 slots ~ 740 MB of RAM.
"""
import fcntl
import json
import os
import struct
import time
from multiprocessing import resource_tracker, shared_memory

import numpy as np

MAGIC = b"RFKRING1"
HDR = 64
SLOT_HDR = 16
META_MAX = 16384
EMPTY, WRITING, READY, READING = 0, 1, 2, 3


class Ring:
    def __init__(self, shm, owner):
        self.shm, self.owner = shm, owner
        b = shm.buf
        if bytes(b[:8]) != MAGIC:
            raise RuntimeError("not a refrakt ring")
        self.slots, self.w, self.h = struct.unpack_from("<iii", b, 8)
        self.n_rgb, self.n_inv, self.n_mask = self.w * self.h * 3, self.w * self.h * 4, self.w * self.h
        self.slot_size = SLOT_HDR + self.n_rgb + self.n_inv + self.n_mask + META_MAX
        self.lock_path = "/dev/shm/" + shm.name.lstrip("/") + ".lock"
        self.lockf = open(self.lock_path, "a+")

    # -------------------------------------------------------------- open / close
    @classmethod
    def create(cls, name, slots, w, h):
        size = HDR + slots * (SLOT_HDR + w * h * 6 + META_MAX)
        try:
            old = shared_memory.SharedMemory(name=name)
            old.close()
            old.unlink()
        except FileNotFoundError:
            pass
        shm = shared_memory.SharedMemory(name=name, create=True, size=size)
        shm.buf[:HDR] = bytes(HDR)
        shm.buf[:8] = MAGIC
        struct.pack_into("<iii", shm.buf, 8, slots, w, h)
        return cls(shm, True)

    @classmethod
    def attach(cls, name):
        shm = shared_memory.SharedMemory(name=name)
        try:  # the reader must not unlink the producer's segment when it exits
            resource_tracker.unregister(shm._name, "shared_memory")
        except Exception:  # noqa: BLE001
            pass
        return cls(shm, False)

    def close(self, unlink=False):
        if self.owner:
            struct.pack_into("<i", self.shm.buf, 20, 1)
        self.shm.close()
        if unlink:
            self.shm.unlink()
            try:
                os.remove(self.lock_path)
            except OSError:
                pass

    # -------------------------------------------------------------- helpers
    @property
    def closed(self):
        return struct.unpack_from("<i", self.shm.buf, 20)[0] == 1

    @property
    def written(self):
        return struct.unpack_from("<q", self.shm.buf, 24)[0]

    @property
    def dropped(self):
        return struct.unpack_from("<q", self.shm.buf, 32)[0]

    def _off(self, i):
        return HDR + i * self.slot_size

    def _state(self, i):
        return struct.unpack_from("<iiq", self.shm.buf, self._off(i))

    def _set(self, i, state, mlen=None, seq=None):
        st, ml, sq = self._state(i)
        struct.pack_into("<iiq", self.shm.buf, self._off(i), state, ml if mlen is None else mlen,
                         sq if seq is None else seq)

    def _locked(self):
        return _Flock(self.lockf)

    # -------------------------------------------------------------- producer
    def put(self, rgb, inv16, mask, meta, block=True):
        m = json.dumps(meta).encode()[:META_MAX]
        while True:
            with self._locked():
                states = [self._state(i) for i in range(self.slots)]
                free = [i for i, s in enumerate(states) if s[0] == EMPTY]
                if not free and not block:
                    ready = [i for i, s in enumerate(states) if s[0] == READY]
                    if ready:
                        free = [min(ready, key=lambda i: states[i][2])]
                        struct.pack_into("<q", self.shm.buf, 32, self.dropped + 1)
                if free:
                    i = free[0]
                    seq = self.written
                    self._set(i, WRITING, len(m), seq)
                    struct.pack_into("<q", self.shm.buf, 24, seq + 1)
                    break
            time.sleep(0.001)
        o = self._off(i) + SLOT_HDR
        b = self.shm.buf
        b[o:o + self.n_rgb] = np.ascontiguousarray(rgb, np.uint8).tobytes()
        o += self.n_rgb
        b[o:o + self.n_inv] = np.ascontiguousarray(inv16, np.float32).tobytes()
        o += self.n_inv
        b[o:o + self.n_mask] = np.ascontiguousarray(mask, np.uint8).tobytes()
        o += self.n_mask
        b[o:o + len(m)] = m
        with self._locked():
            self._set(i, READY)

    # -------------------------------------------------------------- consumer
    def get(self, timeout=None):
        """-> {"rgb" uint8 HxWx3, "inv" float32 HxW, "mask" uint8 HxW, "meta" dict, "seq"} or None (timeout or
        producer gone and ring empty). Arrays are copies; the slot is free again on return."""
        t0 = time.time()
        while True:
            with self._locked():
                states = [self._state(i) for i in range(self.slots)]
                ready = [i for i, s in enumerate(states) if s[0] == READY]
                if ready:
                    i = min(ready, key=lambda i: states[i][2])
                    self._set(i, READING)
                    break
            if self.closed or (timeout is not None and time.time() - t0 > timeout):
                return None
            time.sleep(0.001)
        _, mlen, seq = states[i]
        o = self._off(i) + SLOT_HDR
        b = self.shm.buf
        rgb = np.frombuffer(b, np.uint8, self.n_rgb, o).reshape(self.h, self.w, 3).copy()
        o += self.n_rgb
        inv = np.frombuffer(b, np.float32, self.w * self.h, o).reshape(self.h, self.w).copy()
        o += self.n_inv
        mask = np.frombuffer(b, np.uint8, self.n_mask, o).reshape(self.h, self.w).copy()
        o += self.n_mask
        meta = json.loads(bytes(b[o:o + mlen]))
        with self._locked():
            self._set(i, EMPTY)
        return {"rgb": rgb, "inv": inv, "mask": mask, "meta": meta, "seq": seq}


class _Flock:
    def __init__(self, f):
        self.f = f

    def __enter__(self):
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
