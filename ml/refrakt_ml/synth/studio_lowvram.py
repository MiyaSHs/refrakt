# SPDX-License-Identifier: MIT-0
"""Run `studio` with a smaller GPU footprint, for renders next to games/training (no change to studio.py).

    python -m refrakt_ml.synth.studio_lowvram gen ...   # same CLI as refrakt_ml.synth.studio

Env: REFRAKT_STUDIO_MODEL_MB (model cache budget, default 200; studio's own default is 600) and
REFRAKT_STUDIO_TEX_PX (max side of backdrop textures, default 1024; HDRIs get twice that, studio uses
1024 / 2048). The resident backdrop set (~1 GB at the studio default) dominates the rest.
"""
import os

from . import assets, studio

MODEL_MB = int(os.environ.get("REFRAKT_STUDIO_MODEL_MB", "200"))
TEX_PX = int(os.environ.get("REFRAKT_STUDIO_TEX_PX", "1024"))

_init = studio.Studio.__init__


def _small_init(self, w, h, seed=0, flat=False, budget_mb=600, normals=False):
    _init(self, w, h, seed=seed, flat=flat, budget_mb=min(budget_mb, MODEL_MB), normals=normals)


_load_rgb = assets.load_rgb


def _small_rgb(path, max_side=2048):
    return _load_rgb(path, min(max_side, TEX_PX * (2 if "/hdri/" in str(path) else 1)))


studio.Studio.__init__ = _small_init
assets.load_rgb = _small_rgb

if __name__ == "__main__":
    studio.main()
