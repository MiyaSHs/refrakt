# SPDX-License-Identifier: MIT-0
"""Synthetic studio: a small headless renderer (moderngl on EGL) that turns posed character glTF/GLB/VRM models
into depth training frames with exact labels (rendered geometry only, no model predictions).

  gl.py      renderer: toon/unlit/lambert shading, inverted-hull outlines, alpha-tested cards, MSAA colour pass +
             single-sample label pass (view z -> inverse depth, instance mask, view-space normals)
  assets.py  model index, CC0 Poly Haven HDRIs/textures (downloaded at runtime, never committed), procedural plates
  studio.py  scene generator (orbits, groups, void/room/HDRI backdrops, lighting, post) + dataset writer, QC, sheet,
             benchmark
  contrast.py silhouette-contrast QC (character lost in the backdrop colour): generator check, dataset reject lists

Needs `moderngl`, `trimesh`, `numpy`, `pillow`, `opencv-python-headless` (venv: ~/.cache/refrakt/synth-venv).
The model conversion (GMod MDL / MMD PMX / FBX -> posed static GLB) uses Blender and lives outside this repo.
"""
