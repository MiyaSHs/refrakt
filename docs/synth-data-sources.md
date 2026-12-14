<!-- SPDX-License-Identifier: MIT-0 -->
# Synthetic studio: data sources and terms

Nothing listed here is committed to this repo. Everything is downloaded at run time into `~/.cache/refrakt`.

## Character models

GMod workshop playermodels from your own item lists (`tools/capture/gmod/hero_models.py`) and your own
imports from `~/refrakt-assets/import`. They are converted to glTF by an external converter (not included;
bpy is GPL). They are used only to render training data locally and are never redistributed, and neither
are datasets or weights made from them.

## Backdrops

Poly Haven HDRIs and textures, under CC0 (`refrakt_ml/synth/assets.py`, `studio fetch`).

## Motion: CMU Graphics Lab Motion Capture Database

- Source: http://mocap.cs.cmu.edu. We use the BVH conversion by Bruce Hahne (cgspeed.com, the 2010
  "MotionBuilder-friendly" release; frame 0 of every file is an added T-pose). It was fetched from the GitHub
  mirror `una-dinosauria/cmu-mocap` on 2026-12-11 (2548 BVH files) into `~/.cache/refrakt/mocap/cmu/bvh`.
- Terms, quoted in the release's READMEFIRST.txt from mocap.cs.cmu.edu: "Use this data! This data is free for
  use in research and commercial projects worldwide. If you publish results obtained using this data, we would
  appreciate it if you would send the citation to your published paper to jkh+mocap@cs.cmu.edu, and also would
  add this text to your acknowledgments section: 'The data used in this project was obtained from
  mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.'" Bruce Hahne adds no
  further restrictions on the BVH conversion.
- Acknowledgement, to be used in anything we publish that was trained on posed synth data: "The data used in
  this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF
  EIA-0196217."
- Handling: the files are treated as untrusted data. They are only parsed, by our own number parser
  (`cmu_poses.py` in the private tools), and never executed or imported by a tool that could run code.
  No mocap files are committed.
