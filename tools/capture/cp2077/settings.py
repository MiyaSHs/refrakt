# SPDX-License-Identifier: MIT-0
"""Write a capture-session UserSettings.json for Cyberpunk 2077 from the user's backup copy.

    python3 settings.py BACKUP_USERSETTINGS OUT_USERSETTINGS

Session-only changes (the backup is restored when the session ends):
1920x1080 fullscreen, no upscaler (depth and colour at the same resolution), no frame
generation, no ray reconstruction, motion blur / film grain / chromatic aberration / depth of field /
lens flares off, ray tracing off and medium textures (shared 16 GB GPU), whole HUD hidden, subtitles off, autosave every
30 min, high crowd density.
"""
import json
import os
import sys

SET = {
    "/video/display/Resolution": "1920x1080",
    "/video/display/WindowMode": "Fullscreen",
    "/video/display/VSync": "UI-Settings-Video-QualitySetting-Off",
    "/graphics/presets/ResolutionScaling": "Off",
    "/graphics/presets/FrameGeneration": "Off",
    "/graphics/presets/DLSSFrameGen": False,
    "/graphics/presets/DynamicResolutionScaling": False,
    "/graphics/raytracing/RayTracing": False,
    "/graphics/presets/TextureQuality": "Medium",
    "/graphics/raytracing/RayTracedLocalShadows": False,
    "/interface/hud/hud_presets": "WholeHUDHidden",
    "/accessibility/subtitles/Cinematic": False,
    "/accessibility/subtitles/Overheads": False,
    "/gameplay/hud/AutosaveInterval": "Every 30 minutes",
    "/gameplay/performance/CrowdDensity": "High",
    "/graphics/performance/CrowdDensity": "High",
    # lens / post effects that break the colour <-> depth correspondence
    "/graphics/basic/MotionBlur": "Off",
    "/graphics/basic/FilmGrain": False,
    "/graphics/basic/ChromaticAberration": False,
    "/graphics/basic/DepthOfField": False,
    "/graphics/basic/LensFlares": False,
    "/graphics/presets/DLSS_D": False,
}
INDEX = {"Off": 0, "WholeHUDHidden": 1, "Every 30 minutes": 2}


# KEEP_HUD=1 (engine-profile sessions: the pre-UI grab needs the HUD): leave the HUD options as the
# user has them; everything else as above.
KEEP_HUD = os.environ.get("KEEP_HUD") == "1"
if KEEP_HUD:
    del SET["/interface/hud/hud_presets"]


def main():
    d = json.load(open(sys.argv[1]))
    seen = set()
    for g in d["data"]:
        for o in g["options"]:
            n = g["group_name"] + "/" + o["name"]
            if n.startswith("/interface/hud/") and o["type"] == "bool" and not KEEP_HUD:
                o["value"] = False
            if n in SET:
                v = SET[n]
                o["value"] = v
                if o["type"] in ("string_list", "name_list"):
                    if "values" in o and v in o["values"]:
                        o["index"] = o["values"].index(v)
                    elif v in INDEX:
                        o["index"] = INDEX[v]
                seen.add(n)
    missing = set(SET) - seen
    if missing:
        print("not found:", sorted(missing), file=sys.stderr)
    json.dump(d, open(sys.argv[2], "w"), indent=4)


if __name__ == "__main__":
    main()
