# SPDX-License-Identifier: MIT-0
# Writes $REFRAKT_QA_DIR/index.html (default $XDG_CACHE_HOME/refrakt/qa) from the montages + verdicts.
import os, html, json
OUT = os.environ.get("REFRAKT_QA_DIR") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "refrakt", "qa")
V = {
 'passthrough': ('looks right', 'Dump path check: processed == source (diff 0).'),
 'sharpen': ('looks right', 'strength 1.0 for the test; crisper edges, no halos or colour shift.'),
 'vignette': ('looks right', 'Smooth radial darkening, centre untouched.'),
 'color_grade': ('looks right', 'Test params saturation 1.3, contrast 1.15, temperature 0.3: warmer, more contrast, no clipping artefacts.'),
 'tonemap': ('fixed', 'ACES curve at the default white scale 1.5 lifted mid grey 0.18 to 0.46 (washed-out SDR frames, see vkcube_tonemap = before the fix). Now the input is scaled by w/3: mid grey stays ~0.18, highlights roll off (tf2_tonemap = after).'),
 'film_grain': ('looks right', 'Fine luma grain, mean brightness unchanged.'),
 'chromatic_aberration': ('looks right', 'strength 4 for the test; radial fringes towards the edges, centre clean.'),
 'bloom_lite': ('looks right', 'Only highlights above the threshold glow; the diff looks reddish because white light added to dark teal/blue raises R most in sRGB encoding.'),
 'bloom': ('looks right', 'Same look as bloom_lite, slightly wider.'),
 'ssao': ('looks right', 'Contact darkening in creases and under the roof; soft halos along thin structures (fence) come from the soft model depth.'),
 'fog_depth': ('looks right', 'Haze on far buildings and sky, near geometry untouched.'),
 'dof': ('partly fixed', 'Autofocus averaged probes across a depth edge (crosshair on a roof ridge against the sky): the focus fell between both and everything blurred. Probes far from the centre/nearest sample are now ignored. With soft model depth an edge can still give an in-between focus (tf2_dof); with the crosshair on a surface it works (tf2-compute_dof: background sharp, foreground blurred). Still wrong: the HUD is blurred, because respect_hud only works when another effect in the chain needs hud_mask.'),
 'taa': ('still wrong (NVOF)', 'With the default NVOF backend thin features (barbed wire, fence mesh) fade during camera pans: NVOF motion is one frame late, and with uneven game frame pacing the real per-frame shift jumps (3..9 px) while the vector follows the previous pair. The compute backend (REFRAKT_MOTION_BACKEND=compute, same-frame) matches every frame exactly and keeps the wires (tf2-compute_taa). No ghost trails on vkcube.'),
 'accumulate': ('fixed', 'FSR2 stored YCoCg (signed Co/Cg) in an RGBA16 UNORM image: blue/cyan turned green (vkcube_accumulate = before the fix). Now RGBA16F; colours preserved in TF2. Small ghost on moving player name tags.'),
 'stabilize': ('looks right', 'Visually identical while panning (no ghosting); small diff on edges.'),
 'dlss_dlaa': ('not available', 'The dlss module is disabled in this build (no NGX SDK), "unknown effect dlss_dlaa".'),
 'debug_motion': ('looks right (NVOF caveats)', 'Sign right: warping prev by +mv reduces the error (TF2 pan 0.138 / compute 0.088 vs 0.20 for 0 and 0.17-0.19 for -mv). Magnitude right on average (mean 6.2 px vs real 5.9 px). Caveats: NVOF is one frame late (see taa); flat or black areas get large arbitrary vectors (~10 px in vkcube background) with low confidence. The compute fallback at 1/4-res luma tracks per-frame shifts exactly (6/6, 12/12 px).'),
 'debug_confidence': ('looks right', 'Low confidence in flat areas and occlusion edges, high on textured surfaces.'),
 'debug_depth': ('looks right', 'tf2-v0 via refraktd: near = bright (hut roof), sky/far = dark, not inverted, 1 frame behind as documented. The HUD score panel shows up as a near box. [depth] smooth 0.8 shows no visible ghosting while panning (tf2-compute_depth_*).'),
 'debug_hud_mask': ('looks right', 'Marks HUD outlines, crosshair and kill feed while panning; flat HUD interiors are not marked, horizontal world edges give some false positives during a horizontal pan; empty on vkcube (nothing static there).'),
}
ORDER = list(V)
files = set(os.listdir(OUT))
rows = []
for e in ORDER:
    verdict, note = V[e]
    imgs = []
    for p in ('vkcube', 'tf2', 'tf2-compute'):
        for suf in ('', '_crop'):
            f = f'{p}_{e}{suf}.png'
            if f in files:
                imgs.append(f'<figure><a href="{f}"><img src="{f}" loading="lazy"></a><figcaption>{html.escape(f)}</figcaption></figure>')
    extra = sorted(f for f in files if f.startswith('tf2-compute_depth_') and not f.endswith('_crop.png')) if e == 'debug_depth' else []
    for f in extra:
        imgs.append(f'<figure><a href="{f}"><img src="{f}" loading="lazy"></a><figcaption>{html.escape(f)}</figcaption></figure>')
    cls = verdict.split()[0].replace('(', '')
    rows.append(f'<section id="{e}"><h2>{e} <span class="v {cls}">{html.escape(verdict)}</span></h2><p>{html.escape(note)}</p><div class="g">{"".join(imgs) or "<em>no images</em>"}</div></section>')
toc = ' · '.join(f'<a href="#{e}">{e}</a>' for e in ORDER)
doc = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>refrakt visual QA</title>
<style>
body{{font:15px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1500px;padding:0 16px;background:#16181c;color:#dde}}
a{{color:#8ab4ff}} h2{{margin-top:36px;border-top:1px solid #333;padding-top:16px}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:10px}}
figure{{margin:0}} img{{width:100%;border:1px solid #333}} figcaption{{font-size:12px;color:#99a}}
.v{{font-size:13px;padding:2px 8px;border-radius:10px;margin-left:8px;background:#2c3e50}}
.looks{{background:#1e5631}} .fixed{{background:#245a8d}} .partly{{background:#7a5c12}} .still{{background:#7a1f1f}} .not{{background:#444}}
</style></head><body>
<h1>refrakt visual QA (2026-12-09)</h1>
<p>Post mode (<code>refrakt run</code>, patched gamescope, hidden kwin_wayland --virtual 1920x1080), dumps from the layer's
<code>REFRAKT_DUMP</code>. Apps: vkcube; TF2 offline (ctf_2fort, spectator free roam, bots, 25&deg;/s pan for temporal effects).
<b>vkcube_*</b> and <b>tf2_*</b>: default motion backend (NVOF); <b>tf2-compute_*</b>: <code>REFRAKT_MOTION_BACKEND=compute</code>, later build (dof fix).
vkcube images were taken before the tonemap/accumulate fixes. Each montage: source | processed, |diff| x4, provider views
(motion as HSV: white = still, hue = direction, dark = low confidence; depth: white = near; HUD mask); <code>_crop</code> = 1:1 centre crop.</p>
<p>{toc}</p>
{"".join(rows)}
</body></html>'''
open(OUT + '/index.html', 'w').write(doc)
print('wrote', OUT + '/index.html')
