# SPDX-License-Identifier: MIT-0
# Cycle refrakt chains via the scratch config and request one dump per case.
#   drive.py DUMPDIR CASESET [settle_s]
import sys, os, time, glob
Q = os.environ.get('QA_DIR', os.path.expanduser('~/.cache/refrakt/visual-qa'))  # REFRAKT_CONFIG=$QA_DIR/refrakt.ini
D = sys.argv[1]; SET = sys.argv[2]; SETTLE = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
FS = '[effect.debug_motion]\nlayout = 0\n[effect.debug_depth]\nlayout = 0\n[effect.debug_hud_mask]\nlayout = 0\n[effect.debug_confidence]\nlayout = 0\n'
CASES = {
 'base': [('passthrough', 'passthrough', '')],
 'look': [
  ('sharpen', 'sharpen', '[effect.sharpen]\nstrength = 1.0\n'),
  ('vignette', 'vignette', ''),
  ('color_grade', 'color_grade', '[effect.color_grade]\nsaturation = 1.3\ncontrast = 1.15\ntemperature = 0.3\n'),
  ('tonemap', 'tonemap', ''),
  ('film_grain', 'film_grain', ''),
  ('chromatic_aberration', 'chromatic_aberration', '[effect.chromatic_aberration]\nstrength = 4\n'),
  ('bloom_lite', 'bloom_lite', ''),
  ('bloom', 'bloom', ''),
 ],
 'temporal': [
  ('taa', 'taa', ''),
  ('accumulate', 'accumulate', ''),
  ('stabilize', 'stabilize', ''),
  ('dlss_dlaa', 'dlss_dlaa', ''),
  ('debug_motion', 'debug_motion', FS),
  ('debug_confidence', 'debug_confidence', FS),
  ('debug_hud_mask', 'debug_hud_mask', FS),
 ],
 'depth': [
  ('debug_depth', 'debug_depth', FS),
  ('ssao', 'ssao', ''),
  ('fog_depth', 'fog_depth', ''),
  ('dof', 'dof', ''),
 ],
}
cases = []
for s in SET.split(','):
    cases += CASES[s] if s in CASES else [c for v in CASES.values() for c in v if c[0] == s]
os.makedirs(D, exist_ok=True)
for tag, chain, extra in cases:
    with open(Q + '/refrakt.ini.tmp', 'w') as f:
        f.write(f'[general]\nenabled = true\norder = auto\nchain = {chain}\n' + extra)
    os.replace(Q + '/refrakt.ini.tmp', Q + '/refrakt.ini')
    time.sleep(SETTLE)
    before = set(glob.glob(f'{D}/*_{tag}'))
    with open(D + '/request', 'w') as f:
        f.write(tag)
    t0 = time.time()
    while time.time() - t0 < 15:
        new = set(glob.glob(f'{D}/*_{tag}')) - before
        if new and os.path.exists(list(new)[0] + '/info.json'):
            print(tag, '->', list(new)[0], flush=True)
            break
        time.sleep(0.2)
    else:
        print(tag, 'TIMEOUT', flush=True)
        try:
            os.remove(D + '/request')
        except FileNotFoundError:
            pass
