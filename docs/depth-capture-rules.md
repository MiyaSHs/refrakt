<!-- SPDX-License-Identifier: MIT-0 -->
# Depth capture: contributor guidance

How to capture depth training data from games with refrakt's recorder without harming
your saves, your account or your machine. These apply to people and to automated
capture scripts alike.

## Games and accounts

- **Single-player or offline only.** Never capture in multiplayer, never join servers,
  never run an online session.
- **Respect the injector blocklist.** If the layer or `refrakt-blockcheck` refuses a game
  (anti-cheat), skip that game. Never bypass or weaken the blocklist.
- Use only games you own, and check that their terms allow what you do with the data.
  Datasets and weights trained from game captures are not redistributed by refrakt.
- Don't log out of, switch or reconfigure your Steam account for a capture. Setting your
  status to invisible (`steam steam://friends/status/invisible`) avoids friends seeing
  long automated sessions.

## Saves and settings

- **Back up first:** copy the game's save and config folders before the first launch, e.g.
  to `~/.cache/refrakt/save-backups/<game>-<timestamp>/`. Never overwrite or delete a save.
- Prefer loading existing saves read-only, or start a new game.
- Afterwards, diff the save folders against the backup and restore anything that changed.
- Restore game settings, mods and configs you changed for the capture.

## Capture environment

- Run games on a hidden display (`kwin_wayland --virtual` under `dbus-run-session` with a
  unique socket, or `gamescope --backend headless`), with `DISPLAY` and `WAYLAND_DISPLAY`
  unset, so nothing lands on your desktop.
- Mute every game: `PULSE_SERVER=unix:/nonexistent SDL_AUDIODRIVER=dummy PIPEWIRE_REMOTE=none`,
  plus `-nosound` where the game supports it.

## GPU and memory

Running out of VRAM while several games, training and `refraktd` run at once can wedge the
GPU (Xid errors, every Vulkan/CUDA context refused until reboot). So:
- Capture one game at a time: hold a lock such as `flock ~/.cache/refrakt/locks/capture-slot-1.lock`
  for the whole game session.
- Before launching anything GPU-heavy, check
  `nvidia-smi --query-gpu=memory.used,memory.total --format=csv` and keep a few GB free.
  Capture at 1280x720 or 1920x1080 with modest settings.
- Cap training's VRAM (e.g. `torch.cuda.set_per_process_memory_fraction`) so game and
  training fit together, and pause it when free VRAM runs low.
- Run heavy jobs in their own memory-capped scope (`systemd-run --user --scope -p MemoryMax=...`).
- If an Xid appears in `journalctl -k`, stop all GPU work.
- If someone starts using the machine (a game not started by the capture), stop launching
  games and pause training.

## Dataset layout

- `~/.cache/refrakt/datasets/<game>` in the same format as `datasets/tf2`, made with `ml/ingest`.
- Hold out whole scenes or maps (and whole models, for GMod) as the test split.
- Validate depth with `check_depth.py`: reversed-Z, near/far linearisation, and masks for
  sky, viewmodel, UI and HUD.
- Store PNG/EXR compressed, skip near-duplicate frames, and keep an eye on disk space.

## Data streams

Collect every extra real data stream that is cheap: motion vectors, G-buffers, pre-tonemap
HDR buffers, camera poses. Skip a stream that slows collection itself (lower capture rate,
more time per frame, too much disk), and note which buffer it would have been.

## Data cleanliness comes first

Corrupted depth labels are worse than missing data. Known issue: translucent models and props
(hair cards, fully translucent skins, bottles where only the opaque parts write depth) can be
missing from captured depth.

Every object a viewer would see as solid must have full real depth. Otherwise:
- exclude the model through an automatic blocklist, or
- mark its pixels invalid.

Glass and windows are always marked invalid. Don't train on a dataset, or promote a model
trained on it, until its frames pass the consistency check.

## Training alongside capture

- Checkpoint regularly (e.g. every 20 min). When a model beats the best on the combined
  held-out score, export, check and register it, so a usable best model always exists.
- On stop: final checkpoint, stop GPU jobs cleanly, restore saves, settings and mods.

## Parallel GMod instances

Several GMod instances can capture in parallel on different maps from a shared lockfile queue:
- each instance in its own systemd unit with a memory cap, on its own hidden display;
- start another instance only with enough free RAM and VRAM; stop the newest one when RAM
  runs low;
- when another job needs the capture slot briefly, it creates `~/.cache/refrakt/locks/slot-request`.
