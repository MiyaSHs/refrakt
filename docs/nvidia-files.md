<!-- SPDX-License-Identifier: MIT-0 -->
# NVIDIA runtime files (`refrakt nvidia-files`)

Some refrakt features need NVIDIA runtime DLLs: Reflex 2 Frame Warp needs
`nvngx_latewarp.dll`, and DLSS 5 needs `nvngx_dlssnr.dll`. **refrakt never ships
or downloads NVIDIA files.** Instead it looks for them in the games you have
installed, and copies them into a local store on request. If a file is
missing, it says which file is needed, where to put it, and which games ship it.

```sh
refrakt nvidia-files scan            # newest copy of each file in your games (read-only)
refrakt nvidia-files scan --all      # every copy, with its folder
refrakt nvidia-files get latewarp    # copy the newest copy into refrakt's store
refrakt nvidia-files get all
refrakt nvidia-files get dlss5 --from ~/Downloads/nvngx_dlssnr.dll   # a file you supply
refrakt nvidia-files status          # what is stored and what each file unlocks
refrakt nvidia-files status --verify # re-check the sha256 of the stored files
```

## Components

| component (aliases) | file | what it is | used by refrakt |
|---|---|---|---|
| `dlss` (`sr`) | `nvngx_dlss.dll` | DLSS Super Resolution | reference only (below) |
| `dlssd` (`rr`) | `nvngx_dlssd.dll` | DLSS Ray Reconstruction | reference only |
| `dlssg` (`fg`) | `nvngx_dlssg.dll` | DLSS Frame Generation | reference only |
| `latewarp` (`framewarp`, `reflex2`) | `nvngx_latewarp.dll` | Reflex 2 Frame Warp | `refrakt framewarp install` |
| `dlssnr` (`dlss5`, `nr`) | `nvngx_dlssnr.dll` | DLSS 5 Neural Rendering ("NVIDIA DLSSNR") | stored for your own DLSS5 helper (docs/dlss5.md) |
| `streamline` | `sl.*.dll` | Streamline plugins, kept as the set from one game folder | reference only |

The DLSS 5 file name `nvngx_dlssnr.dll` comes from press reports on the first
public build (NBA 2K27, August 2026: "NVIDIA DLSSNR" 310.8.0.0, about 158 MB).
NVIDIA's Linux driver also lists the NGX feature `dlssnr`/`DLSSNR` next to
`dlss`, `dlssd`, `dlssg` and `latewarp`. Streamline 2.14.1 declares the
feature `kFeatureDLSS_NR` (1004, plugin name `sl.dlss_nr`). The public package
contains no plugin, header or guide for it.

## Where it looks

- every Steam library folder (`steamapps/libraryfolders.vdf`), all of
  `steamapps/common`, named via the app manifests;
- Heroic (Legendary, GOG) and Lutris install folders;
- the NVIDIA driver's Wine files (`/usr/lib/nvidia/wine`: the Linux driver
  ships `nvngx_dlssd.dll` and `nvngx_dlssg.dll` there for Proton);
- your own folders: `~/.local/share/refrakt/nvidia/inbox/` and the Frame Warp
  files folder `~/.local/share/refrakt/framewarp/files/`;
- your Downloads folder (`XDG_DOWNLOAD_DIR`, else `~/Downloads`) and one level
  of subfolders, for loose DLLs such as `~/Downloads/streamline/nvngx_dlssnr.dll`
  (deeper folders are not entered);
- extra folders in `$REFRAKT_NVIDIA_SCAN_DIRS` (`:`-separated).

Versions are read from each DLL's PE version resource in pure Python. No Wine
is needed and no file is executed. The scan only reads. It never follows
symlinked folders, and it stops after 400,000 entries per game folder. It
takes a few seconds for a large library.

## The store

`~/.local/share/refrakt/nvidia/<component>/<version>/<file>`, with a
`manifest.json` that records the sha256 of every file, the source game and the
copy time (`$REFRAKT_NVIDIA_STORE` moves the store). The copy goes to a
`.part` file and is renamed when complete. If the source changes during the
copy (for example a game update), the copy is discarded. Game folders are
opened read-only and are never written, renamed or deleted. When two copies
have the same version, your own folders win, then the driver, then games.

## Which games ship what

`data/nvidia_sources.json` lists games known to ship each file, with Steam
AppIDs. Each entry is labelled single-player or not, and anti-cheat or not.
Copying a file out of an anti-cheat game's folder is harmless, because refrakt
never launches or injects into it. A game with anti-cheat is only suggested
when no game without anti-cheat is known:

- **Reflex 2 Frame Warp**: so far only THE FINALS (free to play, online, with
  Easy Anti-Cheat). Install it, run `refrakt nvidia-files get latewarp`, and
  it is never started.
- **DLSS 5**: Hogwarts Legacy (single-player, no anti-cheat) is suggested.
  NBA 2K27, Where Winds Meet and War Thunder also ship DLSS 5; they are online
  games.

## Outdated copies

`scan`, `get` and `status` warn about old versions:

- With a `min_recommended` version in `data/nvidia_sources.json`, a copy older
  than it is reported as outdated, together with the newer copy if one was
  found, or "update the game".
- Without one, a copy is only reported as older than the newest copy found
  (for example the store against your games).

`get` always takes the newest copy across all games.

DLSS 5: `min_recommended` = **310.9.16.0**. NVIDIA's October 2026 DLSS 5
model is about 2x faster, 24% smaller (about 118M parameters) and uses about
20% less VRAM at 4K. It debuted in NBA 2K27 on 16 October 2026 and is the
default in later DLSS 5 games. The NBA 2K27 update that brought it shipped
`nvngx_dlssnr.dll` 310.9.16.0, replacing 310.8.x. Preset B (the default) is
the new model and Preset A the previous one. TechSpot measured the model
83% faster at 4K and 94% faster at 1440p. That is the model's own cost, not
the frame rate. NVIDIA gives no DLL version, so 310.9.16.0 is the first build
*reported* with the new model.

No other component has a verified threshold, so only the "older than newest
found" rule applies to them.

## Integration

- **Frame Warp**: `refrakt framewarp install` takes `nvngx_latewarp.dll` from
  the Frame Warp files folder when it is there (unchanged). Otherwise it uses
  the newest stored copy. If neither exists, it prints the "needs files"
  message.
- **Panel**: Settings shows an "NVIDIA files" card (Frame Warp and DLSS 5
  present / outdated / needs files) from `refrakt nvidia-files status --json`.
- **DLSS SR/RR/FG in Proton games**: refrakt already forces
  `PROTON_ENABLE_NGX_UPDATER=1` and the dxvk-nvapi DRS overrides
  (`DXVK_NVAPI_DRS_NGX_DLSS_{SR,RR,FG}_OVERRIDE=on`, `render_preset_latest`).
  With these, the NGX core uses the newest DLSS DLLs that NVIDIA's updater
  places in the game's prefix, so the game's own copies are not used. Neither
  Proton nor dxvk-nvapi has a supported way to point NGX at a DLL of our
  choosing. The updater's cache in the prefix
  (`C:\ProgramData\NVIDIA\NGX\models`) has an undocumented layout. So the
  injector does **not** use the store's SR/RR/FG copies, and refrakt never
  replaces DLLs in a game folder. The stored copies are for reference: they
  show what your games ship, and you can use them in your own setups.
  refrakt's own `dlss_dlaa` effect uses the Linux driver's built-in Ray
  Reconstruction (`libnvidia-ngx-builtin-dlssd.so`), not these DLLs.

## DLSS 5: could refrakt drive it itself? (research note, 2026-12-14)

Today refrakt's `dlss5` effect is a client of an external helper that the user
installs and that holds the NVIDIA DLLs (docs/dlss5.md). The store only keeps
`nvngx_dlssnr.dll` ready for such a setup. What running it directly would
take:

- **Loading**: DLSSNR is an NGX feature like `latewarp`. Frame Warp proved
  that a Windows NGX snippet creates and evaluates under Proton
  (docs/framewarp.md). The NGX core of Linux driver 620.85 knows the feature
  (`DLSSNR.Available`, `DLSSNR.NeedsUpdatedDriver`,
  `DLSSNR.MinDriverVersionMajor/Minor`, `DLSSNR.FeatureInitResult`). A Windows
  process under Proton (like the helper) can therefore create it. A native
  Vulkan path from the refrakt layer would need a Linux DLSSNR snippet, and
  the driver ships none (it ships only `libnvidia-ngx-builtin-dlssd.so`).
- **Inputs**: NVIDIA describes DLSS 5 as taking the frame's colour and motion
  vectors, guided by the engine's 3D data (geometry, materials, lighting).
  Developers get intensity, colour-grading and masking controls. A
  post-process tool like refrakt has colour, and estimated motion from its
  motion provider. Depth comes from the AI depth or engine depth providers.
  Real G-buffer guides are not available. Results from refrakt would
  therefore be "unofficial input", like the community mods that load the DLL
  into unsupported games.
- **Interface**: the parameter names and structs are not public. Streamline
  2.14.1 declares the feature but ships no header or plugin, so an
  integration would have to wait for NVIDIA's public SDK, or rely on reverse
  engineering that refrakt does not do.
- **Cost**: in press tests, early 310.8 builds roughly halved the frame rate
  (an RTX 5070 Ti went from 71 to 35 fps at 4K). The October 2026 model is
  about 2x cheaper, which is why `min_recommended` is set.

Conclusion: keep the helper route. Revisit when NVIDIA publishes the DLSS 5
section of the Streamline/NGX SDK. A native route would then be a Proton-side
helper (like the helper today), fed with refrakt's colour, motion and depth.

## Licence boundary

All of this is MIT-0 refrakt code plus a JSON list of public facts (game names,
Steam AppIDs, versions from press reports and NVIDIA news). No NVIDIA file,
header or code is in the repo; the tests build synthetic PE files.

`refrakt ngx-helper` (docs/ngx-helper.md) links the newest `dlssnr` and
`latewarp` from this store into its private prefix; it never copies from games.
