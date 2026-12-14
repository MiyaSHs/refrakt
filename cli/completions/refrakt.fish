# SPDX-License-Identifier: MIT-0
# fish completions for refrakt
set -l cmds run inject play games dlss5 nvidia-files setup preset fx shaders on off status gpu config effects order install uninstall bench-latency gamescope
complete -c refrakt -f
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a run -d 'Run a command in nested gamescope with refrakt'
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a on -d 'Enable processing'
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a off -d 'Disable processing'
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a status -d 'Show live stats'
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a config -d 'Get/set/edit config'
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a effects -d 'List effects'
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a order -d 'Set/show chain order'
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a install -d 'User-local install'
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a uninstall -d 'Remove the user-local install'
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a bench-latency -d 'Direct vs nested gamescope latency'
# run
complete -c refrakt -n "__fish_seen_subcommand_from run" -l no-gamescope -d 'Run directly (injector mode)'
complete -c refrakt -n "__fish_seen_subcommand_from run" -l no-gs-hook -d 'Use the layer (sdl backend), not the gamescope composite hook'
complete -c refrakt -n "__fish_seen_subcommand_from run" -l smooth-motion -d 'NVIDIA Smooth Motion for the game'
complete -c refrakt -n "__fish_seen_subcommand_from run" -l fps -x -d 'fps limit override'
complete -c refrakt -n "__fish_seen_subcommand_from run" -l low-latency -x -a 'auto off limiter nv_sleep'
complete -c refrakt -n "__fish_seen_subcommand_from run" -l upscaler -x -a 'auto fsr sgsr nis linear nearest pixel' -d 'gamescope upscaling filter'
complete -c refrakt -n "__fish_seen_subcommand_from run" -l render-scale -x -a '1 1.5 2' -d 'render at output / S'
complete -c refrakt -n "__fish_seen_subcommand_from run" -l width -x
complete -c refrakt -n "__fish_seen_subcommand_from run" -l height -x
complete -c refrakt -n "__fish_seen_subcommand_from run" -l refresh -x
complete -c refrakt -n "__fish_seen_subcommand_from run" -s g -l gamescope-arg -x -d 'Extra gamescope args'
complete -c refrakt -n "__fish_seen_subcommand_from run" -l layer-path -r -a '(__fish_complete_directories)'
complete -c refrakt -n "__fish_seen_subcommand_from run" -s n -l dry-run -d 'Print the command only'
complete -c refrakt -n "__fish_seen_subcommand_from run; and __fish_seen_argument -l --" -a '(__fish_complete_subcommand --fcs-skip=2)'
complete -c refrakt -n "__fish_seen_subcommand_from run" -a '(__fish_complete_command)'
# status
complete -c refrakt -n "__fish_seen_subcommand_from status" -l json
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a gpu -d 'What this GPU supports (AI depth, NVIDIA features)'
complete -c refrakt -n "__fish_seen_subcommand_from gpu" -l json
# config
complete -c refrakt -n "__fish_seen_subcommand_from config; and not __fish_seen_subcommand_from get set edit path" -a 'get set edit path'
complete -c refrakt -n "__fish_seen_subcommand_from get set" -a 'general.enabled general.order general.chain general.fps_limit general.low_latency general.smooth_motion'
# effects
complete -c refrakt -n "__fish_seen_subcommand_from effects" -a list
complete -c refrakt -n "__fish_seen_subcommand_from effects" -l names
# order
complete -c refrakt -n "__fish_seen_subcommand_from order" -a 'auto manual show'
complete -c refrakt -n "__fish_seen_subcommand_from order" -l write
# install / uninstall
complete -c refrakt -n "__fish_seen_subcommand_from install" -l build-dir -r -a '(__fish_complete_directories)'
complete -c refrakt -n "__fish_seen_subcommand_from install" -l no-shortcut
complete -c refrakt -n "__fish_seen_subcommand_from install uninstall" -s n -l dry-run
complete -c refrakt -n "__fish_seen_subcommand_from uninstall" -l purge
# bench-latency
complete -c refrakt -n "__fish_seen_subcommand_from bench-latency" -l app -r
complete -c refrakt -n "__fish_seen_subcommand_from bench-latency" -l frames -x
complete -c refrakt -n "__fish_seen_subcommand_from bench-latency" -l out -r
complete -c refrakt -n "__fish_seen_subcommand_from bench-latency" -l with-refrakt

# inject
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a inject -d 'Run a command with the layer inside the game (injector mode)'
complete -c refrakt -n "__fish_seen_subcommand_from inject" -l smooth-motion -d 'NVIDIA Smooth Motion for the game'
complete -c refrakt -n "__fish_seen_subcommand_from inject" -l fps -x -d 'fps limit override'
complete -c refrakt -n "__fish_seen_subcommand_from inject" -l low-latency -x -a 'auto off limiter nv_sleep'
complete -c refrakt -n "__fish_seen_subcommand_from inject" -l record -r -F -d 'training-data recorder dir'
complete -c refrakt -n "__fish_seen_subcommand_from inject" -l record-every -x -d 'seconds between captures'
complete -c refrakt -n "__fish_seen_subcommand_from inject" -l layer-path -r -F
complete -c refrakt -n "__fish_seen_subcommand_from inject" -s n -l dry-run -d 'print the command only'
complete -c refrakt -n "__fish_seen_subcommand_from inject" -a check -d "Only check the injection blocklist"

# fx (ReShade .fx helpers)
complete -c refrakt -n "__fish_use_subcommand" -a fx -d 'ReShade .fx: list, import preset, fetch shaders'
complete -c refrakt -n "__fish_seen_subcommand_from fx; and not __fish_seen_subcommand_from list import fetch sources" -a 'list import fetch sources'
complete -c refrakt -n "__fish_seen_subcommand_from fx; and __fish_seen_subcommand_from import" -r -a '(__fish_complete_suffix .ini)'
complete -c refrakt -n "__fish_seen_subcommand_from fx; and __fish_seen_subcommand_from import" -l append -d 'Append to the chain'
complete -c refrakt -n "__fish_seen_subcommand_from fx preset; and __fish_seen_subcommand_from import" -l reshade-ini -r -d 'ReShade.ini (search paths, defines)'
complete -c refrakt -n "__fish_seen_subcommand_from fx; and __fish_seen_subcommand_from list" -l credits -d 'Group by source with author and licence'
# shaders (upstream sources: CRCGI, ...)
complete -c refrakt -n "__fish_use_subcommand" -a shaders -d 'Fetch/update upstream shaders (CRCGI)'
complete -c refrakt -n "__fish_seen_subcommand_from shaders; and not __fish_seen_subcommand_from update status" -a 'update status'
complete -c refrakt -n "__fish_seen_subcommand_from shaders; and __fish_seen_subcommand_from update" -a 'crcgi lumenitefx'
complete -c refrakt -n "__fish_seen_subcommand_from shaders; and __fish_seen_subcommand_from update" -l force -d 'Re-download'
complete -c refrakt -n "__fish_seen_subcommand_from install" -l no-shaders -d 'Skip fetching upstream shaders'
complete -c refrakt -n "__fish_seen_subcommand_from fx; and __fish_seen_subcommand_from import fetch" -s n -l dry-run
complete -c refrakt -n "__fish_seen_subcommand_from fx; and __fish_seen_subcommand_from fetch" -a 'all reshade-core vort prod80 sweetfx fxshaders acerola cshade daodan niceguy insane corgifx'
# presets
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a preset -d 'List/show/apply presets'
complete -c refrakt -n "__fish_seen_subcommand_from preset; and not __fish_seen_subcommand_from list show apply import" -a 'list show apply save import'
complete -c refrakt -n "__fish_seen_subcommand_from preset; and __fish_seen_subcommand_from import" -r -a '(__fish_complete_suffix .ini)'
complete -c refrakt -n "__fish_seen_subcommand_from preset; and __fish_seen_subcommand_from import" -l name -x -d 'Preset name'
complete -c refrakt -n "__fish_seen_subcommand_from preset; and __fish_seen_subcommand_from import" -l apply -d 'Apply after import'
complete -c refrakt -n "__fish_seen_subcommand_from preset; and __fish_seen_subcommand_from show apply" -a '(refrakt preset list 2>/dev/null)'
complete -c refrakt -n "__fish_seen_subcommand_from run inject" -l preset -x -a '(refrakt preset list 2>/dev/null)' -d 'Apply a preset first'
complete -c refrakt -n "__fish_seen_subcommand_from run inject play preset" -l with -x -a 'ssgi dlss5' -d 'Switch on optional preset parts'
complete -c refrakt -n "__fish_seen_subcommand_from run inject play preset" -l without -x -a 'ssgi dlss5' -d 'Leave optional preset parts out'
# gamescope (soft fork)
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a gamescope -d 'Patched gamescope: update/status/use-stock'
complete -c refrakt -n "__fish_seen_subcommand_from gamescope" -a 'update status use-stock use-patched check-patches setcap'
# games (library scan, per-game mode/preset, launch)
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a games -d 'Installed games: list, add, set, launch'
complete -c refrakt -n "__fish_seen_subcommand_from games; and not __fish_seen_subcommand_from list add set remove show info launch" -a 'list add set remove show info launch'
complete -c refrakt -n "__fish_seen_subcommand_from games; and __fish_seen_subcommand_from list show info add set" -l json -d 'JSON output'
complete -c refrakt -n "__fish_seen_subcommand_from games; and __fish_seen_subcommand_from list show info" -l no-check -d 'Skip the injection blocklist check'
complete -c refrakt -n "__fish_seen_subcommand_from games; and __fish_seen_subcommand_from add" -r -F
complete -c refrakt -n "__fish_seen_subcommand_from games; and __fish_seen_subcommand_from add" -l name -x -d 'Display name'
complete -c refrakt -n "__fish_seen_subcommand_from games; and __fish_seen_subcommand_from add" -l exe -r -F -d 'Executable inside the folder'
complete -c refrakt -n "__fish_seen_subcommand_from games; and __fish_seen_subcommand_from set remove show info launch" -a '(refrakt games list --json --no-check 2>/dev/null | string match -r -g \'"id": "([^"]+)"\')'
complete -c refrakt -n "__fish_seen_subcommand_from games; and __fish_seen_subcommand_from set" -l mode -x -a 'overlay inject'
complete -c refrakt -n "__fish_seen_subcommand_from games; and __fish_seen_subcommand_from set" -l preset -x -a '(refrakt preset list 2>/dev/null)'
complete -c refrakt -n "__fish_seen_subcommand_from games; and __fish_seen_subcommand_from launch" -s n -l dry-run
# play (launcher wrapper: Steam launch options `refrakt play -- %command%`)
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a play -d 'Run a game with its remembered mode/preset'
complete -c refrakt -n "__fish_seen_subcommand_from play" -l mode -x -a 'overlay inject'
complete -c refrakt -n "__fish_seen_subcommand_from play" -l preset -x -a '(refrakt preset list 2>/dev/null)'
complete -c refrakt -n "__fish_seen_subcommand_from play" -s n -l dry-run -d 'Print the command only'
complete -c refrakt -n "__fish_seen_subcommand_from play" -a '(__fish_complete_command)'
# dlss5
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a dlss5 -d 'Optional DLSS5 helper status'
complete -c refrakt -n "__fish_seen_subcommand_from dlss5" -a status
complete -c refrakt -n "__fish_seen_subcommand_from dlss5" -l json
# setup
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a setup -d 'The installer questions: beta Mesa, AI depth, NVIDIA files, shader packs, look'
complete -c refrakt -n "__fish_seen_subcommand_from setup" -s y -l yes -d 'Defaults, no questions'
complete -c refrakt -n "__fish_seen_subcommand_from setup" -s n -l dry-run -d 'Print the plan only'
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l look -x -a 'None Natural Bodycam Cinematic Performance'
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l mesa-beta
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l no-mesa-beta
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l ai-depth
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l no-ai-depth
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l nvidia-files
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l no-nvidia-files
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l shader-packs
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l no-shader-packs
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l gamescope
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l no-gamescope
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l home-key
complete -c refrakt -n "__fish_seen_subcommand_from setup" -l no-home-key
# nvidia-files
complete -c refrakt -n "not __fish_seen_subcommand_from $cmds" -a nvidia-files -d 'NVIDIA runtime DLLs from your games'
complete -c refrakt -n "__fish_seen_subcommand_from nvidia-files; and not __fish_seen_subcommand_from scan get status" -a 'scan get status'
complete -c refrakt -n "__fish_seen_subcommand_from nvidia-files; and __fish_seen_subcommand_from get" -a 'all dlss dlssd dlssg latewarp dlssnr streamline dlss5 framewarp'
complete -c refrakt -n "__fish_seen_subcommand_from nvidia-files; and __fish_seen_subcommand_from get" -l from -r -F -d 'Import this DLL'
complete -c refrakt -n "__fish_seen_subcommand_from nvidia-files; and __fish_seen_subcommand_from scan status" -l json
complete -c refrakt -n "__fish_seen_subcommand_from nvidia-files; and __fish_seen_subcommand_from scan" -l all -d 'Every copy'
complete -c refrakt -n "__fish_seen_subcommand_from nvidia-files; and __fish_seen_subcommand_from status" -l verify -d 'Re-check sha256'
