# SPDX-License-Identifier: MIT-0
# Shipped read-only presets (share/refrakt/presets). The panel lists them next
# to the user's own presets in ~/.config/refrakt/presets.
refrakt_presets = files('presets/Natural.ini', 'presets/Realism.ini', 'presets/Realism-DLSS5.ini',
                        'presets/Photoreal.ini', 'presets/Bodycam.ini', 'presets/Cinematic.ini',
                        'presets/Cinematic-GI.ini', 'presets/Film.ini', 'presets/Competitive.ini',
                        'presets/Performance.ini', 'presets/Sharp.ini', 'presets/Debug.ini')
install_data(refrakt_presets, install_dir : get_option('datadir') / 'refrakt' / 'presets')
# per-game effect hints (cli/refrakt_games.py: games info, panel hints, run/inject log)
install_data('game_hints.json', install_dir : get_option('datadir') / 'refrakt')
# games known to ship NVIDIA runtime files (cli/refrakt_nvfiles.py: refrakt nvidia-files)
install_data('nvidia_sources.json', install_dir : get_option('datadir') / 'refrakt')

if get_option('tests') and is_variable('refrakt_core_dep')
  test('presets_valid', executable('test_presets', 'test_presets.cpp',
    dependencies : refrakt_core_dep,
    include_directories : include_directories('../core')),
    args : [meson.project_source_root() / 'shaders/effects/effects.json'] + refrakt_presets,
    env : ['REFRAKT_LOG_FILE=/dev/null'])
endif
