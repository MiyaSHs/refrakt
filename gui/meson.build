# SPDX-License-Identifier: MIT-0
# refrakt-panel: Qt Quick (QML) app: Play (games), Look (effects), Settings,
# opened by the Home key (overlay) or as a window (`--window`). docs/ui-design.md.
# Root integration: `option('gui', type : 'feature', value : 'auto')` and
# `subdir('gui')` after core (so refrakt_core_dep is visible if it exists).

gui_enabled = false
_gui_opt = get_option('gui')

if not _gui_opt.disabled()
  qt6_dep = dependency('qt6', modules : ['Core', 'Gui', 'Widgets', 'Network', 'Qml', 'Quick', 'QuickControls2'],
                       required : _gui_opt)
  if qt6_dep.found()
    qt6 = import('qt6')
    gui_enabled = true
  endif
endif

# Pure logic (no Qt): INI editing + presets. Unit tested.
gui_logic_lib = static_library('refrakt_panel_logic',
  'src/inidoc.cpp', 'src/presets.cpp', 'src/inject_logic.cpp', 'src/latency_logic.cpp',
  'src/ui_logic.cpp',
  cpp_args : ['-DREFRAKT_PRESETS_DIR="@0@"'.format(
    get_option('prefix') / get_option('datadir') / 'refrakt' / 'presets')],
  install : false)

if get_option('tests')
  test('gui_panel_logic', executable('test_gui_panel_logic',
    'tests/test_panel_logic.cpp',
    link_with : gui_logic_lib),
    suite : 'gui')
endif

if gui_enabled
  gui_deps = [qt6_dep]
  gui_args = []

  # layer-shell-qt overlay (KDE). pkg-config first, then CMake package.
  layershell_dep = dependency('LayerShellQt', required : false)
  if not layershell_dep.found()
    layershell_dep = dependency('LayerShellQt', method : 'cmake',
                                modules : ['LayerShellQt::Interface'], required : false)
  endif
  if layershell_dep.found()
    gui_deps += layershell_dep
    gui_args += '-DREFRAKT_PANEL_HAVE_LAYERSHELL=1'
  endif

  # Auto order / validate via core when available, else `refrakt order auto`.
  gui_with_core = is_variable('refrakt_core_dep')
  if gui_with_core
    gui_deps += get_variable('refrakt_core_dep')
    gui_args += '-DREFRAKT_PANEL_WITH_CORE=1'
  endif

  gui_args += '-DREFRAKT_DATADIR="@0@"'.format(get_option('prefix') / get_option('datadir'))
  gui_args += '-DREFRAKT_PANEL_SOURCE_EFFECTS="@0@"'.format(
    meson.project_source_root() / 'shaders' / 'effects')

  gui_moc = qt6.compile_moc(headers : 'src/backend.h', dependencies : qt6_dep)
  gui_qrc = qt6.compile_resources(sources : 'qml/refrakt-panel.qrc')

  refrakt_panel = executable('refrakt-panel',
    'src/main.cpp', 'src/backend.cpp', 'src/model.cpp', gui_moc, gui_qrc,
    cpp_args : gui_args,
    dependencies : gui_deps,
    link_with : gui_logic_lib,
    install : true)

  if get_option('tests')
    # Loads every page offscreen with a fixture game list; fails on QML warnings.
    _st = meson.current_build_dir() / 'selftest'
    foreach _page : ['play', 'game', 'look', 'add', 'effects', 'save', 'settings']
      test('gui_panel_selftest_' + _page, refrakt_panel,
        args : ['--selftest', '--page', _page, '--games-json', files('tests/games.json'),
                '--screenshot', _st / _page + '.png'],
        env : {'QT_QPA_PLATFORM' : 'offscreen', 'REFRAKT_CONFIG' : _st / 'refrakt.ini',
               'XDG_RUNTIME_DIR' : _st / 'run', 'XDG_CACHE_HOME' : _st / 'cache',
               'REFRAKT_CLI' : '/nonexistent', 'REFRAKT_PRESETS_DIR' : meson.project_source_root() / 'data' / 'presets'},
        suite : 'gui', timeout : 60)
    endforeach

    # Every effect's settings pane (all sections open) and the effect list:
    # no text may be elided, clipped or cut off, and every built-in setting
    # needs a description (user 2026-12-14). Default overlay width, the
    # minimum width and a window.
    foreach _sz : ['560x1000', '480x800', '1040x900']
      test('gui_panel_text_fit_' + _sz, refrakt_panel,
        args : ['--selftest', '--page', 'look', '--check-text', '--size', _sz,
                '--screenshot', _st / 'text-fit-' + _sz + '.png'],
        env : {'QT_QPA_PLATFORM' : 'offscreen', 'REFRAKT_CONFIG' : _st / 'refrakt-textfit.ini',
               'REFRAKT_EFFECTS_DIR' : meson.project_source_root() / 'shaders' / 'effects',
               'XDG_RUNTIME_DIR' : _st / 'run', 'XDG_CACHE_HOME' : _st / 'cache',
               'XDG_CONFIG_HOME' : _st / 'config',
               'REFRAKT_CLI' : '/nonexistent', 'REFRAKT_PRESETS_DIR' : meson.project_source_root() / 'data' / 'presets'},
        suite : 'gui', timeout : 120)
    endforeach

    # Mode audit: what each mode shows / hides (fixture stats.json = a running
    # game; --mode = idle panel forced to a mode). Look: fog_depth + taa with AI
    # depth and estimated motion off (tests/modes.ini).
    _mode_tests = [
      # name, page, extra args, shown, hidden
      ['look_inject', 'look', ['--stats-json', files('tests/stats-inject.json')],
       'gameInputs,depthStatus,motionStatus', 'estimatedInputs,aiDepthSwitch,motionSwitch,engineDepthNote,engineMotionNote,overlayDepthNote'],
      ['settings_inject', 'settings', ['--stats-json', files('tests/stats-inject.json')],
       '', 'depthModelCard,frameLead'],
      ['look_inject_nodepth', 'look', ['--stats-json', files('tests/stats-inject-nodepth.json')],
       'gameInputs,engineDepthNote,engineMotionNote', 'estimatedInputs,aiDepthSwitch,motionSwitch'],
      ['look_overlay', 'look', ['--stats-json', files('tests/stats-overlay.json')],
       'estimatedInputs,aiDepthSwitch,motionSwitch,overlayDepthNote,overlayMotionNote,depthStatus,motionStatus', 'gameInputs'],
      ['settings_overlay', 'settings', ['--stats-json', files('tests/stats-overlay.json')],
       'depthModelCard,frameLead', ''],
      ['look_idle_inject', 'look', ['--mode', 'inject'],
       'gameInputs', 'estimatedInputs,aiDepthSwitch,motionSwitch'],
      ['look_idle', 'look', [],
       'estimatedInputs,aiDepthSwitch,motionSwitch', 'gameInputs,gameHints'],
      # per-game hints (fixture steam_10: taa off, refrakt_ssr off unless, sharpen ok)
      ['look_hints', 'look', ['--game', 'steam_10'],
       'gameHints,applyHintsButton', ''],
    ]
    # GPU gate (user 2026-12-14): AI depth needs CUDA (NVIDIA) or refraktd's Vulkan
    # backend (cooperative matrix, else "slow"); NVIDIA features need an NVIDIA GPU. Mocked with
    # --gpu-vendor: greyed out (disabled, not hidden) on AMD / no GPU, untouched
    # on NVIDIA; Inject mode keeps engine-depth effects on every vendor.
    _gpu_tests = [
      # name, page, extra args, shown, hidden, disabled
      ['look_amd_overlay', 'look', ['--gpu-vendor', 'amd', '--stats-json', files('tests/stats-overlay.json')],
       'aiDepthUnavailableNote,aiDepthSwitch', 'overlayDepthNote',
       'aiDepthSwitch,effectSwitch_refrakt_gtao,effectSwitch_ssao,effectSwitch_dlss5'],
      ['look_amd_inject', 'look', ['--gpu-vendor', 'amd', '--stats-json', files('tests/stats-inject-nodepth.json')],
       'gameInputs,engineDepthNote', 'aiDepthUnavailableNote,estimatedInputs', 'aiFallbackSwitch,effectSwitch_dlss5'],
      # AMD / Intel with refraktd's Vulkan backend: cooperative matrix = AI depth on (experimental
      # note); FMA only = "available (slow)", off (switch greyed, depth effects greyed)
      ['look_amd_vulkan', 'look', ['--gpu-vendor', 'amd:coopmat', '--stats-json', files('tests/stats-overlay.json')],
       'aiDepthVulkanNote,aiDepthSwitch', 'aiDepthUnavailableNote', 'effectSwitch_dlss5'],
      ['look_intel_fma', 'look', ['--gpu-vendor', 'intel:fma', '--stats-json', files('tests/stats-overlay.json')],
       'aiDepthUnavailableNote,aiDepthSwitch', 'aiDepthVulkanNote', 'aiDepthSwitch,effectSwitch_refrakt_gtao'],
      ['settings_amd_vulkan', 'settings', ['--gpu-vendor', 'amd:coopmat', '--mode', 'overlay'],
       'depthModelCard,depthModelVulkanNote', 'depthModelUnavailable', 'smoothMotionSwitch'],
      ['look_none_idle', 'look', ['--gpu-vendor', 'none'],
       'aiDepthUnavailableNote', '', 'aiDepthSwitch,effectSwitch_dlss_dlaa'],
      ['settings_amd', 'settings', ['--gpu-vendor', 'amd', '--mode', 'overlay'],
       'depthModelCard,depthModelUnavailable', '',
       'smoothMotionSwitch,latLowestRadio,depthModel_quality,dlss5Refresh,nvFilesRefresh'],
      ['settings_nvidia', 'settings', ['--gpu-vendor', 'nvidia', '--mode', 'overlay'],
       'depthModelCard', 'depthModelUnavailable', ''],
      ['look_nvidia', 'look', ['--gpu-vendor', 'nvidia', '--stats-json', files('tests/stats-overlay.json')],
       'overlayDepthNote', 'aiDepthUnavailableNote', ''],
    ]
    foreach _t : _gpu_tests
      _ini = configure_file(input : 'tests/modes.ini', output : 'gpu-' + _t[0] + '.ini', copy : true)
      test('gui_panel_gpu_' + _t[0], refrakt_panel,
        args : ['--selftest', '--page', _t[1], '--games-json', files('tests/games.json'),
                '--screenshot', _st / 'gpu-' + _t[0] + '.png',
                '--expect-shown', _t[3], '--expect-hidden', _t[4], '--expect-disabled', _t[5]] + _t[2],
        env : {'QT_QPA_PLATFORM' : 'offscreen', 'REFRAKT_CONFIG' : _ini.full_path(),
               'REFRAKT_EFFECTS_DIR' : meson.project_source_root() / 'shaders' / 'effects',
               'XDG_RUNTIME_DIR' : _st / 'run', 'XDG_CACHE_HOME' : _st / 'cache',
               'REFRAKT_CLI' : '/nonexistent', 'REFRAKT_PRESETS_DIR' : meson.project_source_root() / 'data' / 'presets'},
        suite : 'gui', timeout : 60)
    endforeach
    # Settings page texts (latency, frame-rate target, depth model ...) at the
    # minimum width and the default overlay width.
    foreach _sz : ['480x800', '560x1000']
      test('gui_panel_text_fit_settings_' + _sz, refrakt_panel,
        args : ['--selftest', '--page', 'settings', '--check-text', '--size', _sz, '--mode', 'overlay',
                '--screenshot', _st / 'text-fit-settings-' + _sz + '.png', '--expect-shown', 'fpsTarget,fpsTargetHint'],
        env : {'QT_QPA_PLATFORM' : 'offscreen', 'REFRAKT_CONFIG' : _st / 'refrakt-textfit-settings.ini',
               'XDG_RUNTIME_DIR' : _st / 'run', 'XDG_CACHE_HOME' : _st / 'cache',
               'XDG_CONFIG_HOME' : _st / 'config',
               'REFRAKT_CLI' : '/nonexistent', 'REFRAKT_PRESETS_DIR' : meson.project_source_root() / 'data' / 'presets'},
        suite : 'gui', timeout : 120)
    endforeach
    # text fit with every gate note shown (AMD, Overlay mode)
    test('gui_panel_text_fit_amd', refrakt_panel,
      args : ['--selftest', '--page', 'look', '--check-text', '--size', '480x800', '--gpu-vendor', 'amd',
              '--mode', 'overlay', '--screenshot', _st / 'text-fit-amd.png'],
      env : {'QT_QPA_PLATFORM' : 'offscreen', 'REFRAKT_CONFIG' : _st / 'refrakt-textfit.ini',
             'REFRAKT_EFFECTS_DIR' : meson.project_source_root() / 'shaders' / 'effects',
             'XDG_RUNTIME_DIR' : _st / 'run', 'XDG_CACHE_HOME' : _st / 'cache',
             'XDG_CONFIG_HOME' : _st / 'config',
             'REFRAKT_CLI' : '/nonexistent', 'REFRAKT_PRESETS_DIR' : meson.project_source_root() / 'data' / 'presets'},
      suite : 'gui', timeout : 120)

    # Effect order drag & drop (user 2026-12-14): a real mouse drag of film_grain
    # to second place in an auto-ordered look: saved in one config write, auto order
    # switched off with the inline "Custom order" note, the order warning shown
    # on the row; then Alt+Up (keyboard) moves a row too.
    test('gui_panel_order_drag', refrakt_panel,
      args : ['--selftest', '--page', 'look', '--drag', 'film_grain:1', '--size', '560x1000',
              '--config-from', files('tests/order.ini'),
              '--screenshot', _st / 'order-drag.png',
              '--expect-shown', 'customOrderNote,customOrderUndo'],
      env : {'QT_QPA_PLATFORM' : 'offscreen', 'REFRAKT_CONFIG' : _st / 'order-drag.ini',
             'REFRAKT_EFFECTS_DIR' : meson.project_source_root() / 'shaders' / 'effects',
             'XDG_RUNTIME_DIR' : _st / 'run', 'XDG_CACHE_HOME' : _st / 'cache',
             'REFRAKT_CLI' : '/nonexistent', 'REFRAKT_PRESETS_DIR' : meson.project_source_root() / 'data' / 'presets'},
      suite : 'gui', timeout : 60)
    # Optional heavy parts popup (fixture look tests/presets-options/Cinematic.ini):
    # NVIDIA without the DLSS 5 runtime (DLSS 5 greyed, 4K costs from stats),
    # AMD (both greyed), NVIDIA idle with everything available (1080p costs).
    _opt_tests = [
      ['nvidia-noruntime', ['--gpu-vendor', 'nvidia', '--stats-json', files('tests/stats-overlay.json')], '0',
       'presetOptionsPopup,presetOption_refrakt_ssgi,presetOptionsButton', 'presetOption_dlss5'],
      ['amd', ['--gpu-vendor', 'amd', '--mode', 'overlay'], '0',
       'presetOptionsPopup', 'presetOption_refrakt_ssgi,presetOption_dlss5'],
      ['nvidia', ['--gpu-vendor', 'nvidia'], '1', 'presetOptionsPopup,presetOption_dlss5', ''],
    ]
    foreach _t : _opt_tests
      _ini = configure_file(input : 'tests/options.ini', output : 'options-' + _t[0] + '.ini', copy : true)
      test('gui_panel_options_' + _t[0], refrakt_panel,
        args : ['--selftest', '--page', 'options', '--size', '560x1000',
                '--screenshot', _st / 'options-' + _t[0] + '.png',
                '--expect-shown', _t[3], '--expect-disabled', _t[4]] + _t[1],
        env : {'QT_QPA_PLATFORM' : 'offscreen', 'REFRAKT_CONFIG' : _ini.full_path(),
               'REFRAKT_DLSS5_RUNTIME' : _t[2],
               'XDG_RUNTIME_DIR' : _st / 'run', 'XDG_CACHE_HOME' : _st / 'cache',
               'REFRAKT_CLI' : '/nonexistent',
               'REFRAKT_PRESETS_DIR' : meson.current_source_dir() / 'tests' / 'presets-options'},
        suite : 'gui', timeout : 60)
    endforeach

    foreach _t : _mode_tests
      _ini = configure_file(input : 'tests/modes.ini', output : 'modes-' + _t[0] + '.ini', copy : true)
      test('gui_panel_mode_' + _t[0], refrakt_panel,
        args : ['--selftest', '--page', _t[1], '--games-json', files('tests/games.json'),
                '--screenshot', _st / 'mode-' + _t[0] + '.png',
                '--expect-shown', _t[3], '--expect-hidden', _t[4]] + _t[2],
        env : {'QT_QPA_PLATFORM' : 'offscreen', 'REFRAKT_CONFIG' : _ini.full_path(),
               'XDG_RUNTIME_DIR' : _st / 'run', 'XDG_CACHE_HOME' : _st / 'cache',
               'REFRAKT_CLI' : '/nonexistent', 'REFRAKT_PRESETS_DIR' : meson.project_source_root() / 'data' / 'presets'},
        suite : 'gui', timeout : 60)
    endforeach
  endif

  install_data('refrakt-panel.desktop',
    install_dir : get_option('datadir') / 'applications')

  summary({'layer-shell-qt' : layershell_dep.found(), 'core ordering' : gui_with_core},
          section : 'refrakt-panel')
endif
