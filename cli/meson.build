# SPDX-License-Identifier: MIT-0
# refrakt command line tool (Python 3, stdlib only) + fish/zsh completions.
# User-local install is done by `refrakt install`; meson install is for packagers.
if get_option('cli').allowed()
  cli_python = find_program('python3', required : get_option('cli'))
  if cli_python.found()
    install_data('refrakt.py', install_dir : get_option('bindir'),
      rename : 'refrakt', install_mode : 'rwxr-xr-x')
    install_data('refrakt_fx.py', install_dir : get_option('libdir') / 'refrakt' / 'python')
    install_data('refrakt_games.py', install_dir : get_option('libdir') / 'refrakt' / 'python')
    install_data('refrakt_framewarp.py', install_dir : get_option('libdir') / 'refrakt' / 'python')
    install_data('refrakt_nvfiles.py', install_dir : get_option('libdir') / 'refrakt' / 'python')
    install_data('refrakt_ngx.py', install_dir : get_option('libdir') / 'refrakt' / 'python')
    install_data('refrakt_setup.py', install_dir : get_option('libdir') / 'refrakt' / 'python')
    # `refrakt setup`'s beta Mesa question
    install_data(meson.project_source_root() / 'tools/zink/fetch-mesa-dev.sh',
      install_dir : get_option('libdir') / 'refrakt', install_mode : 'rwxr-xr-x')
    # gamescope soft fork (`refrakt gamescope ...`) + its patch set, as `refrakt install` lays them out
    install_data(meson.project_source_root() / 'tools/gamescope-softfork/softfork.py',
      install_dir : get_option('libdir') / 'refrakt' / 'python', rename : 'refrakt_gamescope.py')
    install_subdir(meson.project_source_root() / 'patches/gamescope',
      install_dir : get_option('datadir') / 'refrakt' / 'patches' / 'gamescope', strip_directory : true)
    install_data('completions/refrakt.fish',
      install_dir : get_option('datadir') / 'fish' / 'vendor_completions.d')
    install_data('completions/_refrakt',
      install_dir : get_option('datadir') / 'zsh' / 'site-functions')
    if get_option('tests')
      test('cli_nvfiles', cli_python,
        args : [files('tests/test_refrakt_nvfiles.py')],
        env : {'TMPDIR' : meson.current_build_dir()})
      test('cli', cli_python,
        args : [files('tests/test_refrakt_cli.py')],
        env : {'TMPDIR' : meson.current_build_dir()})
      test('cli_setup', cli_python,
        args : [files('tests/test_refrakt_setup.py')],
        env : {'TMPDIR' : meson.current_build_dir()}, timeout : 120)
      test('cli_fx', cli_python,
        args : [files('tests/test_refrakt_fx.py')],
        env : {'TMPDIR' : meson.current_build_dir()})
      test('cli_games', cli_python,
        args : [files('tests/test_refrakt_games.py')],
        env : {'TMPDIR' : meson.current_build_dir(),
               'HOME' : meson.current_build_dir() / 'games-home',
               'XDG_CACHE_HOME' : meson.current_build_dir() / 'games-home' / '.cache'})
    endif
  endif
endif
