# SPDX-License-Identifier: MIT-0
foreach t : ['config', 'order', 'effects_json', 'lowres', 'governor', 'profile', 'fault', 'camera', 'fps_target']
  _exe = executable('test_core_' + t, 'test_' + t + '.cpp',
    dependencies : refrakt_core_dep,
    include_directories : include_directories('..'))
  test('core_' + t, _exe, env : ['REFRAKT_LOG_FILE=/dev/null'])
endforeach
