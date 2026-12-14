# SPDX-License-Identifier: MIT-0
# Analysis providers: scene_cut, hud_mask, luma_pyramid.
# Root usage:  analysis_opt = get_option('analysis'); if analysis_opt.allowed() subdir('providers/analysis') endif
# Produces: refrakt_analysis_dep (static lib, link_whole recommended) and the
# 'analysis_logic' unit test.

analysis_inc = include_directories('include', 'src')

# Pure logic unit test (no Vulkan, no core).
if get_option('tests')
  analysis_test = executable('test_analysis_logic', 'tests/test_analysis_logic.cpp',
    include_directories : analysis_inc)
  test('analysis_logic', analysis_test)
endif

_analysis_glslang = find_program('glslangValidator', required : false)
_analysis_core = is_variable('refrakt_core_dep') ? get_variable('refrakt_core_dep') : disabler()
_analysis_vk = dependency('vulkan', required : false)

if _analysis_glslang.found() and _analysis_vk.found() and _analysis_core.found()
  _analysis_spv_headers = []
  foreach s : ['luma_down', 'scene_hist', 'scene_decide', 'hud_update', 'hud_refine']
    _analysis_spv_headers += custom_target(s + '_spv_h',
      input : 'shaders' / s + '.comp',
      output : s + '_spv.h',
      command : [_analysis_glslang, '-V', '--target-env', 'vulkan1.0',
                 '--vn', s + '_spv', '@INPUT@', '-o', '@OUTPUT@'])
  endforeach

  refrakt_analysis_lib = static_library('refrakt_analysis',
    'src/vk_util.cpp', 'src/luma_pyramid.cpp', 'src/luma_pyramid_provider.cpp',
    'src/scene_cut.cpp', 'src/hud_mask.cpp', 'src/register.cpp',
    _analysis_spv_headers,
    include_directories : analysis_inc,
    dependencies : [_analysis_vk, _analysis_core, cpp.find_library('dl', required : false)],
    cpp_args : ['-fvisibility=hidden', '-Wno-missing-field-initializers'],
    pic : true)

  refrakt_analysis_dep = declare_dependency(
    link_whole : refrakt_analysis_lib,
    include_directories : include_directories('include'),
    dependencies : _analysis_vk)
  analysis_enabled = true
else
  refrakt_analysis_dep = disabler()
  analysis_enabled = false
  warning('analysis providers disabled: need glslangValidator, vulkan headers and refrakt_core_dep')
endif
