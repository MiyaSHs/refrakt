# SPDX-License-Identifier: MIT-0
# effects/latewarp: "late_warp" mouse late-warp effect (Stage FinalLook).
# Produces refrakt_latewarp_dep (link_whole: registers the effect at static init).

latewarp_inc = include_directories('src')
latewarp_logic_lib = static_library('refrakt_latewarp_logic',
  'src/warp_math.cpp', 'src/motion_history.cpp', 'src/input_logic.cpp', 'src/calibration.cpp',
  include_directories : latewarp_inc, pic : true)

if get_option('tests')
  test('latewarp_logic', executable('test_latewarp_logic', 'tests/test_latewarp.cpp',
    link_with : latewarp_logic_lib, include_directories : latewarp_inc))
  test('latewarp_sim', executable('test_latewarp_sim', 'tests/test_latewarp_sim.cpp',
    link_with : latewarp_logic_lib, include_directories : latewarp_inc), timeout : 120)
endif

refrakt_latewarp_dep = disabler()
# Shared evdev input reader (late_warp mouse motion + the layer's .fx input feed).
refrakt_input_dep = disabler()
if is_variable('refrakt_core_dep')
  refrakt_input_lib = static_library('refrakt_input',
    'src/input_evdev.cpp', 'src/input_logic.cpp', 'src/motion_history.cpp',
    include_directories : latewarp_inc,
    dependencies : [refrakt_core_dep, dependency('threads')],
    pic : true)
  refrakt_input_dep = declare_dependency(link_with : refrakt_input_lib,
    include_directories : latewarp_inc)
endif
_lw_glslang = find_program('glslangValidator', required : false)
if vulkan_dep.found() and is_variable('refrakt_core_dep') and _lw_glslang.found()
  _lw_spv = custom_target('latewarp_spv',
    input : 'shaders/late_warp.comp',
    output : 'late_warp_spv.h',
    command : [_lw_glslang, '-V', '--target-env', 'vulkan1.0',
               '--vn', 'rlw_late_warp_spv', '@INPUT@', '-o', '@OUTPUT@'])
  _lw_luma_spv = custom_target('latewarp_luma_spv',
    input : 'shaders/late_warp_luma.comp',
    output : 'late_warp_luma_spv.h',
    command : [_lw_glslang, '-V', '--target-env', 'vulkan1.0',
               '--vn', 'rlw_late_warp_luma_spv', '@INPUT@', '-o', '@OUTPUT@'])
  latewarp_lib = static_library('refrakt_latewarp',
    'src/late_warp_effect.cpp', 'src/warp_math.cpp', 'src/calibration.cpp', _lw_spv, _lw_luma_spv,
    include_directories : latewarp_inc,
    dependencies : [refrakt_core_dep, vulkan_dep, refrakt_input_dep, dependency('threads')],
    cpp_args : ['-include', 'cstdint', '-Wno-missing-field-initializers'],
    pic : true)
  refrakt_latewarp_dep = declare_dependency(link_whole : latewarp_lib)
  latewarp_enabled = true
else
  message('latewarp: needs Vulkan headers, refrakt_core_dep and glslangValidator; skipped')
endif
