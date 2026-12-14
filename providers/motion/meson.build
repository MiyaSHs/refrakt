# SPDX-License-Identifier: MIT-0
# providers/motion: "motion" provider (VK_NV_optical_flow + compute fallback).
# Root usage:  if not get_option('motion').disabled() ; subdir('providers/motion') ; endif
# Exposes: refrakt_motion_dep (link_whole: static registration via registerProvider)
#          refrakt_motion_hooks_dep (device patch only; for the layer's vkCreateDevice)

motion_enabled = false
refrakt_motion_dep = disabler()

_motion_vk = dependency('vulkan', required : get_option('motion'))
_motion_inc = include_directories('include')
# Vulkan structs are initialised as {sType}; that is intended.
_motion_cargs = meson.get_compiler('cpp').get_supported_arguments('-Wno-missing-field-initializers')

# Device-create patch: pure, no core dependency (layer + tests).
refrakt_motion_hooks_lib = static_library('refrakt_motion_hooks',
  'src/device_patch.cpp',
  include_directories : _motion_inc,
  dependencies : _motion_vk,
  cpp_args : _motion_cargs,
  pic : true)
refrakt_motion_hooks_dep = declare_dependency(
  link_with : refrakt_motion_hooks_lib,
  include_directories : _motion_inc,
  dependencies : _motion_vk)

# --- shaders -> SPIR-V word lists (.inc), compiled at build time, never committed
_motion_glslang = find_program('glslangValidator', required : false)
_motion_glslc = find_program('glslc', required : false)
_motion_shaders = ['luma_rgba16f', 'luma_rgb10_a2', 'luma_rgba8', 'pyr_down', 'gm_sad',
                   'gm_pick', 'block_match', 'nvof_convert', 'final', 'cell_conf', 'motion_smooth']
_motion_shader_deps = files('shaders/motion_common.glsl', 'shaders/luma_body.glsl')
_motion_spv = []
if _motion_glslang.found() or _motion_glslc.found()
  foreach s : _motion_shaders
    if _motion_glslang.found()
      _cmd = [_motion_glslang, '-V', '-x', '--target-env', 'vulkan1.0', '@INPUT@', '-o', '@OUTPUT@']
    else
      _cmd = [_motion_glslc, '--target-env=vulkan1.0', '-mfmt=num', '@INPUT@', '-o', '@OUTPUT@']
    endif
    _motion_spv += custom_target('motion_' + s + '_spv',
      input : 'shaders/' + s + '.comp',
      output : s + '.comp.inc',
      command : _cmd,
      depend_files : _motion_shader_deps)
  endforeach
endif

_core = is_variable('refrakt_core_dep') ? get_variable('refrakt_core_dep') : disabler()

if _motion_vk.found() and _motion_spv.length() > 0 and is_variable('refrakt_core_dep')
  refrakt_motion_lib = static_library('refrakt_motion',
    'src/device_state.cpp',
    'src/motion_provider.cpp',
    _motion_spv,
    include_directories : [_motion_inc, include_directories('src')],
    dependencies : [_motion_vk, _core],
    link_with : refrakt_motion_hooks_lib,
    cpp_args : _motion_cargs,
    pic : true)
  # link_whole: the provider registers itself from a static initialiser.
  refrakt_motion_dep = declare_dependency(
    link_whole : refrakt_motion_lib,
    link_with : refrakt_motion_hooks_lib,
    include_directories : _motion_inc,
    dependencies : _motion_vk)
  motion_enabled = true
endif

if get_option('tests') and _motion_vk.found()
  test('motion_math', executable('test_motion',
    'tests/test_motion.cpp',
    include_directories : [_motion_inc, include_directories('src')],
    cpp_args : _motion_cargs,
    dependencies : refrakt_motion_hooks_dep))
endif
