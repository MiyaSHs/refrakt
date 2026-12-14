# SPDX-License-Identifier: MIT-0
# effects/temporal: "taa" and "stabilize" (Stage::Temporal).
#
# Expects from the root / earlier subdirs:
#   get_option('temporal') (feature), get_option('tests'),
#   shaders_enabled, shader_compiler_kind, glslang      (shaders/meson.build)
#   vulkan_dep                                           (root)
#   refrakt_core_dep                                     (core/meson.build)
#   refrakt_dispatch_dep  [optional]                     (layer: include dir of dispatch.h)
# Produces: refrakt_temporal_dep (link_whole, registers effects at static init),
#           temporal_enabled (bool).

temporal_inc = include_directories('src')

temporal_logic_lib = static_library('refrakt_temporal_logic',
  'src/temporal_logic.cpp',
  include_directories : temporal_inc)
temporal_logic_dep = declare_dependency(
  link_with : temporal_logic_lib,
  include_directories : temporal_inc)

if get_option('tests')
  test('temporal_logic', executable('test_temporal_logic',
    'tests/test_temporal_logic.cpp',
    dependencies : temporal_logic_dep))
endif

temporal_enabled = false
_temporal_ok = not get_option('temporal').disabled() and shaders_enabled \
  and vulkan_dep.found() and is_variable('refrakt_core_dep')

if not _temporal_ok and get_option('temporal').enabled()
  error('temporal enabled but shaders/vulkan/refrakt_core_dep are unavailable')
endif

if _temporal_ok
  if shader_compiler_kind == 'glslangValidator'
    _temporal_spv_cmd = [glslang, '-V', '--target-env', 'vulkan1.0', '-x',
      '-I' + meson.current_source_dir() / 'shaders', '@INPUT@', '-o', '@OUTPUT@']
    _temporal_braced = '0'
  else
    _temporal_spv_cmd = [glslang, '--target-env=vulkan1.0', '-mfmt=c',
      '-I' + meson.current_source_dir() / 'shaders', '@INPUT@', '-o', '@OUTPUT@']
    _temporal_braced = '1'
  endif

  _temporal_spv = []
  foreach _s : ['taa', 'stabilize', 'temporal_resolve']
    _temporal_spv += custom_target('temporal_' + _s + '_spv',
      input : 'shaders' / _s + '.comp',
      output : _s + '.spv.inc',
      command : _temporal_spv_cmd,
      depend_files : files('shaders/temporal_common.glsl'))
  endforeach

  _temporal_deps = [refrakt_core_dep, vulkan_dep, temporal_logic_dep]
  if is_variable('refrakt_dispatch_dep')
    _temporal_deps += refrakt_dispatch_dep
  endif

  refrakt_temporal_lib = static_library('refrakt_temporal',
    ['src/temporal_effect.cpp'] + _temporal_spv,
    cpp_args : ['-DREFRAKT_SPV_BRACED=' + _temporal_braced],
    dependencies : _temporal_deps,
    include_directories : temporal_inc)
  refrakt_temporal_dep = declare_dependency(
    link_whole : refrakt_temporal_lib,
    dependencies : temporal_logic_dep)
  temporal_enabled = true
endif
