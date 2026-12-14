# SPDX-License-Identifier: MIT-0
# shaders/effects: GLSL compute effects (+ effects.json) and the C++ effects
# (bloom, lut). Included from the root with subdir('shaders/effects').
#
# Uses `glslang` / `shader_compiler_kind` from shaders/meson.build when present,
# otherwise finds a compiler itself. C++ effects need `refrakt_core_dep`
# (from core/) and glslangValidator (for --vn header generation).

fx_datadir = get_option('datadir') / 'refrakt' / 'effects'

if is_variable('shader_compiler_kind')
  fx_kind = shader_compiler_kind
  fx_compiler = glslang
else
  fx_kind = 'none'
  fx_compiler = find_program('glslangValidator', required : false)
  if fx_compiler.found()
    fx_kind = 'glslangValidator'
  else
    fx_compiler = find_program('glslc', required : false)
    if fx_compiler.found()
      fx_kind = 'glslc'
    endif
  endif
endif

fx_shaders = [
  'passthrough', 'debug_tint', 'sharpen', 'clarity', 'vignette', 'split_view',
  'color_grade', 'tonemap', 'film_grain', 'chromatic_aberration', 'lens_distortion',
  'fog_depth', 'ssao', 'dof', 'outline', 'toon',
  'debug_depth', 'debug_depth_align', 'debug_motion', 'debug_hud_mask', 'debug_confidence', 'rfx_upsample',
]
fx_include = files('include/refrakt_common.glsl', 'include/refrakt_depth.glsl',
  'include/refrakt_debug.glsl', 'include/refrakt_camera.glsl')

fx_spirv = []
if fx_kind == 'glslangValidator'
  foreach s : fx_shaders
    fx_spirv += custom_target('fx_' + s,
      input : s + '.comp',
      output : s + '.comp.spv',
      depend_files : fx_include,
      command : [fx_compiler, '-V', '--target-env', 'vulkan1.0',
                 '-I' + meson.current_source_dir(), '@INPUT@', '-o', '@OUTPUT@'],
      install : true, install_dir : fx_datadir)
  endforeach
elif fx_kind == 'glslc'
  foreach s : fx_shaders
    fx_spirv += custom_target('fx_' + s,
      input : s + '.comp',
      output : s + '.comp.spv',
      depend_files : fx_include,
      command : [fx_compiler, '--target-env=vulkan1.0',
                 '-I' + meson.current_source_dir(), '@INPUT@', '-o', '@OUTPUT@'],
      install : true, install_dir : fx_datadir)
  endforeach
endif

if fx_kind != 'none'
  # effects.json next to the .spv files (a build dir works as
  # REFRAKT_EFFECTS_DIR=<builddir>/shaders/effects), without the entries of
  # effects this build lacks: dlss_dlaa exists only with -Ddlss=enabled, and
  # the panel lists every effects.json entry ("unknown effect dlss_dlaa").
  # `refrakt install` installs this filtered copy from the build dir.
  fx_drop = []
  if not get_option('dlss').enabled()
    fx_drop += 'dlss_dlaa'
  endif
  if not get_option('dlss5').allowed()
    fx_drop += 'dlss5'
  endif
  fx_py = find_program('python3', required : false)
  if fx_py.found()
    configure_file(input : 'effects.json', output : 'effects.json',
      command : [fx_py, meson.current_source_dir() / 'filter_effects_json.py', '@INPUT@', '@OUTPUT@'] + fx_drop,
      install : true, install_dir : fx_datadir)
  else
    install_data('effects.json', install_dir : fx_datadir)
    configure_file(input : 'effects.json', output : 'effects.json', copy : true)
  endif
  fx_shaders_target = alias_target('effects_shaders', fx_spirv)
endif

# ---- pure-logic library + test (no Vulkan needed) --------------------------
refrakt_fx_cube_lib = static_library('refrakt_fx_cube', 'cpp/cube_lut.cpp',
  include_directories : include_directories('cpp'))
refrakt_fx_cube_dep = declare_dependency(link_with : refrakt_fx_cube_lib,
  include_directories : include_directories('cpp'))

if get_option('tests')
  test('fx_cube_lut', executable('test_fx_cube_lut', 'tests/test_cube_lut.cpp',
    dependencies : refrakt_fx_cube_dep))
endif

# ---- C++ effects (bloom, lut) ----------------------------------------------
refrakt_effects_cpp_dep = disabler()
if fx_kind == 'glslangValidator' and is_variable('refrakt_core_dep')
  fx_cpp_spv_h = []
  foreach s : ['lut_apply', 'bloom_pass', 'local_tonemap_pass', 'auto_exposure_meter', 'auto_exposure_apply']
    fx_cpp_spv_h += custom_target('fx_cpp_' + s,
      input : 'cpp/shaders/' + s + '.comp',
      output : s + '_spv.h',
      command : [fx_compiler, '-V', '--target-env', 'vulkan1.0',
                 '--vn', 'rfx_' + s + '_spv', '@INPUT@', '-o', '@OUTPUT@'])
  endforeach
  refrakt_effects_cpp_lib = static_library('refrakt_effects_cpp',
    'cpp/fx_util.cpp', 'cpp/lut_effect.cpp', 'cpp/bloom_effect.cpp', 'cpp/tonal_effects.cpp', fx_cpp_spv_h,
    cpp_args : ['-include', 'cstdint'],
    dependencies : [refrakt_core_dep, refrakt_fx_cube_dep])
  # Effects self-register at static init: consumers must link_whole.
  refrakt_effects_cpp_dep = declare_dependency(
    link_whole : [refrakt_effects_cpp_lib, refrakt_fx_cube_lib])
elif fx_kind != 'glslangValidator'
  message('effects: C++ effects (bloom, lut) need glslangValidator; skipped')
endif
