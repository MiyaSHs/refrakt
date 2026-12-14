# SPDX-License-Identifier: MIT-0
# effects/accum: "accumulate" FSR2-style temporal accumulator (Stage Temporal),
# running AMD FidelityFX FSR2 GLSL passes (MIT, third_party/fidelityfx).
# Produces refrakt_accum_dep (link_whole: registers the effect at static init).

accum_inc = include_directories('src')

if get_option('tests')
  test('accum_consts', executable('test_accum_consts', 'tests/test_accum_consts.cpp',
    include_directories : accum_inc))
endif

refrakt_accum_dep = disabler()
_ac_glslang = find_program('glslangValidator', required : get_option('accum'))
if vulkan_dep.found() and is_variable('refrakt_core_dep') and _ac_glslang.found()
  _ffx = meson.current_source_dir() / 'third_party' / 'fidelityfx'
  _ffx_defs = ['-DFFX_GPU=1', '-DFFX_GLSL=1',
    '-DFFX_FSR2_OPTION_HDR_COLOR_INPUT=0',
    '-DFFX_FSR2_OPTION_LOW_RESOLUTION_MOTION_VECTORS=1',
    '-DFFX_FSR2_OPTION_JITTERED_MOTION_VECTORS=0',
    '-DFFX_FSR2_OPTION_INVERTED_DEPTH=1',
    '-DFFX_FSR2_OPTION_APPLY_SHARPENING=0',
    '-DFFX_FSR2_OPTION_REPROJECT_USE_LANCZOS_TYPE=0']
  _ffx_hdrs = files(
    'third_party/fidelityfx/gpu/ffx_common_types.h', 'third_party/fidelityfx/gpu/ffx_core.h',
    'third_party/fidelityfx/gpu/ffx_core_glsl.h', 'third_party/fidelityfx/gpu/ffx_core_gpu_common.h',
    'third_party/fidelityfx/gpu/ffx_core_gpu_common_half.h', 'third_party/fidelityfx/gpu/ffx_core_portability.h',
    'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_accumulate.h', 'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_callbacks_glsl.h',
    'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_common.h', 'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_compute_luminance_pyramid.h',
    'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_depth_clip.h', 'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_lock.h',
    'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_postprocess_lock_status.h',
    'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_reconstruct_dilated_velocity_and_previous_depth.h',
    'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_reproject.h', 'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_resources.h',
    'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_sample.h', 'third_party/fidelityfx/gpu/fsr2/ffx_fsr2_upsample.h',
    'third_party/fidelityfx/gpu/spd/ffx_spd.h')

  _ac_spv = [custom_target('accum_prep_spv',
    input : 'shaders/accum_prep.comp', output : 'accum_prep_spv.h',
    command : [_ac_glslang, '-V', '--target-env', 'vulkan1.0', '--vn', 'rfx_accum_prep',
               '@INPUT@', '-o', '@OUTPUT@'])]
  foreach _p : [['luminance_pyramid', 'compute_luminance_pyramid'], ['reconstruct', 'reconstruct_previous_depth'],
                ['depth_clip', 'depth_clip'], ['lock', 'lock'], ['accumulate', 'accumulate']]
    _ac_spv += custom_target('fsr2_' + _p[0] + '_spv',
      input : 'third_party/fidelityfx/shaders/ffx_fsr2_' + _p[1] + '_pass.glsl',
      output : 'fsr2_' + _p[0] + '_spv.h',
      depend_files : _ffx_hdrs,
      command : [_ac_glslang, '-V', '--target-env', 'vulkan1.1', '-S', 'comp', '-I' + _ffx / 'gpu']
                + _ffx_defs + ['--vn', 'rfx_fsr2_' + _p[0], '@INPUT@', '-o', '@OUTPUT@'])
  endforeach

  accum_lib = static_library('refrakt_accum',
    'src/accum_effect.cpp', _ac_spv,
    include_directories : accum_inc,
    dependencies : [refrakt_core_dep, vulkan_dep],
    cpp_args : ['-include', 'cstdint', '-Wno-missing-field-initializers'],
    pic : true)
  refrakt_accum_dep = declare_dependency(link_whole : accum_lib)
  accum_enabled = true
else
  message('accum: needs Vulkan headers, refrakt_core_dep and glslangValidator; skipped')
endif
