# SPDX-License-Identifier: MIT-0
# effects/screenspace: "refrakt_gtao" (XeGTAO port), "refrakt_ssgi" (AO + GI
# for AI depth, docs/ssgi.md) and "refrakt_ssr" (AMD FidelityFX SSSR + reflections
# denoiser, docs/ssr.md), Stage Scene.
# Produces refrakt_screenspace_dep (link_whole: registers effects at static init).

ss_inc = include_directories('src')

if get_option('tests')
  test('screenspace_logic', executable('test_screenspace_logic', 'tests/test_ss_logic.cpp',
    include_directories : ss_inc))
endif

refrakt_screenspace_dep = disabler()
_ss_glslang = find_program('glslangValidator', required : get_option('screenspace'))
if vulkan_dep.found() and is_variable('refrakt_core_dep') and _ss_glslang.found()
  _ss_hdrs = files('shaders/ss_common.glsl', 'shaders/ss_view.glsl', 'shaders/ss_normals.glsl',
                   'shaders/gtao_atlas.glsl', 'shaders/gtao_depth.glsl', 'shaders/ssgi_bitmask.glsl', 'shaders/ssgi_main.glsl', 'shaders/ssgi_denoise.glsl',
                   'shaders/ssr_common.glsl', 'third_party/xegtao/xegtao.glsl')
  _ss_spv = []
  foreach _s : ['gtao_smooth', 'gtao_prefilter', 'gtao_main', 'gtao_denoise', 'gtao_temporal', 'gtao_apply',
             'ssgi_prefilter', 'ssgi_prep', 'ssgi_main_ao', 'ssgi_main_gi', 'ssgi_temporal', 'ssgi_denoise', 'ssgi_denoise_ao', 'ssgi_apply',
             'ssr_prep', 'ssr_apply']
    _ss_spv += custom_target('ss_' + _s + '_spv',
      input : 'shaders' / _s + '.comp',
      output : _s + '_spv.h',
      depend_files : _ss_hdrs,
      command : [_ss_glslang, '-V', '--target-env', 'vulkan1.0',
                 '-I' + meson.current_source_dir() / 'shaders',
                 '-I' + meson.current_source_dir() / 'third_party' / 'xegtao',
                 '--vn', 'rfx_' + _s, '@INPUT@', '-o', '@OUTPUT@'])
  endforeach
  # AMD FidelityFX SSSR + reflections denoiser (MIT, third_party/fidelityfx-sssr).
  # The FidelityFX core headers (ffx_core*.h, identical v1.1.4) come from accum's copy.
  _sssr = meson.current_source_dir() / 'third_party' / 'fidelityfx-sssr'
  _ffx_core = meson.current_source_dir() / '..' / 'accum' / 'third_party' / 'fidelityfx' / 'gpu'
  _sssr_defs = ['-DFFX_GPU=1', '-DFFX_GLSL=1', '-DFFX_WAVE=1', '-DFFX_SSSR_OPTION_INVERTED_DEPTH=1',
                '-DFFX_SSSR_OPTION_PIXEL_FALLBACK=1', '-DFFX_SSSR_OPTION_HIT_CONFIDENCE=1',
                '-DFFX_DNSR_REFLECTIONS_OPTION_CUSTOM_PREVIOUS_PROJECTION=1']
  _sssr_hdrs = files(
    'third_party/fidelityfx-sssr/gpu/sssr/ffx_sssr_callbacks_glsl.h', 'third_party/fidelityfx-sssr/gpu/sssr/ffx_sssr_classify_tiles.h',
    'third_party/fidelityfx-sssr/gpu/sssr/ffx_sssr_common.h', 'third_party/fidelityfx-sssr/gpu/sssr/ffx_sssr_depth_downsample.h',
    'third_party/fidelityfx-sssr/gpu/sssr/ffx_sssr_intersect.h', 'third_party/fidelityfx-sssr/gpu/sssr/ffx_sssr_prepare_blue_noise_texture.h',
    'third_party/fidelityfx-sssr/gpu/sssr/ffx_sssr_prepare_indirect_args.h', 'third_party/fidelityfx-sssr/gpu/sssr/ffx_sssr_resources.h',
    'third_party/fidelityfx-sssr/gpu/denoiser/ffx_denoiser_reflections_callbacks_glsl.h',
    'third_party/fidelityfx-sssr/gpu/denoiser/ffx_denoiser_reflections_common.h',
    'third_party/fidelityfx-sssr/gpu/denoiser/ffx_denoiser_reflections_config.h',
    'third_party/fidelityfx-sssr/gpu/denoiser/ffx_denoiser_reflections_prefilter.h',
    'third_party/fidelityfx-sssr/gpu/denoiser/ffx_denoiser_reflections_reproject.h',
    'third_party/fidelityfx-sssr/gpu/denoiser/ffx_denoiser_reflections_resolve_temporal.h',
    'third_party/fidelityfx-sssr/gpu/denoiser/ffx_denoiser_resources.h', 'third_party/fidelityfx-sssr/gpu/spd/ffx_spd.h')
  foreach _p : [['sssr_depth', 'sssr/ffx_sssr_depth_downsample_pass'], ['sssr_classify', 'sssr/ffx_sssr_classify_tiles_pass'],
                ['sssr_noise', 'sssr/ffx_sssr_prepare_blue_noise_texture_pass'], ['sssr_args', 'sssr/ffx_sssr_prepare_indirect_args_pass'],
                ['sssr_intersect', 'sssr/ffx_sssr_intersect_pass'], ['dnsr_reproject', 'denoiser/ffx_denoiser_reproject_reflections_pass'],
                ['dnsr_prefilter', 'denoiser/ffx_denoiser_prefilter_reflections_pass'],
                ['dnsr_resolve', 'denoiser/ffx_denoiser_resolve_temporal_reflections_pass']]
    _ss_spv += custom_target(_p[0] + '_spv',
      input : 'third_party/fidelityfx-sssr/shaders/' + _p[1].split('/')[1] + '.glsl',
      output : _p[0] + '_spv.h',
      depend_files : _sssr_hdrs,
      command : [_ss_glslang, '-V', '--target-env', 'vulkan1.1', '-S', 'comp', '-I' + _sssr / 'gpu', '-I' + _ffx_core]
                + _sssr_defs + ['--vn', 'rfx_' + _p[0], '@INPUT@', '-o', '@OUTPUT@'])
  endforeach
  screenspace_lib = static_library('refrakt_screenspace',
    'src/ss_passes.cpp', 'src/gtao_effect.cpp', 'src/ssgi_effect.cpp', 'src/ssr_effect.cpp', _ss_spv,
    include_directories : [ss_inc, include_directories('third_party/fidelityfx-sssr/src')],
    dependencies : [refrakt_core_dep, vulkan_dep],
    cpp_args : ['-include', 'cstdint'],
    pic : true)
  refrakt_screenspace_dep = declare_dependency(link_whole : screenspace_lib)
  screenspace_enabled = true
else
  message('screenspace: needs Vulkan headers, refrakt_core_dep and glslangValidator; skipped')
endif
