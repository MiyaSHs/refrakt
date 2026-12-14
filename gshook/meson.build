# SPDX-License-Identifier: MIT-0
# librefrakt_gamescope.so: refrakt's effect chain inside gamescope's composite
# (soft-fork patch patches/gamescope/0002, ABI include/refrakt/gamescope_hook.h).
# Root: subdir('gshook') after layer (same module deps as the layer).

if not (get_option('gshook').allowed() and vulkan_dep.found())
  subdir_done()
endif

gshook_cpp_args = meson.get_compiler('cpp').get_supported_arguments('-Wno-missing-field-initializers')

if get_option('tests')
  test('gshook_logic',
    executable('test_gshook_logic', 'tests/test_gshook_logic.cpp',
      include_directories : [include_directories('src'), refrakt_core_inc],
      dependencies : vulkan_dep, cpp_args : gshook_cpp_args))
endif

if not is_variable('refrakt_core_dep')
  warning('gshook: refrakt_core_dep not defined; skipping librefrakt_gamescope.so')
  subdir_done()
endif
gshook_glslang = find_program('glslangValidator', required : get_option('gshook').enabled())
if not gshook_glslang.found()
  subdir_done()
endif

gshook_layer_shaders = meson.project_source_root() / 'layer' / 'shaders'
gshook_hdrs = [custom_target('gs_copy_in',
  input : 'shaders/gs_copy_in.comp', output : 'gs_copy_in.h',
  depend_files : files('../layer/shaders/hdr_transfer.glsl'),
  command : [gshook_glslang, '-V', '--target-env', 'vulkan1.0', '-I' + gshook_layer_shaders,
             '--vn', 'gs_copy_in', '-o', '@OUTPUT@', '@INPUT@'])]
foreach v : [['rgba8', '-DFMT=rgba8'], ['rgb10a2', '-DFMT=rgb10_a2'], ['rgba16f', '-DFMT=rgba16f']]
  gshook_hdrs += custom_target('gs_copy_out_' + v[0],
    input : '../layer/shaders/copy_out.comp', output : 'gs_copy_out_' + v[0] + '.h',
    depend_files : files('../layer/shaders/hdr_transfer.glsl'),
    command : [gshook_glslang, '-V', '--target-env', 'vulkan1.0', v[1], '-I' + gshook_layer_shaders,
               '--vn', 'gs_copy_out_' + v[0], '-o', '@OUTPUT@', '@INPUT@'])
endforeach

gshook_deps = [vulkan_dep, refrakt_core_dep]
gshook_defs = []
# Same module set as the layer; registrations need their link_whole deps.
# Keep in step with layer/meson.build: an effect module missing here makes its
# effects "unknown" in post mode (refrakt_gtao was, 2026-12-10). dlss_dlaa is
# left out: it needs NGX device extensions gamescope's device does not enable.
foreach _m : [['refrakt_effects_cpp_dep', ''], ['refrakt_temporal_dep', ''], ['refrakt_latewarp_dep', ''],
              ['refrakt_accum_dep', ''], ['refrakt_screenspace_dep', ''], ['refrakt_dlss5_dep', ''],
              ['refrakt_motion_dep', '-DREFRAKT_HAVE_MOTION=1'],
              ['refrakt_analysis_dep', '-DREFRAKT_HAVE_ANALYSIS=1'],
              ['refrakt_depth_provider_dep', '-DREFRAKT_HAVE_DEPTH=1'],
              ['refrakt_fx_dep', '-DREFRAKT_HAVE_FX=1'],
              ['refrakt_input_dep', '']]
  if is_variable(_m[0]) and get_variable(_m[0]).found()
    gshook_deps += get_variable(_m[0])
    if _m[1] != ''
      gshook_defs += _m[1]
    endif
  endif
endforeach

refrakt_gshook = shared_library('refrakt_gamescope',
  'src/gshook.cpp', gshook_hdrs,
  include_directories : include_directories('src'),
  dependencies : gshook_deps,
  cpp_args : gshook_cpp_args + gshook_defs,
  gnu_symbol_visibility : 'hidden',
  link_args : ['-Wl,--exclude-libs,ALL', '-Wl,-Bsymbolic', '-Wl,-z,nodelete'],
  install : true,
  install_dir : get_option('libdir') / 'refrakt',
)
