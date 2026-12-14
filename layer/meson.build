# SPDX-License-Identifier: MIT-0
# Vulkan layer libVkLayer_refrakt.so + implicit layer manifest.
# Root: subdir('layer') after core (refrakt_core_dep) and latency (refrakt_latency_dep, optional).

# Injection blocklist + refrakt-blockcheck helper (no Vulkan needed; always built).
subdir('blocklist')

if not (get_option('layer').allowed() and vulkan_dep.found())
  subdir_done()
endif

layer_cpp_args = meson.get_compiler('cpp').get_supported_arguments(
  '-Wno-missing-field-initializers')

# ---- pure logic (also unit tested without core) --------------------------
layer_logic = static_library('refrakt_layer_logic', 'src/logic.cpp', 'src/inj_logic.cpp', 'src/hdr.cpp', 'src/cam_logic.cpp',
  'src/jitter_logic.cpp', 'src/engine_profile.cpp', 'src/engine_rules.cpp',
  include_directories : refrakt_core_inc,
  dependencies : vulkan_dep, pic : true, cpp_args : layer_cpp_args)

if get_option('tests')
  test('layer_logic',
    executable('test_layer_logic', 'tests/test_logic.cpp',
      link_with : layer_logic, dependencies : vulkan_dep,
      include_directories : include_directories('src'), cpp_args : layer_cpp_args))
  test('layer_inj_logic',
    executable('test_inj_logic', 'tests/test_inj_logic.cpp',
      link_with : layer_logic, dependencies : vulkan_dep,
      include_directories : include_directories('src'), cpp_args : layer_cpp_args))
  test('layer_engine_profile',
    executable('test_engine_profile', 'tests/test_engine_profile.cpp',
      link_with : layer_logic, dependencies : vulkan_dep,
      include_directories : include_directories('src'), cpp_args : layer_cpp_args))
  test('layer_cam_logic',
    executable('test_cam_logic', 'tests/test_cam_logic.cpp',
      link_with : layer_logic, dependencies : vulkan_dep,
      include_directories : include_directories('src'), cpp_args : layer_cpp_args))
  test('layer_jitter_logic',
    executable('test_jitter_logic', 'tests/test_jitter_logic.cpp',
      link_with : layer_logic, dependencies : vulkan_dep,
      include_directories : include_directories('src'), cpp_args : layer_cpp_args))
  test('layer_hdr',
    executable('test_layer_hdr', 'tests/test_hdr.cpp',
      link_with : layer_logic, dependencies : vulkan_dep,
      include_directories : [include_directories('src'), refrakt_core_inc], cpp_args : layer_cpp_args))
endif

if not is_variable('refrakt_core_dep')
  warning('layer: refrakt_core_dep not defined (core not built before layer); skipping libVkLayer_refrakt.so')
  subdir_done()
endif

# ---- copy shaders -> SPIR-V headers (build time, never committed) --------
layer_glslang = find_program('glslangValidator', required : get_option('layer').enabled())
if not layer_glslang.found()
  warning('layer: glslangValidator not found; skipping libVkLayer_refrakt.so')
  subdir_done()
endif

layer_shader_hdrs = []
foreach dir : ['in', 'out']
  foreach v : [['rgba8', '-DFMT=rgba8'], ['rgb10a2', '-DFMT=rgb10_a2'],
               ['rgba16f', '-DFMT=rgba16f'], ['noformat', '-DNOFMT']]
    name = 'copy_' + dir + '_' + v[0]
    layer_shader_hdrs += custom_target(name,
      input : 'shaders/copy_' + dir + '.comp',
      output : name + '.h',
      depend_files : files('shaders/hdr_transfer.glsl'),
      command : [layer_glslang, '-V', '--target-env', 'vulkan1.0', v[1],
                 '-I' + meson.current_source_dir() / 'shaders',
                 '--vn', name, '-o', '@OUTPUT@', '@INPUT@'])
  endforeach
endforeach

# injector mode: depth resolve (single-sample / MSAA) + probe
foreach v : [['depth_resolve_ss', 'depth_resolve.comp', []], ['depth_resolve_ms', 'depth_resolve.comp', ['-DMS']],
             ['depth_probe', 'depth_probe.comp', []], ['depth_calib', 'depth_calib.comp', []],
             ['engine_motion', 'engine_motion.comp', []], ['hud_split', 'hud_split.comp', []],
             ['gbuf_fit', 'gbuf_fit.comp', []], ['gbuf_solve', 'gbuf_solve.comp', []],
             ['gbuf_decode', 'gbuf_decode.comp', []]]
  layer_shader_hdrs += custom_target(v[0],
    input : 'shaders/' + v[1],
    output : v[0] + '.h',
    command : [layer_glslang, '-V', '--target-env', 'vulkan1.0'] + v[2] +
              ['--vn', v[0], '-o', '@OUTPUT@', '@INPUT@'])
endforeach

# REFRAKT_DUMP readback (debug_dump.cpp)
layer_shader_hdrs += custom_target('debug_dump_spv',
  input : 'shaders/debug_dump.comp',
  output : 'debug_dump_spv.h',
  command : [layer_glslang, '-V', '--target-env', 'vulkan1.0', '--vn', 'debug_dump_spv', '-o', '@OUTPUT@', '@INPUT@'])

layer_deps = [vulkan_dep, refrakt_core_dep]
layer_defs = []
layer_zlib = dependency('zlib', required : false)
if layer_zlib.found()
  layer_deps += layer_zlib
  layer_defs += '-DREFRAKT_HAVE_ZLIB=1'
endif
if is_variable('refrakt_latency_dep') and refrakt_latency_dep.found()
  layer_deps += refrakt_latency_dep
  layer_defs += '-DREFRAKT_HAVE_LATENCY=1'
endif
# Effects and providers register themselves at static init; their deps use
# link_whole so the registrations end up in libVkLayer_refrakt.so.
foreach _m : [['refrakt_effects_cpp_dep', ''], ['refrakt_temporal_dep', ''], ['refrakt_latewarp_dep', ''], ['refrakt_accum_dep', ''], ['refrakt_screenspace_dep', ''],
              ['refrakt_dlss5_dep', ''],
              ['refrakt_motion_dep', '-DREFRAKT_HAVE_MOTION=1'],
              ['refrakt_analysis_dep', '-DREFRAKT_HAVE_ANALYSIS=1'],
              ['refrakt_depth_provider_dep', '-DREFRAKT_HAVE_DEPTH=1'],
              ['refrakt_fx_dep', '-DREFRAKT_HAVE_FX=1'],
              ['refrakt_input_dep', '-DREFRAKT_HAVE_INPUT=1'],
              ['refrakt_dlss_dep', '-DREFRAKT_HAVE_DLSS=1']]
  if is_variable(_m[0]) and get_variable(_m[0]).found()
    layer_deps += get_variable(_m[0])
    if _m[1] != ''
      layer_defs += _m[1]
    endif
  endif
endforeach

refrakt_layer = shared_library('VkLayer_refrakt',
  'src/layer.cpp', 'src/swapchain.cpp', 'src/blockguard.cpp', 'src/injector.cpp', 'src/probe.cpp',
  'src/input_feed.cpp', 'src/debug_dump.cpp', 'src/layer_order.cpp',
  layer_shader_hdrs,
  link_with : [layer_logic, refrakt_blocklist],
  include_directories : refrakt_blocklist_inc,
  dependencies : layer_deps,
  cpp_args : layer_cpp_args + layer_defs,
  gnu_symbol_visibility : 'hidden',
  link_args : ['-Wl,--exclude-libs,ALL', '-Wl,-Bsymbolic', '-Wl,-z,nodelete'],
  install : true,
)

# Manifests: the template's first line is an SPDX comment (JSON has no comments),
# stripped here; @LIB_PATH@ is substituted.
layer_sed = find_program('sed')
layer_lib_installed = get_option('prefix') / get_option('libdir') / 'libVkLayer_refrakt.so'
custom_target('layer_manifest',
  input : 'VkLayer_refrakt.json.in',
  output : 'VkLayer_refrakt.json',
  command : [layer_sed, '-e', '1d', '-e', 's#@LIB_PATH@#' + layer_lib_installed + '#', '@INPUT@'],
  capture : true,
  install : true,
  install_dir : get_option('datadir') / 'vulkan' / 'implicit_layer.d')

# Build-tree manifest for development (absolute path into the build dir):
#   VK_ADD_IMPLICIT_LAYER_PATH=<dir containing only this file> REFRAKT=1 ...
custom_target('layer_manifest_dev',
  input : 'VkLayer_refrakt.json.in',
  output : 'VkLayer_refrakt_dev.json',
  command : [layer_sed, '-e', '1d', '-e',
             's#@LIB_PATH@#' + (meson.current_build_dir() / 'libVkLayer_refrakt.so') + '#', '@INPUT@'],
  capture : true,
  build_by_default : true)

if get_option('tests')
  test('blocklist_enforcement', find_program('python3'),
    args : [files('blocklist/check_enforcement.py'), meson.project_source_root(),
            refrakt_blockcheck.full_path(), refrakt_layer.full_path()],
    depends : [refrakt_blockcheck, refrakt_layer])
  # Loader check via vulkaninfo (no window; skipped without vulkaninfo).
  test('layer_load_order', find_program('python3'),
    args : [files('tests/check_layer_order.py'), meson.project_source_root(), meson.project_build_root()],
    depends : [refrakt_layer], timeout : 90)
endif
