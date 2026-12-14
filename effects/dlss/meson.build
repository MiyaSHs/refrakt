# SPDX-License-Identifier: MIT-0
# effects/dlss: experimental "dlss_dlaa" effect (Stage::Temporal) on top of the
# driver's NGX core (libnvidia-ngx.so.1, dlopen'd at runtime, never linked).
#
# -Ddlss=enabled (default disabled) fetches the public NVIDIA DLSS SDK headers
# (NVIDIA RTX SDKs licence, NOT MIT-0) into the build dir at configure time.
# They are never committed and nothing NVIDIA is linked or installed.
#
# Expects: vulkan_dep, refrakt_core_dep. Produces: refrakt_dlss_dep (link_whole),
# dlss_enabled, refrakt-ngx-probe (offscreen self test, not installed).

dlss_inc = include_directories('src', 'include')

dlss_logic_lib = static_library('refrakt_dlss_logic', 'src/dlss_logic.cpp',
  include_directories : dlss_inc, pic : true)
dlss_logic_dep = declare_dependency(link_with : dlss_logic_lib, include_directories : dlss_inc)

if get_option('tests')
  test('dlss_logic', executable('test_dlss_logic', 'tests/test_dlss_logic.cpp',
    dependencies : dlss_logic_dep))
endif

dlss_enabled = false
if not get_option('dlss').enabled()
  subdir_done()
endif
if not (vulkan_dep.found() and is_variable('refrakt_core_dep'))
  error('dlss enabled but vulkan/refrakt_core are unavailable')
endif

_ngx_hdr_dir = meson.current_build_dir() / 'ngx_sdk_include'
_fetch = run_command('sh', files('fetch_ngx_headers.sh'), _ngx_hdr_dir,
  get_option('dlss_sdk_ref'), check : false)
if _fetch.returncode() != 0
  error('dlss: fetching NVIDIA DLSS SDK headers failed (network?):\n' + _fetch.stderr())
endif
message('dlss: NVIDIA DLSS SDK headers (NVIDIA licence, not committed) in ' + _ngx_hdr_dir)
# include_directories() rejects absolute build paths when the build dir sits in the source tree.
_ngx_hdr_dep = declare_dependency(compile_args : ['-isystem', _ngx_hdr_dir])

_dlss_args = meson.get_compiler('cpp').get_supported_arguments(
  '-Wno-missing-field-initializers', '-Wno-unused-parameter', '-Wno-pedantic')
_dl_dep = meson.get_compiler('cpp').find_library('dl', required : false)

dlss_ngx_lib = static_library('refrakt_dlss_ngx',
  'src/ngx_runtime.cpp', 'src/ngx_feature.cpp',
  include_directories : dlss_inc,
  dependencies : [vulkan_dep, dlss_logic_dep, _dl_dep, _ngx_hdr_dep],
  cpp_args : _dlss_args, pic : true)

# Normals guide from depth: refrakt_gtao's XeGTAO helper (effects/screenspace).
_dlss_glslang = find_program('glslangValidator', required : true)
_dlss_ss = meson.project_source_root() / 'effects' / 'screenspace'
_dlss_normals_spv = custom_target('dlss_normals_spv',
  input : 'shaders/dlss_normals.comp',
  output : 'dlss_normals_spv.h',
  depend_files : files('../screenspace/shaders/ss_view.glsl', '../screenspace/shaders/ss_normals.glsl',
                       '../screenspace/third_party/xegtao/xegtao.glsl'),
  command : [_dlss_glslang, '-V', '--target-env', 'vulkan1.0',
             '-I' + _dlss_ss / 'shaders', '-I' + _dlss_ss / 'third_party' / 'xegtao',
             '--vn', 'rdlss_normals_spv', '@INPUT@', '-o', '@OUTPUT@'])

_dlss_bias_spv = custom_target('dlss_bias_spv',
  input : 'shaders/dlss_bias.comp',
  output : 'dlss_bias_spv.h',
  command : [_dlss_glslang, '-V', '--target-env', 'vulkan1.0', '--vn', 'rdlss_bias_spv', '@INPUT@', '-o', '@OUTPUT@'])

refrakt_dlss_lib = static_library('refrakt_dlss',
  'src/dlss_effect.cpp', _dlss_normals_spv, _dlss_bias_spv,
  include_directories : dlss_inc,
  dependencies : [vulkan_dep, refrakt_core_dep, dlss_logic_dep, _ngx_hdr_dep],
  link_with : dlss_ngx_lib,
  cpp_args : _dlss_args, pic : true)
refrakt_dlss_dep = declare_dependency(
  link_whole : refrakt_dlss_lib,
  link_with : dlss_ngx_lib,
  dependencies : [dlss_logic_dep, _dl_dep],
  include_directories : include_directories('include'))

executable('refrakt-ngx-probe', 'tools/ngx_probe.cpp',
  include_directories : dlss_inc,
  dependencies : [vulkan_dep, dlss_logic_dep, _dl_dep, _ngx_hdr_dep],
  link_with : dlss_ngx_lib,
  cpp_args : _dlss_args)

dlss_enabled = true
