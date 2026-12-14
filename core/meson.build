# SPDX-License-Identifier: MIT-0
# refrakt_core: static lib (logging, config, registries, chain/auto-order,
# GenericComputeEffect, ResourcePool, ShaderCache, ProviderSet, stats.json).
# Needs only the Vulkan *headers*; it never links libvulkan (all calls go
# through refrakt::DeviceDispatch).

refrakt_inc = include_directories('../include')

core_vk_headers = dependency('vulkan', required : false).partial_dependency(
  compile_args : true, includes : true)
if not core_vk_headers.found() and not cpp.has_header('vulkan/vulkan.h')
  error('core: Vulkan headers (vulkan/vulkan.h) not found')
endif

# Low-resolution effect passes (resolutionScale < 1): SPIR-V headers built at
# build time. Without glslangValidator such effects run at full resolution.
core_glslang = find_program('glslangValidator', required : false)
core_lowres_hdrs = []
core_lowres_args = []
if core_glslang.found()
  foreach _n : ['lowres_down', 'lowres_up', 'hdr_pq']
    core_lowres_hdrs += custom_target(_n + '_spv',
      input : 'shaders/' + _n + '.comp',
      output : _n + '_spv.h',
      depend_files : files('shaders/lowres_common.glsl'),
      command : [core_glslang, '-V', '--target-env', 'vulkan1.0', '--vn', _n + '_spv',
                 '-o', '@OUTPUT@', '@INPUT@'])
  endforeach
  core_lowres_args += '-DREFRAKT_HAVE_LOWRES_SHADERS=1'
else
  warning('core: glslangValidator not found; resolutionScale < 1 effects run at full resolution')
endif

refrakt_core_lib = static_library('refrakt_core',
  'lowres.cpp',
  'hdr_pass.cpp',
  core_lowres_hdrs,
  'log.cpp',
  'config.cpp',
  'profile.cpp',
  'json.cpp',
  'registry.cpp',
  'order.cpp',
  'effects_json.cpp',
  'resources.cpp',
  'generic_effect.cpp',
  'chain.cpp',
  'stats.cpp',
  'governor.cpp',
  'fps_target.cpp',
  'camera.cpp',
  include_directories : refrakt_inc,
  dependencies : [core_vk_headers, dependency('threads')],
  cpp_args : core_lowres_args + ['-Wno-missing-field-initializers', '-DREFRAKT_DATADIR="@0@"'.format(
    get_option('prefix') / get_option('datadir') / 'refrakt')],
  pic : true,
  gnu_symbol_visibility : 'hidden',
)

refrakt_core_dep = declare_dependency(
  link_with : refrakt_core_lib,
  include_directories : refrakt_inc,
  dependencies : [core_vk_headers, dependency('threads')],
)

if get_option('tests')
  subdir('tests')
endif
