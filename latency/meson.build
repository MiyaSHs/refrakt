# SPDX-License-Identifier: MIT-0
# latency: fps limiter + VK_NV_low_latency2 sleep -> static lib refrakt_latency.
# Root usage:  if get_option('latency').allowed() and vulkan_dep.found()
#                subdir('latency')
#              endif
# Exposes: refrakt_latency_dep (link into the layer).

latency_inc = include_directories('include')
# Vulkan structs are initialised as {sType}; that idiom trips this warning.
latency_cpp_args = meson.get_compiler('cpp').get_supported_arguments('-Wno-missing-field-initializers')

refrakt_latency = static_library('refrakt_latency',
  'src/mode.cpp',
  'src/frame_limiter.cpp',
  'src/nv_low_latency.cpp',
  'src/device_ext.cpp',
  'src/frame_gate.cpp',
  'src/frame_log.cpp',
  include_directories : latency_inc,
  cpp_args : latency_cpp_args,
  dependencies : [vulkan_dep],
  pic : true,   # linked into libVkLayer_refrakt.so
)

refrakt_latency_dep = declare_dependency(
  link_with : refrakt_latency,
  include_directories : latency_inc,
  dependencies : [vulkan_dep],
)

if get_option('tests')
  test('latency',
    executable('test_latency', 'tests/test_latency.cpp',
      cpp_args : latency_cpp_args,
      dependencies : refrakt_latency_dep),
    timeout : 30,
  )
endif
