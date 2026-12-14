# SPDX-License-Identifier: MIT-0
# Layer-side "depth" provider (client of refraktd). Produces a static library
# that the layer links with link_whole (static registration).
# Needs from the root: vulkan_dep, refrakt_core_inc (include/), a GLSL compiler.

depth_glslc = find_program('glslc', required : false)
depth_shader_incs = []
if depth_glslc.found()
  foreach s : ['depth_downscale', 'depth_upsample', 'depth_temporal', 'depth_tstats', 'depth_tsolve', 'depth_tblend', 'depth_warp', 'depth_catchup', 'depth_nearfar']
    depth_shader_incs += custom_target(s + '_spv',
      input : 'shaders' / s + '.comp',
      output : s + '.comp.inc',
      depend_files : files('shaders/depth_tcommon.glsl', 'shaders/depth_box.glsl'),
      command : [depth_glslc, '--target-env=vulkan1.0', '-O', '-mfmt=num', '@INPUT@', '-o', '@OUTPUT@'],
    )
  endforeach
else
  # glslangValidator fallback: emits a C array body via --vn; wrap it.
  depth_glslang = find_program('glslangValidator')
  foreach s : ['depth_downscale', 'depth_upsample', 'depth_temporal', 'depth_tstats', 'depth_tsolve', 'depth_tblend', 'depth_warp', 'depth_catchup', 'depth_nearfar']
    depth_shader_incs += custom_target(s + '_spv',
      input : 'shaders' / s + '.comp',
      output : s + '.comp.inc',
      depend_files : files('shaders/depth_tcommon.glsl', 'shaders/depth_box.glsl'),
      command : [find_program('python3'), meson.current_source_dir() / 'spv_to_inc.py',
                 depth_glslang, '@INPUT@', '@OUTPUT@'],
    )
  endforeach
endif

refrakt_depth_provider = static_library('refrakt_depth_provider',
  'depth_provider.cpp',
  'depth_client.cpp',
  depth_shader_incs,
  include_directories : [include_directories('.', '../../daemon/include'), refrakt_core_inc],
  dependencies : [vulkan_dep, dependency('threads')],
  cpp_args : cpp.get_supported_arguments('-Wno-missing-field-initializers'),
  pic : true,
)
refrakt_depth_provider_dep = declare_dependency(link_whole : refrakt_depth_provider,
  include_directories : include_directories('.'))

if get_option('tests')
  test('depth_temporal', executable('test_depth_temporal', 'test_depth_temporal.cpp'))
endif
