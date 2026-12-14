# SPDX-License-Identifier: MIT-0
# effects/dlss5: "dlss5" effect (Stage Neural), a client of the user's external
# dlssnr-helper (DLSS Neural Rendering under Wine/Proton, bring-your-own DLLs).
# Nothing of the helper or NVIDIA is built, linked or installed: see docs/dlss5.md.
# Produces refrakt_dlss5_dep (link_whole: registers the effect at static init).

dlss5_inc = include_directories('src')
dlss5_logic_lib = static_library('refrakt_dlss5_logic',
  'src/dlss5_logic.cpp', 'src/nr_client.cpp',
  include_directories : dlss5_inc, pic : true)

if get_option('tests')
  test('dlss5_logic', executable('test_dlss5', 'tests/test_dlss5.cpp',
    link_with : dlss5_logic_lib, include_directories : dlss5_inc))
endif

refrakt_dlss5_dep = disabler()
_d5_glslang = find_program('glslangValidator', required : false)
if vulkan_dep.found() and is_variable('refrakt_core_dep') and _d5_glslang.found()
  _d5_spv = []
  foreach s : [['dlss5_pack', 'rdl5_pack_spv'], ['dlss5_compose', 'rdl5_compose_spv']]
    _d5_spv += custom_target(s[0] + '_spv',
      input : 'shaders/' + s[0] + '.comp',
      output : s[0] + '_spv.h',
      depend_files : files('shaders/dlss5_space.glsl'),
      command : [_d5_glslang, '-V', '--target-env', 'vulkan1.0',
                 '-I' + meson.current_source_dir() / 'shaders',
                 '--vn', s[1], '@INPUT@', '-o', '@OUTPUT@'])
  endforeach
  dlss5_lib = static_library('refrakt_dlss5',
    'src/dlss5_effect.cpp', _d5_spv,
    include_directories : [dlss5_inc, include_directories('../../daemon/include')],
    link_with : dlss5_logic_lib,
    dependencies : [refrakt_core_dep, vulkan_dep, dependency('threads')],
    cpp_args : ['-Wno-missing-field-initializers'],
    pic : true)
  refrakt_dlss5_dep = declare_dependency(link_whole : dlss5_lib, link_with : dlss5_logic_lib)
  dlss5_enabled = true
else
  message('dlss5: needs Vulkan headers, refrakt_core_dep and glslangValidator; skipped')
endif
