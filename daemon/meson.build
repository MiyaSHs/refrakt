# SPDX-License-Identifier: MIT-0
# refraktd: native depth model runner. ONNX Runtime and CUDA are loaded at
# runtime (dlopen), so the build only needs the vendored ORT C API headers
# (or the ones from -Dort_dir) and optionally libpng for --bench.

depthd_ort_dir = get_option('ort_dir')
depthd_args = []
depthd_ort_inc = []
if depthd_ort_dir != ''
  depthd_args += '-DREFRAKT_ORT_DIR="' + depthd_ort_dir + '"'
  if import('fs').exists(depthd_ort_dir / 'include' / 'onnxruntime_c_api.h')
    depthd_ort_inc += include_directories(depthd_ort_dir / 'include')
  elif import('fs').exists(depthd_ort_dir / 'include' / 'onnxruntime' / 'onnxruntime_c_api.h')
    depthd_ort_inc += include_directories(depthd_ort_dir / 'include' / 'onnxruntime')
  endif
endif
if depthd_ort_inc.length() == 0
  depthd_ort_inc += include_directories('third_party/onnxruntime/include')
endif

depthd_png = dependency('libpng', required : false)
if depthd_png.found()
  depthd_args += '-DREFRAKT_HAVE_PNG=1'
endif

depthd_inc = include_directories('include', 'src')

# DLSS5 helper agent (src/dlss5_agent.cpp) reads [dlss5] auto_start through
# core's ini parser when core is built (else auto_start is always on).
depthd_agent_deps = []
if is_variable('refrakt_core_dep')
  depthd_agent_deps += refrakt_core_dep
  depthd_args += '-DREFRAKT_AGENT_HAVE_CORE=1'
endif

depthd_math = static_library('refraktd_math',
  'src/depth_math.cpp',
  include_directories : depthd_inc,
)

# Vulkan compute backend (src/vk_depth.cpp, docs/vulkan-depth.md): needs the Vulkan headers +
# loader and glslangValidator (SPIR-V headers generated at build time, none committed).
depthd_vk_src = []
depthd_vk_deps = []
depthd_glslang = find_program('glslangValidator', required : false)
if vulkan_dep.found() and depthd_glslang.found()
  # [header name, source shader, extra glslang args]
  foreach _s : [['vkd_gemm', 'vkd_gemm', []], ['vkd_gemm16', 'vkd_gemm', ['-DACC_F16']],
                ['vkd_gemm_fma', 'vkd_gemm', ['-DNO_COOPMAT']], ['vkd_gemm_cm2', 'vkd_gemm_cm2', []],
                ['vkd_attn', 'vkd_attn', []],
                ['vkd_attn_fma', 'vkd_attn', ['-DNO_COOPMAT']], ['vkd_layernorm', 'vkd_layernorm', []],
                ['vkd_patch', 'vkd_patch', []], ['vkd_resize', 'vkd_resize', []],
                ['vkd_minmax', 'vkd_minmax', []], ['vkd_norm', 'vkd_norm', []]]
    depthd_vk_src += custom_target(_s[0] + '_spv',
      input : 'shaders/' + _s[1] + '.comp',
      output : _s[0] + '.spv.h',
      command : [depthd_glslang, '-V', '--target-env', 'vulkan1.3'] + _s[2] +
                ['--vn', _s[0] + '_spv', '-o', '@OUTPUT@', '@INPUT@'])
  endforeach
  depthd_vk_src += files('src/vk_depth.cpp', 'src/onnx_lite.cpp')
  depthd_vk_deps += vulkan_dep
  depthd_args += '-DREFRAKT_HAVE_VK_DEPTH=1'
else
  message('refraktd: Vulkan depth backend disabled (needs Vulkan headers + glslangValidator)')
endif

refraktd = executable('refraktd',
  'src/main.cpp',
  'src/engine.cpp',
  'src/cuda_api.cpp',
  'src/server.cpp',
  'src/image_io.cpp',
  'src/dlss5_agent.cpp',
  depthd_vk_src,
  include_directories : [depthd_inc, depthd_ort_inc],
  cpp_args : depthd_args,
  link_with : depthd_math,
  dependencies : [depthd_png, cpp.find_library('dl', required : false), dependency('threads')] + depthd_agent_deps
                 + depthd_vk_deps,
  install : true,
)

if get_option('tests')
  test('depthd', executable('test_depthd',
    'tests/test_depthd.cpp', 'src/cuda_api.cpp',
    include_directories : depthd_inc,
    link_with : depthd_math,
    dependencies : cpp.find_library('dl', required : false),
  ))
  test('dlss5_agent', executable('test_dlss5_agent',
    'tests/test_dlss5_agent.cpp', 'src/dlss5_agent.cpp',
    include_directories : depthd_inc,
    cpp_args : depthd_args,
    dependencies : [dependency('threads')] + depthd_agent_deps,
  ))
  # Stress client for tests/stress_depthd.sh (not a meson test: it needs a GPU
  # and a running daemon). Vulkan opaque-fd mode when Vulkan is available.
  depthd_stress_args = ['-Wno-missing-field-initializers']
  depthd_stress_deps = []
  if vulkan_dep.found()
    depthd_stress_args += '-DREFRAKT_STRESS_VK=1'
    depthd_stress_deps += vulkan_dep
  endif
  executable('stress_depthd', 'tests/stress_depthd.cpp',
    include_directories : depthd_inc,
    cpp_args : depthd_stress_args,
    dependencies : depthd_stress_deps,
  )
endif

depthd_proto_inc = include_directories('include')

install_data('data/refrakt-fetch-model.sh', install_dir : get_option('bindir'),
  rename : 'refrakt-fetch-model', install_mode : 'rwxr-xr-x')
configure_file(input : 'data/refraktd.service', output : 'refraktd.service',
  configuration : {'BINDIR' : get_option('prefix') / get_option('bindir')},
  install_dir : get_option('prefix') / 'lib' / 'systemd' / 'user')
