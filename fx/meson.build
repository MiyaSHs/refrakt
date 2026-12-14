# SPDX-License-Identifier: MIT-0
# refrakt_fx: ReShade FX (.fx) -> SPIR-V + reflection, and an Effect that runs it.
fs = import('fs')
cpp = meson.get_compiler('cpp')

reshadefx_inc = include_directories('third_party/reshadefx', 'third_party/spirv-headers/spirv')
fx_inc = include_directories('include')

# Vendored BSD-3 ReShade effect compiler (crosire/reshade). Built without our warning flags.
reshadefx_lib = static_library('reshadefx',
  'third_party/reshadefx/effect_codegen_spirv.cpp',
  'third_party/reshadefx/effect_expression.cpp',
  'third_party/reshadefx/effect_lexer.cpp',
  'third_party/reshadefx/effect_parser_exp.cpp',
  'third_party/reshadefx/effect_parser_stmt.cpp',
  'third_party/reshadefx/effect_preprocessor.cpp',
  'third_party/reshadefx/effect_symbol_table.cpp',
  include_directories : reshadefx_inc,
  override_options : ['warning_level=0', 'werror=false'],
  cpp_args : ['-w'],
  pic : true)

# Compiler front end + reflection: no Vulkan, no core dependency.
refrakt_fx_compiler_lib = static_library('refrakt_fx_compiler',
  'src/compiler.cpp', 'src/reflect.cpp', 'src/scan.cpp', 'src/textures.cpp', 'src/fx_config.cpp',
  include_directories : [fx_inc, reshadefx_inc, include_directories('third_party/stb')],
  link_with : reshadefx_lib,
  cpp_args : ['-DREFRAKT_FX_SOURCE_BUNDLED="' + meson.project_source_root() / 'effects/third_party' + '"'],
  pic : true)

refrakt_fx_compiler_dep = declare_dependency(
  include_directories : [fx_inc, reshadefx_inc],
  link_with : [refrakt_fx_compiler_lib, reshadefx_lib])

# Vulkan Effect implementation ("fx:<file>:<technique>"). Needs Vulkan + core headers.
fx_vk_dep = dependency('vulkan', required : false)
fx_core_headers = fs.exists(meson.project_source_root() / 'include/refrakt/effect.h')
fx_effect_built = false
if fx_vk_dep.found() and fx_core_headers
  fx_extra_deps = []
  if is_variable('refrakt_core_dep')
    fx_extra_deps += get_variable('refrakt_core_dep')
  endif
  refrakt_fx_lib = static_library('refrakt_fx',
    'src/fx_effect.cpp', 'src/vk_bridge.cpp', 'src/register.cpp',
    include_directories : [fx_inc, reshadefx_inc,
                           include_directories('../include', '../layer')],
    dependencies : [fx_vk_dep, refrakt_fx_compiler_dep, cpp.find_library('dl', required : false)] + fx_extra_deps,
    cpp_args : ['-Wno-missing-field-initializers'],
    pic : true)
  # Consumers should link_whole (static registrar) or call refrakt::fx::registerEffects().
  refrakt_fx_dep = declare_dependency(
    include_directories : [fx_inc, reshadefx_inc],
    link_whole : refrakt_fx_lib,
    dependencies : [refrakt_fx_compiler_dep, fx_vk_dep])
  fx_effect_built = true
endif

# Bundled permissive ReShade shaders (effects/third_party) -> a default shader root.
install_subdir(meson.project_source_root() / 'effects/third_party',
  install_dir : get_option('datadir') / 'refrakt' / 'fx-bundled', strip_directory : true)

# Offline checker: compiles every .fx under a shader root (not installed).
fx_check_exe = executable('refrakt-fx-check', 'tools/fx_check.cpp', dependencies : refrakt_fx_compiler_dep)

if get_option('tests')
  test_fx_compiler = executable('test_fx_compiler', 'tests/test_fx_compiler.cpp',
    dependencies : refrakt_fx_compiler_dep,
    cpp_args : ['-DREFRAKT_FX_TEST_DIR="' + meson.current_source_dir() / 'tests/shaders' + '"'])
  spirv_val = find_program('spirv-val', required : false)
  fx_test_env = environment()
  if spirv_val.found()
    fx_test_env.set('SPIRV_VAL', spirv_val.full_path())
  endif
  test('fx_compiler', test_fx_compiler, env : fx_test_env)
  fx_python = find_program('python3', required : false)
  if fx_python.found()
    test('fx_params_json', fx_python,
      args : [files('tests/test_fx_params.py'), fx_check_exe, meson.current_source_dir() / 'tests/shaders'])
  endif
  # GPU test (skipped unless REFRAKT_GPU_TESTS=1): async effect build.
  if fx_effect_built and is_variable('refrakt_core_dep')
    test('fx_async_build', executable('test_fx_async_build', 'tests/test_async_build.cpp',
      dependencies : [refrakt_fx_dep, get_variable('refrakt_core_dep'), fx_vk_dep],
      cpp_args : ['-Wno-missing-field-initializers']),
      env : ['REFRAKT_LOG_FILE=/dev/null'], timeout : 300, suite : 'gpu')
    # GPU test: .fx with custom textures in the layer/hook-fx path, direct
    # (motion-eval) use after ready(), and refused on a compute-only queue.
    test('fx_custom_textures', executable('test_fx_textures', 'tests/test_fx_textures.cpp',
      dependencies : [refrakt_fx_dep, get_variable('refrakt_core_dep'), fx_vk_dep],
      cpp_args : ['-Wno-missing-field-initializers']),
      env : ['REFRAKT_LOG_FILE=/dev/null'], timeout : 300, suite : 'gpu')
    # GPU test: shared motion-vector textures (texMotionVectors & co) filled
    # from refrakt's motion provider unless an effect writes them.
    test('fx_motion_textures', executable('test_fx_motion', 'tests/test_fx_motion.cpp',
      dependencies : [refrakt_fx_dep, get_variable('refrakt_core_dep'), fx_vk_dep],
      cpp_args : ['-Wno-missing-field-initializers']),
      env : ['REFRAKT_LOG_FILE=/dev/null'], timeout : 300, suite : 'gpu')
  endif
endif
