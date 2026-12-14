# SPDX-License-Identifier: MIT-0
# GLSL -> SPIR-V at build time. No .spv or generated headers are committed.

shader_compiler_choice = get_option('shader_compiler')
glslang = disabler()
shader_compiler_kind = 'none'

if not get_option('shaders').disabled()
  if shader_compiler_choice in ['auto', 'glslangValidator']
    _p = find_program('glslangValidator', required : false)
    if _p.found()
      glslang = _p
      shader_compiler_kind = 'glslangValidator'
    endif
  endif
  if shader_compiler_kind == 'none' and shader_compiler_choice in ['auto', 'glslc']
    _p = find_program('glslc', required : false)
    if _p.found()
      glslang = _p
      shader_compiler_kind = 'glslc'
    endif
  endif
  if shader_compiler_kind == 'none' and get_option('shaders').enabled()
    error('shaders enabled but neither glslangValidator nor glslc was found')
  endif
endif

shaders_enabled = shader_compiler_kind != 'none'

if shader_compiler_kind == 'glslangValidator'
  spirv_gen = generator(glslang,
    output : '@PLAINNAME@.spv',
    arguments : ['-V', '--target-env', 'vulkan1.0', '@INPUT@', '-o', '@OUTPUT@'])
elif shader_compiler_kind == 'glslc'
  spirv_gen = generator(glslang,
    output : '@PLAINNAME@.spv',
    arguments : ['--target-env=vulkan1.0', '@INPUT@', '-o', '@OUTPUT@'])
endif

# Toolchain smoke shader; real effect shaders are added by later stages.
shader_sources = files('smoke.comp')

if shaders_enabled
  shader_spirv = spirv_gen.process(shader_sources)
  shaders_target = custom_target('shaders',
    input : shader_spirv,
    output : 'shaders.stamp',
    command : ['touch', '@OUTPUT@'],
    build_by_default : true)
endif
