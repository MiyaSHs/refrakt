# SPDX-License-Identifier: MIT-0
# refrakt-motion-eval: offline motion-vector evaluation harness (not installed,
# not linked into the layer). Root: guarded by -Dmotion_eval=auto|enabled|disabled.

_me_vk = dependency('vulkan', required : get_option('motion_eval'))
_me_glslang = find_program('glslangValidator', required : false)
_me_glslc = find_program('glslc', required : false)
_me_ok = _me_vk.found() and is_variable('refrakt_core_dep') \
  and is_variable('refrakt_motion_dep') and refrakt_motion_dep.found() \
  and (_me_glslang.found() or _me_glslc.found())

if not _me_ok
  if get_option('motion_eval').enabled()
    error('motion_eval: needs Vulkan, core, the motion provider and a GLSL compiler')
  endif
  message('motion_eval: skipped (needs Vulkan, core, motion provider, GLSL compiler)')
else
  if _me_glslang.found()
    _me_cmd = [_me_glslang, '-V', '-x', '--target-env', 'vulkan1.0', '@INPUT@', '-o', '@OUTPUT@']
  else
    _me_cmd = [_me_glslc, '--target-env=vulkan1.0', '-mfmt=num', '@INPUT@', '-o', '@OUTPUT@']
  endif
  _me_spv = custom_target('motion_eval_readback_spv',
    input : 'readback.comp',
    output : 'readback.comp.inc',
    command : _me_cmd)

  _me_deps = [_me_vk, refrakt_core_dep, refrakt_motion_dep]
  _me_args = ['-Wno-missing-field-initializers']
  if is_variable('refrakt_fx_dep') and refrakt_fx_dep.found()
    _me_deps += refrakt_fx_dep
    _me_args += '-DREFRAKT_EVAL_HAVE_FX=1'
  endif
  _me_incs = [include_directories('../../fx/third_party/stb'), refrakt_core_inc]
  if is_variable('refrakt_depth_provider_dep')
    _me_deps += refrakt_depth_provider_dep
    _me_incs += include_directories('../../providers/depth')
    _me_args += '-DREFRAKT_EVAL_HAVE_DEPTH=1'
  endif
  refrakt_motion_eval = executable('refrakt-motion-eval',
    'motion_eval.cpp', _me_spv,
    include_directories : _me_incs,
    dependencies : _me_deps,
    cpp_args : _me_args,
    install : false)
  # refrakt-ss-eval: offline replay of frames through one screen-space effect
  # (refrakt_gtao / refrakt_ssgi quality + cost QA, docs/screenspace.md "AO quality").
  if is_variable('refrakt_screenspace_dep') and screenspace_enabled
    _se_deps = [_me_vk, refrakt_core_dep, refrakt_screenspace_dep]
    _se_args = ['-Wno-missing-field-initializers']
    _se_incs = [include_directories('../../fx/third_party/stb'), refrakt_core_inc]
    if is_variable('refrakt_depth_provider_dep')
      _se_deps += refrakt_depth_provider_dep
      _se_incs += include_directories('../../providers/depth')
      _se_args += '-DREFRAKT_EVAL_HAVE_DEPTH=1'
    endif
    executable('refrakt-ss-eval', 'ss_eval.cpp', _me_spv,
      include_directories : _se_incs,
      dependencies : _se_deps,
      cpp_args : _se_args,
      install : false)
  endif
endif
