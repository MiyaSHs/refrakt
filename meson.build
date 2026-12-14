# SPDX-License-Identifier: MIT-0
project('refrakt', 'cpp',
  version : '0.0.1',
  license : 'MIT-0',
  meson_version : '>= 1.1.0',
  default_options : [
    'cpp_std=c++20',
    'warning_level=3',
    'buildtype=debugoptimized',
    'b_ndebug=if-release',
  ],
)

cpp = meson.get_compiler('cpp')

# Vulkan headers are needed by the layer and most modules; pure-logic tests do not.
vulkan_dep = dependency('vulkan', required : get_option('layer'))
refrakt_core_inc = include_directories('include')

# Order matters: core defines refrakt_core_dep, which every module below
# checks with is_variable(); modules that cannot build are skipped, not fatal.
subdir('shaders')

if get_option('core').allowed() and (vulkan_dep.found() or cpp.has_header('vulkan/vulkan.h'))
  subdir('core')
endif

refrakt_latency_dep = disabler()
if get_option('latency').allowed() and vulkan_dep.found()
  subdir('latency')
endif

effects_enabled = false
if get_option('effects').allowed()
  subdir('shaders/effects')
  effects_enabled = true
endif

temporal_enabled = false
if get_option('temporal').allowed()
  subdir('effects/temporal')
endif

accum_enabled = false
if get_option('accum').allowed()
  subdir('effects/accum')
endif

screenspace_enabled = false
if get_option('screenspace').allowed()
  subdir('effects/screenspace')
endif

latewarp_enabled = false
if get_option('latewarp').allowed()
  subdir('effects/latewarp')
endif

dlss_enabled = false
subdir('effects/dlss')
subdir('effects/framewarp')

dlss5_enabled = false
if get_option('dlss5').allowed()
  subdir('effects/dlss5')
endif

motion_enabled = false
if get_option('motion').allowed()
  subdir('providers/motion')
endif

analysis_enabled = false
if get_option('analysis').allowed()
  subdir('providers/analysis')
endif

depth_enabled = false
if get_option('depth').allowed() and vulkan_dep.found() and is_variable('refrakt_core_dep') \
    and (find_program('glslc', required : false).found() \
         or find_program('glslangValidator', required : false).found())
  subdir('providers/depth')
  depth_enabled = true
endif

fx_effect_built = false
if get_option('fx').allowed()
  subdir('fx')
endif

depthd_enabled = false
if get_option('depthd').allowed()
  subdir('daemon')
  depthd_enabled = true
endif

subdir('layer')
subdir('gshook')
subdir('cli')
subdir('data')

gui_enabled = false
if get_option('gui').allowed()
  subdir('gui')
endif

if get_option('ml').allowed()
  subdir('ml')
endif

# Offline motion-vector evaluation harness (tools/motion-eval, never installed).
if get_option('motion_eval').allowed()
  subdir('tools/motion-eval')
endif

if get_option('tests')
  subdir('tests')
endif

summary({
  'core'     : is_variable('refrakt_core_dep'),
  'layer'    : is_variable('refrakt_layer'),
  'gshook'   : is_variable('refrakt_gshook'),
  'latency'  : refrakt_latency_dep.found(),
  'effects'  : effects_enabled,
  'temporal' : temporal_enabled,
  'latewarp' : latewarp_enabled,
  'accum'    : accum_enabled,
  'screenspace' : screenspace_enabled,
  'dlss'     : dlss_enabled,
  'dlss5'    : dlss5_enabled,
  'motion'   : motion_enabled,
  'analysis' : analysis_enabled,
  'depth'    : depth_enabled,
  'fx'       : fx_effect_built,
  'refraktd' : depthd_enabled,
  'gui'      : gui_enabled,
  'cli'      : get_option('cli').allowed(),
  'shaders'  : shaders_enabled,
  'tests'    : get_option('tests'),
}, section : 'Components')
