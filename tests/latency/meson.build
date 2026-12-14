# SPDX-License-Identifier: MIT-0
# Latency bench app (tests/latency). Built only when Vulkan and xcb are found.
xcb_dep = dependency('xcb', required : false)
_vk = dependency('vulkan', required : false)
if xcb_dep.found() and _vk.found()
  _sdl3 = dependency('sdl3', required : false)
  refrakt_latency_app = executable('refrakt-latency-app', 'latency_app.cpp',
    dependencies : [_vk, xcb_dep, dependency('threads'), _sdl3],
    cpp_args : _sdl3.found() ? ['-DREFRAKT_LATENCY_SDL=1'] : [],
    install : false)
endif
