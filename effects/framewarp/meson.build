# SPDX-License-Identifier: MIT-0
# effects/framewarp: Reflex 2 Frame Warp (NGX feature 15) on the Vulkan route through a
# Wine helper (docs/framewarp.md "Vulkan route"). The Windows helper itself is built by
# helper/build.sh (clang-cl + xwin, NGX SDK headers from -Ddlss=enabled), not by meson.
# Here: the Linux-side test tools, not installed.
#   refrakt-lw-share-probe  zero-copy GPU memory hand-over from the helper (pidfd_getfd)
#   refrakt-lw-bench        per-frame hop timing (copy-in, helper evaluate, copy-out)
if vulkan_dep.found()
  executable('refrakt-lw-share-probe', 'tools/share_probe.cpp', dependencies : vulkan_dep, install : false)
  executable('refrakt-lw-bench', 'tools/lw_bench.cpp', dependencies : vulkan_dep, install : false)
endif
