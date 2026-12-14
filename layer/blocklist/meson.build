# SPDX-License-Identifier: MIT-0
# Injection blocklist: static lib (linked into the layer), refrakt-blockcheck
# helper (used by the CLI), unit + enforcement tests. No Vulkan dependency.

refrakt_blocklist = static_library('refrakt_blocklist', 'blocklist.cpp', pic : true)
refrakt_blocklist_inc = include_directories('.')

refrakt_blockcheck = executable('refrakt-blockcheck', 'blockcheck_main.cpp',
  link_with : refrakt_blocklist, install : true)

if get_option('tests')
  test('blocklist',
    executable('test_blocklist', 'test_blocklist.cpp', link_with : refrakt_blocklist))
endif
# the full enforcement test (incl. the layer .so) is declared in layer/meson.build

if get_option('tests')
  # source-level enforcement check (also runs when the layer itself is not built)
  test('blocklist_enforcement_src', find_program('python3'),
    args : [files('check_enforcement.py'), meson.project_source_root(),
            refrakt_blockcheck.full_path(), ''],
    depends : refrakt_blockcheck)
endif
