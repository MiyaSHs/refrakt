# SPDX-License-Identifier: MIT-0
test_skeleton = executable('test_skeleton', 'test_skeleton.cpp')
test('skeleton', test_skeleton)
subdir('latency')
hd_python = find_program('python3', required : false)
if hd_python.found()
  # hidden-display helper: refuses every way a launch could reach the user's session (mocks only)
  test('hidden_display', hd_python, args : [files('test_hidden_display.py')], timeout : 120)
endif
