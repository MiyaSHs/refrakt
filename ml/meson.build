# SPDX-License-Identifier: MIT-0
# ml/ is Python tooling (dataset ingest, teacher labels, student training, ONNX export, evaluation).
# Nothing is compiled; this only registers the pure-logic unit tests. They exit 77 (skipped) when the
# interpreter lacks numpy/torch: point -Dml_python= at ~/.cache/refrakt/ml-venv/bin/python to run them.
ml_python_opt = get_option('ml_python')
ml_python = find_program(ml_python_opt != '' ? ml_python_opt : 'python3', required : false)
if ml_python.found() and get_option('tests')
  test('ml-logic', ml_python,
    args : [meson.current_source_dir() / 'tests' / 'run.py'],
    workdir : meson.current_source_dir(),
    timeout : 120)
endif
