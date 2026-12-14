# SPDX-License-Identifier: MIT-0
"""Test entry point for meson: exit 77 (skip) without numpy/torch, else run the unit tests."""
import os
import sys
import unittest

try:
    import numpy  # noqa: F401
    import PIL  # noqa: F401
    import torch  # noqa: F401
except ImportError as e:
    print(f"ml tests skipped: {e}")
    sys.exit(77)

here = os.path.dirname(os.path.abspath(__file__))
suite = unittest.defaultTestLoader.discover(here, top_level_dir=here)
sys.exit(0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1)
