# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The picking benchmark's sets and scores live in training/picknet/pb.py (the general picker's training data).

This module stands in for it under its old import name, so the benchmark scripts here that `import pb` keep working.
"""
import importlib.util
import os
import sys

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training", "picknet", "pb.py")
_spec = importlib.util.spec_from_file_location("pb", os.path.normpath(_PATH))
_mod = importlib.util.module_from_spec(_spec)
sys.modules["pb"] = _mod
_spec.loader.exec_module(_mod)
