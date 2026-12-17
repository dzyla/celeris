# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Build optional generator, MRC statistics, contact and projection helpers on supported hosts."""
import platform
import sys

from setuptools import Extension, setup


extensions = []
if sys.platform != "win32" and platform.machine().lower() in {"x86_64", "amd64", "arm64", "aarch64"}:
    strict = ["-O3", "-fno-fast-math", "-ffp-contract=off"]
    simd = ["-fopenmp-simd"] if sys.platform == "linux" else []
    extensions.append(Extension("celeris._mapstats", ["celeris/_mapstats.c"], optional=True,
                                extra_compile_args=strict + simd))
    if sys.platform == "linux":
        extensions.append(Extension("celeris._cpu", ["celeris/_cpu.c"], optional=True,
                                    extra_compile_args=strict + ["-fopenmp"], extra_link_args=["-fopenmp"]))

setup(ext_modules=extensions)
