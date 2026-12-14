# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job types holding the picks table of 3D picks in tomograms (no heavy imports: the dashboard's polls read it)."""

PICK_JOB_TYPES = ("TomoPick", "TomoHandPick")      # every consumer of a TomoPick job takes them all
