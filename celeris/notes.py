# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Notes among a job's warnings: a summary warning that starts with NOTE is a note - a check that could not decide
(mapcheck's abstaining class check, the directional FSC's anisotropy on a tilted collection, TemplateMatch's map on a
cube) - shown apart and at lower severity, and never counted as a warning (the job list's mark, the End-to-end page,
the report, api JobResult.warnings). diagnostics re-exports both; this module imports nothing, so light readers of
summaries (jobspec, e2e, report) use it without torch."""

NOTE = "note: "


def is_note(w) -> bool:
    return isinstance(w, str) and w.startswith(NOTE)


def warnings_only(ws) -> list:
    """A summary's warnings without its notes."""
    return [w for w in (ws or []) if not is_note(w)]


def notes_only(ws) -> list:
    """A summary's notes, without the prefix."""
    return [w[len(NOTE):] for w in (ws or []) if is_note(w)]
