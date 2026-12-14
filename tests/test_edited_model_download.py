# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

import json
import os

import pytest


def test_windows_edited_model_download_allows_publication_while_streaming(tmp_path, monkeypatch):
    import sys
    from celeris.modelzone import edit_snapshot
    from celeris.webapp_jobs import EditedModelResponse

    path = tmp_path / "current.cif"
    with edit_snapshot(str(tmp_path)):
        path.write_bytes(b"old model")
        (tmp_path / "state.json").write_text(json.dumps({"files_revision": "old"}), encoding="utf-8")
        (tmp_path / "current_revision.json").write_text(json.dumps({"revision": "old", "files": ["cif"]}), encoding="utf-8")
    pending = tmp_path / "next.cif"
    pending.write_bytes(b"new model")
    descriptors = []
    open_fd = os.open

    def track_open(name, flags, *args, **kwargs):
        fd = open_fd(name, flags, *args, **kwargs)
        if os.fspath(name) == str(path):
            descriptors.append(fd)
        return fd

    monkeypatch.setattr(os, "open", track_open)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        fd = EditedModelResponse(str(path), revision="old")._open_fd()
    try:
        original_fd, = descriptors
        with pytest.raises(OSError):
            os.fstat(original_fd)   # Windows allows publication only after the original handle closes.
        os.replace(pending, path)
        assert os.read(fd, 1024) == b"old model"
    finally:
        os.close(fd)
    assert path.read_bytes() == b"new model"
