# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Project creation and opening at paths inside a release install."""
import os

import pytest

from celeris.installer import write_record
from celeris.project import Project

RELEASE = dict(source="release", version="1.0", complete=True,
               build=dict(kind="cpu", index=None, uses=[], unused=[]))


@pytest.mark.parametrize("owned", ["app", "app.old", "app.new", "env"])
def test_cannot_create_a_project_in_an_installer_owned_folder(tmp_path, owned):
    prefix = tmp_path / "Celeris"
    write_record(str(prefix), RELEASE)
    root = prefix / owned / "nested" / "new-project"
    with pytest.raises(ValueError, match="choose a folder outside"):
        Project(str(root))
    assert not root.exists()
    assert os.path.isfile(Project(str(prefix / "my-projects" / "new-project")).db_path)


def test_can_open_an_existing_project_in_an_installer_owned_folder(tmp_path):
    prefix = tmp_path / "Celeris"
    root = prefix / "app" / "old-project"
    original = Project(str(root))
    write_record(str(prefix), RELEASE)
    assert Project(str(root)).db_path == original.db_path


def test_unrelated_install_record_does_not_block_project_creation(tmp_path):
    write_record(str(tmp_path), {"source": "release", "complete": True})
    root = tmp_path / "app" / "cryoem"
    assert os.path.isfile(Project(str(root)).db_path)
