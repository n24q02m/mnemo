"""Tests verifying mnemo package import stays lazy."""

from __future__ import annotations

import subprocess
import sys


def test_import_mnemo_does_not_eagerly_import_server():
    code = (
        "import sys, mnemo; "
        "assert 'mnemo.server' not in sys.modules, 'mnemo.server eagerly imported'; "
        "from mnemo import main; "
        "assert callable(main)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
