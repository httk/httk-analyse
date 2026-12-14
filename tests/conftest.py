"""Shared support for this repository's tests (see ``tests/README.md``)."""

from pathlib import Path

#: The ``tests/`` directory and the repository root, for tests that read repository files.
TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
