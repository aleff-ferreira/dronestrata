# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class CleanBuildPy(_build_py):
    """Prevent obsolete hashed web assets from leaking into later wheels."""

    def run(self) -> None:
        build_root = Path(self.build_lib)
        top_level_packages = {name.split(".", 1)[0] for name in self.packages or []}
        for name in top_level_packages:
            shutil.rmtree(build_root / name, ignore_errors=True)
        super().run()


setup(cmdclass={"build_py": CleanBuildPy})
