# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import sys


def main() -> int:
    try:
        from .safe_ops import launcher_main
    except ImportError as exc:
        sys.stderr.write(
            f"dronesuit could not start: {exc}\n\n"
            "This usually means the Python dependencies are not installed yet.\n"
            "From the dronesuit folder run:\n\n"
            "    ./install.sh\n"
            "    ./start.sh\n\n"
            "or manually: python3 -m venv .venv && .venv/bin/pip install . "
            "&& .venv/bin/python -m dronesuit serve\n"
        )
        return 1
    return launcher_main()


if __name__ == "__main__":
    raise SystemExit(main())
