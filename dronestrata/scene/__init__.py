# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local-frame scenes from ordinary photographs.

A scene job never needs GPS and never produces survey coordinates. Everything
here works in ``local_unscaled`` units: distances are consistent inside one
connected group of photos and have no metric meaning until a person supplies a
measured length. Map jobs keep their own contract in ``colmap_engine``.

Modules that run inside the splat interpreter (Python 3.10 with PyTorch) must
stay importable there: ``colmap_io``, ``pack`` and ``trainer`` use only syntax
and libraries available in that environment.
"""

SCHEMA = "dronestrata.scene/v1"
FRAME = "local_unscaled"
