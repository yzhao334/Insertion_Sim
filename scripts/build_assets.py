"""Build YAM Pro URDF and realistic connector CAD assets (rj45, molex, usbc)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from insertion_env.assets import build_connector_assets, build_yam_pro_urdf
from insertion_env.config import CONNECTOR_SPECS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clearance-mm",
        type=float,
        default=None,
        help="Override per-side socket clearance (mm) for all connectors",
    )
    args = parser.parse_args()

    urdf_path = build_yam_pro_urdf(include_visuals=True)
    build_yam_pro_urdf(include_visuals=False)
    print(f"Built YAM Pro URDFs: {urdf_path.relative_to(REPO_ROOT)} (+ _phys.urdf)")

    for cname in CONNECTOR_SPECS:
        cdir = build_connector_assets(cname, clearance_mm=args.clearance_mm)
        print(f"Built {cname} CAD assets: {cdir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
