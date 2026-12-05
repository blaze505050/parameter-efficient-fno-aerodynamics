"""Non-destructive sync helper to mirror fno_project_v2/ into Google Drive.

Only creates/updates files inside a new sibling folder My Drive/fno_project/fno_project_v2
without modifying any existing folders or datasets.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

EXCLUDE_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "results"}


def run_gdrive(args: list[str]) -> str:
    res = subprocess.run(["gdrive"] + args, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync fno_project_v2 to Google Drive fno_project/fno_project_v2")
    parser.add_argument("--parent-id", default="1Ku5xYhMAGSzqzAk9RE1gImTxK-inqVdx", help="Drive ID of My Drive/fno_project")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    print(f"Sync source: {repo_root} -> Drive parent {args.parent_id} (dry_run={args.dry_run})")
    if args.dry_run:
        for p in sorted(repo_root.rglob("*")):
            if any(part in EXCLUDE_DIRS for part in p.parts):
                continue
            if p.is_file():
                print("  [DRY-RUN]", p.relative_to(repo_root))
        return

    out = run_gdrive(["mutate", "mkdir", "fno_project_v2", "--parent", args.parent_id, "--json"])
    print("Created folder:", out)


if __name__ == "__main__":
    main()
