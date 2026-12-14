#!/usr/bin/env python3
"""
TRIANGULATE — Daily Release Promoter
------------------------------------
Moves any vault/YYYY-MM-DD.json with date <= today (UTC) into public/puzzles/,
and rebuilds public/puzzles/manifest.json so Cloudflare Pages auto-deploys it.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VAULT_DIR = REPO_ROOT / "vault"
PUBLIC_PUZZLES_DIR = REPO_ROOT / "public" / "puzzles"
MANIFEST_PATH = PUBLIC_PUZZLES_DIR / "manifest.json"


def main() -> None:
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_PUZZLES_DIR.mkdir(parents=True, exist_ok=True)

    today_utc = dt.datetime.now(dt.timezone.utc).date()
    promoted = []

    for vault_file in sorted(VAULT_DIR.glob("????-??-??.json")):
        date_str = vault_file.stem
        try:
            file_date = dt.date.fromisoformat(date_str)
        except ValueError:
            continue

        if file_date <= today_utc:
            dest = PUBLIC_PUZZLES_DIR / vault_file.name
            shutil.move(str(vault_file), str(dest))
            promoted.append(date_str)
            print(f"[RELEASED] {date_str} -> public/puzzles/{vault_file.name}")

    # Rebuild manifest.json from all published puzzles
    published_dates = sorted(
        p.stem for p in PUBLIC_PUZZLES_DIR.glob("????-??-??.json")
    )

    manifest = {
        "latest": published_dates[-1] if published_dates else None,
        "dates": published_dates,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if promoted:
        print(f"Promoted {len(promoted)} puzzle(s): {', '.join(promoted)}")
    else:
        print(f"No new puzzles to release for {today_utc.isoformat()} UTC.")
    print(f"Manifest updated with {len(published_dates)} total live puzzle(s).")


if __name__ == "__main__":
    main()
