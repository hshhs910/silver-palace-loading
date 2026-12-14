"""Package the Silver Palace 4K live wallpaper into a Lively-ready root ZIP archive.

Creates dist/SilverPalace-Loading-4K.zip with strictly 5 root entries:
  - index.html
  - LivelyInfo.json
  - LivelyProperties.json
  - assets/
  - src/

Verifies archive integrity, exact root layout (no wrapper directory), exclusion
of source videos/analysis/verify/docs/scripts/git artifacts, and Lively metadata.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = PROJECT_ROOT / "dist"
ZIP_PATH = DIST_DIR / "SilverPalace-Loading-4K.zip"

ROOT_FILES = ("index.html", "LivelyInfo.json", "LivelyProperties.json")
ROOT_DIRS = ("assets", "src")
EXPECTED_TOP_LEVEL = {"index.html", "LivelyInfo.json", "LivelyProperties.json", "assets", "src"}

IGNORED_FILE_NAMES = {".DS_Store", "Thumbs.db", "ribbon_field.png", "ribbon_field.js"}
FORBIDDEN_SUBSTRINGS = (
    ".mkv",
    ".mp4",
    "analysis/",
    "verify/",
    "scripts/",
    "docs/",
    "V3_HANDOFF.md",
    ".git/",
    "dist/",
    "__pycache__",
    "ribbon_field",
)


def should_include_rel(rel_posix: str, name: str) -> bool:
    if name in IGNORED_FILE_NAMES or name.endswith(".pyc"):
        return False
    parts = rel_posix.split("/")
    if "__pycache__" in parts or ".git" in parts:
        return False
    return True


def package_zip() -> Path:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    files_to_pack: list[tuple[Path, str]] = []
    for fname in ROOT_FILES:
        src = PROJECT_ROOT / fname
        if not src.is_file():
            raise FileNotFoundError(f"Required root file missing: {src}")
        files_to_pack.append((src, fname))

    for dname in ROOT_DIRS:
        dir_path = PROJECT_ROOT / dname
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Required directory missing: {dir_path}")
        for p in sorted(dir_path.rglob("*")):
            if not p.is_file():
                continue
            rel_posix = p.relative_to(PROJECT_ROOT).as_posix()
            if should_include_rel(rel_posix, p.name):
                files_to_pack.append((p, rel_posix))

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for abs_path, arcname in files_to_pack:
            zf.write(abs_path, arcname=arcname)

    return ZIP_PATH


def verify_zip(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupted ZIP entry detected: {bad}")

        names = zf.namelist()
        top_level = {n.split("/", 1)[0] for n in names}
        if top_level != EXPECTED_TOP_LEVEL:
            raise RuntimeError(
                f"Root entries mismatch! Expected {sorted(EXPECTED_TOP_LEVEL)}, got {sorted(top_level)}"
            )

        for required in ROOT_FILES:
            if required not in names:
                raise RuntimeError(f"Required root file absent from archive root: {required}")

        for entry in names:
            for bad_pat in FORBIDDEN_SUBSTRINGS:
                if bad_pat in entry:
                    raise RuntimeError(f"Forbidden entry found in archive: {entry!r} (matched {bad_pat!r})")

        info = json.loads(zf.read("LivelyInfo.json").decode("utf-8"))
        if info.get("Title") != "Silver Palace — 4K Loading Scene" or info.get("Author") != "hshhs910":
            raise RuntimeError(f"Unexpected LivelyInfo.json metadata inside ZIP: {info}")

        size_bytes = zip_path.stat().st_size
        print(f"Archive path : {zip_path}", flush=True)
        print(f"Archive size : {size_bytes:,} bytes ({size_bytes / (1024 * 1024):.2f} MiB / {size_bytes / 1_000_000:.2f} MB)", flush=True)
        print(f"Total files  : {len(names)}", flush=True)
        print(f"Root entries : {sorted(top_level)}", flush=True)
        print("LivelyInfo   :", json.dumps({k: info[k] for k in ("Title", "Author", "Contact", "FileName")}, ensure_ascii=False), flush=True)
        print("ZIP VERIFICATION PASSED", flush=True)


def main() -> int:
    zp = package_zip()
    verify_zip(zp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
