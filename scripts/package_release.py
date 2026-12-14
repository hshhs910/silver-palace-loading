"""Package the Silver Palace 4K live wallpaper into a Lively & Wallpaper Engine ready root ZIP archive.

Creates dist/SilverPalace-Loading-4K.zip with clean root entries:
  - index.html
  - LivelyInfo.json
  - LivelyProperties.json
  - project.json
  - LICENSE
  - README.txt
  - assets/
  - src/

Verifies archive integrity, exact root layout (no wrapper directory), exclusion
of source videos/analysis/verify/docs/scripts/tools/git artifacts, and metadata parity.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = PROJECT_ROOT / "dist"
ZIP_PATH = DIST_DIR / "SilverPalace-Loading-4K.zip"

ROOT_FILES = (
    "index.html",
    "LivelyInfo.json",
    "LivelyProperties.json",
    "project.json",
    "LICENSE",
)
ROOT_DIRS = ("assets", "src")
EXPECTED_TOP_LEVEL = {
    "index.html",
    "LivelyInfo.json",
    "LivelyProperties.json",
    "project.json",
    "LICENSE",
    "README.txt",
    "assets",
    "src",
}

QUICKSTART_README_TXT = (
    "Silver Palace — 4K Loading Scene (v1.1.0)\n"
    "1. Lively Wallpaper: Drag & drop this .zip directly onto Lively (do NOT extract), then right-click -> Customize.\n"
    "2. Wallpaper Engine: Extract this .zip, then Create/Open Wallpaper -> select index.html (17 properties auto-mapped).\n"
    "3. Browser: Open index.html in Chrome/Edge and press H to toggle the bilingual EN/VI controls drawer.\n"
    "4. Repo & License: https://github.com/hshhs910/silver-palace-loading | Code: MIT / Assets: Non-commercial fan-art\n"
)

IGNORED_FILE_NAMES = {".DS_Store", "Thumbs.db", "ribbon_field.png", "ribbon_field.js", "PROFILE_CARD.md"}
FORBIDDEN_SUBSTRINGS = (
    ".mkv",
    ".mp4",
    "analysis/",
    "verify/",
    "scripts/",
    "tools/",
    "docs/",
    "PROFILE_CARD.md",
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
        zf.writestr("README.txt", QUICKSTART_README_TXT)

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

        for required in (*ROOT_FILES, "README.txt"):
            if required not in names:
                raise RuntimeError(f"Required root file absent from archive root: {required}")

        for entry in names:
            for bad_pat in FORBIDDEN_SUBSTRINGS:
                if bad_pat in entry:
                    raise RuntimeError(f"Forbidden entry found in archive: {entry!r} (matched {bad_pat!r})")
            if entry.startswith("assets/") and entry.endswith(".webp"):
                raise RuntimeError(f"Duplicate texture found in archive assets/: {entry!r}")

        info = json.loads(zf.read("LivelyInfo.json").decode("utf-8"))
        if (
            info.get("Title") != "Silver Palace — 4K Loading Scene"
            or info.get("Author") != "hshhs910"
            or info.get("AppVersion") != "1.1.0"
        ):
            raise RuntimeError(f"Unexpected LivelyInfo.json metadata inside ZIP: {info}")

        lively_props = set(json.loads(zf.read("LivelyProperties.json").decode("utf-8")).keys())
        we_proj = json.loads(zf.read("project.json").decode("utf-8"))
        we_props = set((we_proj.get("general") or {}).get("properties", {}).keys())
        if we_proj.get("file") != "index.html" or we_proj.get("type") != "web":
            raise RuntimeError(f"Unexpected project.json entry/type: {we_proj}")
        if lively_props != we_props or len(we_props) != 17:
            raise RuntimeError(
                f"Property parity mismatch between LivelyProperties.json ({len(lively_props)}) "
                f"and project.json ({len(we_props)}): diff={lively_props ^ we_props}"
            )

        size_bytes = zip_path.stat().st_size
        print(f"Archive path : {zip_path}", flush=True)
        print(f"Archive size : {size_bytes:,} bytes ({size_bytes / (1024 * 1024):.2f} MiB / {size_bytes / 1_000_000:.2f} MB)", flush=True)
        print(f"Total files  : {len(names)}", flush=True)
        print(f"Root entries : {sorted(top_level)}", flush=True)
        print("LivelyInfo   :", json.dumps({k: info[k] for k in ("AppVersion", "Title", "Author", "License", "FileName")}, ensure_ascii=False), flush=True)
        print(f"WE project   : {len(we_props)} properties matched 1:1 with LivelyProperties.json", flush=True)
        print("ZIP VERIFICATION PASSED", flush=True)


def main() -> int:
    zp = package_zip()
    verify_zip(zp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
