"""Package the Silver Palace 4K live wallpaper into a Lively & Wallpaper Engine ready root ZIP archive.

Creates dist/SilverPalace-Loading-4K.zip with clean root entries:
  - index.html
  - LivelyInfo.json
  - LivelyProperties.json
  - project.json
  - LICENSE
  - ASSETS_NOTICE.md
  - README.txt
  - assets/
  - src/

Verifies archive integrity via zipfile.testzip(), computes SHA-256, validates
17-property parity between LivelyProperties.json and project.json, and writes
dist/RELEASE_NOTES.md with the real checksum.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = PROJECT_ROOT / "dist"
ZIP_PATH = DIST_DIR / "SilverPalace-Loading-4K.zip"
RELEASE_NOTES_PATH = DIST_DIR / "RELEASE_NOTES.md"
APP_VERSION = "1.2.0"

ROOT_FILES = (
    "index.html",
    "LivelyInfo.json",
    "LivelyProperties.json",
    "project.json",
    "LICENSE",
    "ASSETS_NOTICE.md",
)
ROOT_DIRS = ("assets", "src")
EXPECTED_TOP_LEVEL = {
    "index.html",
    "LivelyInfo.json",
    "LivelyProperties.json",
    "project.json",
    "LICENSE",
    "ASSETS_NOTICE.md",
    "README.txt",
    "assets",
    "src",
}

QUICKSTART_README_TXT = (
    f"Silver Palace — 4K Loading Scene (v{APP_VERSION})\n"
    "1. Lively Wallpaper: Drag & drop this .zip directly onto Lively (do NOT extract), then right-click -> Customize.\n"
    "2. Wallpaper Engine: Extract this .zip, then Create/Open Wallpaper -> select index.html (17 properties auto-mapped).\n"
    "3. Browser: Open index.html in Chrome/Edge and press H to toggle the bilingual EN/VI controls drawer.\n"
    "4. License & Assets: MIT applies to code only (LICENSE); see ASSETS_NOTICE.md for non-commercial fan-art asset terms.\n"
)

IGNORED_FILE_NAMES = {".DS_Store", "Thumbs.db", "ribbon_field.png", "ribbon_field.js"}
FORBIDDEN_SUBSTRINGS = (
    ".mkv",
    ".mp4",
    "analysis/",
    "verify/",
    "scripts/",
    "tools/",
    "docs/",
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


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def verify_zip(zip_path: Path) -> tuple[int, str, int]:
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
            or info.get("AppVersion") != APP_VERSION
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
        sha256_hex = compute_sha256(zip_path)
        print(f"Archive path : {zip_path}", flush=True)
        print(f"Archive size : {size_bytes:,} bytes ({size_bytes / (1024 * 1024):.2f} MiB / {size_bytes / 1_000_000:.2f} MB)", flush=True)
        print(f"SHA-256      : {sha256_hex}", flush=True)
        print(f"Total files  : {len(names)}", flush=True)
        print(f"Root entries : {sorted(top_level)}", flush=True)
        print("LivelyInfo   :", json.dumps({k: info[k] for k in ("AppVersion", "Title", "Author", "License", "FileName")}, ensure_ascii=False), flush=True)
        print(f"WE project   : {len(we_props)} properties matched 1:1 with LivelyProperties.json", flush=True)
        print("ZIP VERIFICATION PASSED", flush=True)
        return size_bytes, sha256_hex, len(names)


def write_release_notes(zip_path: Path, size_bytes: int, sha256_hex: str, file_count: int) -> Path:
    mb_dec = size_bytes / 1_000_000.0
    mib_bin = size_bytes / (1024.0 * 1024.0)
    notes = f"""# Silver Palace — 4K Loading Scene `v{APP_VERSION}`

**4K hybrid WebGL2 (`RGBA16F` HDR) live wallpaper** recreating the loading screen of *Silver Palace* (Silver Studio / Elementa Games), with bilingual **EN/VI controls**, **Lively Wallpaper & Wallpaper Engine** integration, and calibrated frame pacing.

---

## Quick Install

### Lively Wallpaper (Windows)
1. Download **`{zip_path.name}`** attached below *(do **not** download `Source code (zip)` and do **not** extract before importing)*.
2. **Drag & drop `{zip_path.name}`** straight onto the Lively Wallpaper window.
3. Right-click the active wallpaper → **Customize** to adjust speed, presets, resolution, and icon readability dimming.

### Wallpaper Engine (Windows / Steam)
1. Download and extract **`{zip_path.name}`**.
2. Click **Create Wallpaper / Open Wallpaper** → select **`index.html`**.
3. All **17 properties** map automatically via `project.json`.

### Browser / Live Demo
- Open **[Live Demo](https://hshhs910.github.io/silver-palace-loading/)** or open local `index.html`, then press **`H`** to toggle the bilingual **EN / VI** controls drawer.

---

## What's New in `v{APP_VERSION}`

- **True 60 FPS Cap on 120/144/165Hz Displays:** Replaced frame-interval gating in `src/webgl/renderer.js` with a delta-time accumulator so `fpsLimit = 60` holds steady ~60 FPS on high-refresh monitors without frame drift.
- **Explicit Asset Licensing Scope (`ASSETS_NOTICE.md`):** Separated pure MIT source licensing (`LICENSE`) from non-commercial fan-art asset terms (`ASSETS_NOTICE.md`, also included at the root of `{zip_path.name}`).
- **Smoother 24 FPS Showcase & Refined `Midnight Sapphire`:** Upgraded `docs/media/preview.gif` to 24 FPS under 4.9 MB and deepened cool indigo-cerulean separation in `Midnight Sapphire`.
- **Automated Checksums & Repository Polish:** Added real `SHA-256` generation to `package_release.py`, renamed `tools/extraction/extract_flow_and_atlas.py`, switched README download URLs to absolute paths, and refined `.gitattributes` Linguist rules.

---

## Checksums & Archive Info

- **File:** `{zip_path.name}` (`{size_bytes:,}` bytes · `{mb_dec:.2f} MB` / `{mib_bin:.2f} MiB` · `{file_count}` files)
- **Root Layout:** `index.html`, `LivelyInfo.json`, `LivelyProperties.json`, `project.json`, `LICENSE`, `ASSETS_NOTICE.md`, `README.txt`, `assets/`, `src/`
- **SHA-256:**
```text
{sha256_hex}  {zip_path.name}
```
Verify locally in PowerShell:
```powershell
Get-FileHash {zip_path.name} -Algorithm SHA256
```
"""
    RELEASE_NOTES_PATH.write_text(notes, encoding="utf-8")
    return RELEASE_NOTES_PATH


def main() -> int:
    zp = package_zip()
    size_bytes, sha256_hex, file_count = verify_zip(zp)
    notes_path = write_release_notes(zp, size_bytes, sha256_hex, file_count)
    print(f"Release notes: {notes_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
