# Changelog

All notable changes to **Silver Palace — 4K Loading Scene** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-12-14

### Fixed
- **60 FPS Cap on High-Refresh Displays:** Replaced interval-based skipping in `src/webgl/renderer.js` with a clamped delta-time accumulator (`frameAccumulatorMs %= targetFrameMs`), restoring steady `~60 FPS` pacing on 120/144/165Hz monitors without animation speed drift.

### Added
- **Explicit Asset Licensing Scope (`ASSETS_NOTICE.md`):** Created root [`ASSETS_NOTICE.md`](ASSETS_NOTICE.md) (and packed it into `dist/SilverPalace-Loading-4K.zip`) clarifying that MIT in `LICENSE` applies solely to source code, while `assets/` remain non-commercial fan-art © Silver Studio / Elementa Games.
- **Automated SHA-256 Release Checksums:** `scripts/package_release.py` now computes the live `SHA-256` digest of `dist/SilverPalace-Loading-4K.zip` and writes it directly into `dist/RELEASE_NOTES.md`.
- **README Requirements Section:** Added explicit OS, WebGL2 `RGBA16F` GPU, wallpaper host, and offline archive size requirements.

### Changed
- **24 FPS Showcase Preview GIF:** Upgraded `docs/media/preview.gif` to `1152×648` at **24 FPS** (`4.0s` seamless loop encoded via `gifski`) while staying under `4.9 MB` (`4.35 MB`).
- **Deeper `Midnight Sapphire` Preset:** Refined `Midnight Sapphire` (`#041B5C` / `#52C4FF`) in `src/config/presets.js` to suppress lower-mosaic warm gold bleed and refreshed `docs/media/presets_gallery.png`.
- **Repository Hygiene & Linguist Hints:** Renamed `tools/extraction/extract_v3_assets.py` → [`tools/extraction/extract_flow_and_atlas.py`](tools/extraction/extract_flow_and_atlas.py), removed leftover `hero_banner` / profile-card references from scripts, switched `README.md` download links to absolute GitHub URLs, updated `Performance` metrics, and added `linguist-generated` attributes in `.gitattributes`.

## [1.1.0] - 2026-12-14

### Added
- **Bilingual EN / VI UI:** Changed default `<html lang="en">`, added automatic browser language detection (`navigator.language` starting with `vi` -> Vietnamese, otherwise English), and added a live `EN / VI` switcher button inside the `H`-key controls drawer.
- **Full Wallpaper Engine Support:** Added root `project.json` declaring all 17 matching customization properties (`slider`, `combo`, `color`) and upgraded `window.wallpaperPropertyListener.applyUserProperties` to normalize Wallpaper Engine `0..1` space-separated RGB strings to `#RRGGBB`.
- **Community & Repo Docs:** Added `CHANGELOG.md`, `.github/ISSUE_TEMPLATE/bug_report.md`, quick-start `README.txt` inside the release `.zip`, and [`tools/extraction/README.md`](tools/extraction/README.md).

### Changed
- **Distinct `Astral Silver` Preset:** Tuned `Astral Silver` (`#232A38` / `#F5F8FF`, significantly lower saturation) so all four presets in `docs/media/presets_gallery.png` have unmistakable visual separation.
- **Asset Deduplication:** Removed redundant duplicate `.webp`/`.png` copies in `assets/` (keeping `preview_thumb.png` and the 9 offline base64 `.js` bundles loaded at runtime), shrinking the repository and release `.zip` size substantially.
- **Repository Organization:** Moved offline extraction and verification scripts (`analyze_video.py`, `extract_assets.py`, `extract_fine_features.py`, `extract_v3_assets.py`, `verify_wallpaper.py`) out of `scripts/` into `tools/extraction/`, and removed unrelated profile/handoff clutter from the root.
- **Licensing & Metadata Clarity:** Updated `LivelyInfo.json` (`AppVersion: 1.1.0`, clarified MIT code vs. non-commercial fan-art assets, replaced "procedural" with "hybrid WebGL2") and rewrote `README.md` around a faster Install -> Customize -> Details flow.
- **Showcase Media:** Compressed `docs/media/preview.gif` under 4.8 MB via 2-pass FFmpeg encoding, refreshed `docs/media/presets_gallery.png`, and recaptured `docs/media/controls_ui.png` in English with clean 4K status readout.

### Fixed
- **VSync Frame Pacing:** Adjusted the frame-cap interval in `src/webgl/renderer.js` (`0.85 * 1000 / targetFps`) to prevent 60Hz `requestAnimationFrame` jitter from dropping frames when `FPS Limit` is set to `60`.
- **HTTP Console Cleanliness:** Updated `src/main.js` image loader to decode preloaded inline data bundles directly before falling back to relative paths.

## [1.0.0] - 2026-12-14

### Added
- Initial release of the 4K WebGL2 (`RGBA16F` HDR) *Silver Palace* loading scene live wallpaper.
- Hybrid 5-pass pipeline: 4K clean mosaic plate, Dual-Phase RK2 flow-mapped impasto ribbons, 4K glyph & vortex atlas, 360° polar lensing arch + horizon beam + 61-ray lower fan, 14k GPU sand particles, and selective HDR bloom.
- Lively Wallpaper integration (`LivelyInfo.json`, `LivelyProperties.json`), interactive `H`-key controls drawer, and automated ZIP packager (`scripts/package_release.py`).
