# Changelog

All notable changes to **Silver Palace — 4K Loading Scene** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
