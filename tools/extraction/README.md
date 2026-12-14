# Extraction & Forensic Pipeline (Reference Only)

> **Forkers & Customizers:** You **do NOT need** anything in this folder to install, run, fork, customize colors/shaders, or build release packages of this wallpaper.
>
> Use the ready-to-run scripts in [`../../scripts/`](../../scripts/) instead:
> - `scripts/build_shader_bundle.py` — rebuilds `src/shaders/shaderBundle.js` after editing `.glsl` shaders
> - `scripts/package_release.py` — builds `dist/SilverPalace-Loading-4K.zip`
> - `scripts/generate_showcase_media.py` — captures `docs/media/` screenshots & `preview.gif` via headless Chrome

## What These Files Are

These scripts are the **offline source-analysis, texture extraction, and quantitative verification pipeline** originally used to derive the hybrid 4K scene assets and shader geometry (`src/data/sceneData.js` and `assets/*.js`) from a local 4K screen recording (`Silver_Palace_07_25.mkv`, excluded from git for copyright and file-size reasons):

| Script | Purpose | Requires Local `.mkv`? |
| :--- | :--- | :---: |
| `analyze_video.py` | Extracts key frames, layer kinematics, optical flow, and baseline `analysis/spec.json` | Yes |
| `extract_assets.py` | Synthesizes clean 4K static plate and initial geometry | Yes |
| `extract_fine_features.py` | Extracts orbital glyphs, inner dots, radial rays, and spline profiles | Yes |
| `extract_flow_and_atlas.py` | Generates flow-advected ribbon pigment/flow fields, polar lensing arch, horizon beam, impasto brush atlas & `glyph_atlas` | Yes |
| `verify_wallpaper.py` | Compares live WebGL2 output against the local video via SSIM, Delta-E, IoU, and motion correlation | Yes |

## Running (Only If Supplying Your Own Source Capture)

Place a 4K 30fps recording at `Silver_Palace_07_25.mkv` in the repository root and run scripts with [`uv`](https://docs.astral.sh/uv/):

```powershell
uv run tools/extraction/analyze_video.py
uv run tools/extraction/extract_flow_and_atlas.py
uv run tools/extraction/verify_wallpaper.py --v3-iter 1
```
