# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = []
# ///
"""Pack all GLSL shader files in src/shaders/ into src/shaders/shaderBundle.js."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHADERS_DIR = PROJECT_ROOT / "src" / "shaders"
OUT_PATH = SHADERS_DIR / "shaderBundle.js"

SHADER_MAP = [
    ("fullscreenVert", "fullscreen.vert.glsl"),
    ("sceneFrag", "scene.frag.glsl"),
    ("sceneBhFrag", "scene_bh.frag.glsl"),
    ("spritesVert", "sprites.vert.glsl"),
    ("spritesFrag", "sprites.frag.glsl"),
    ("particlesVert", "particles.vert.glsl"),
    ("particlesFrag", "particles.frag.glsl"),
    ("bloomExtractFrag", "bloom_extract.frag.glsl"),
    ("bloomBlurFrag", "bloom_blur.frag.glsl"),
    ("compositePostFrag", "composite_post.frag.glsl"),
]


def main() -> int:
    bundle: dict[str, str] = {}
    for key, fname in SHADER_MAP:
        fpath = SHADERS_DIR / fname
        if fpath.exists():
            bundle[key] = fpath.read_text(encoding="utf-8")

    js_text = (
        "window.SilverPalace = window.SilverPalace || {};\n"
        f"window.SilverPalace.SHADERS = {json.dumps(bundle, indent=2)};\n"
    )
    OUT_PATH.write_text(js_text, encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(js_text)} bytes, {len(bundle)} shaders).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
