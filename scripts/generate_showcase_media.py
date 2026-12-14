# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "playwright>=1.48",
#   "pillow>=10.4",
#   "numpy>=1.26",
# ]
# ///
"""Generate showcase media for Silver Palace — 4K Loading Scene in docs/media/.

Captures deterministic hardware WebGL2 frames directly from index.html via headless
Google Chrome, producing:
  - docs/media/preview.gif         (960x540 seamless loop, 15 fps, FFmpeg 2-pass, <= 4.8 MB)
  - docs/media/presets_gallery.png (2x2 labeled grid of 4 presets, < 1.5 MB)
  - docs/media/controls_ui.png     (1920x1080 EN UI with H-key panel open, < 1.5 MB)
"""

from __future__ import annotations

import argparse
import functools
import http.server
import io
import json
import socketserver
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_MEDIA_DIR = PROJECT_ROOT / "docs" / "media"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

ANCHOR_T_SEC = 1.658
CYCLE_PERIOD_SEC = 8.033333

GIF_MAX_BYTES = 4_800_000          # <= 4.8 MB strict ceiling
PNG_MAX_BYTES = 1_450_000          # Strictly < 1.5 MB (1,500,000 bytes)

PRESET_LABELS = [
    "Original Silver Palace",
    "High-Contrast Royal Gold",
    "Midnight Sapphire",
    "Astral Silver",
]

READINESS_JS = """() => {
  const dbg = window.__SILVER_PALACE_DEBUG__;
  if (!dbg || typeof dbg.getDiagnostics !== 'function') return false;
  const d = dbg.getDiagnostics();
  return Boolean(d && d.plateLoaded === true && d.allTexturesLoaded === true);
}"""


def log(msg: str) -> None:
    print(msg, flush=True)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def start_local_server(root_dir: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(root_dir))
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def wait_for_settled(page: Any) -> None:
    page.evaluate(
        "() => (document.fonts ? document.fonts.ready : Promise.resolve())"
        ".then(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))))"
    )


def capture_png_image(page: Any) -> Image.Image:
    wait_for_settled(page)
    raw = page.screenshot(type="png")
    return Image.open(io.BytesIO(raw)).convert("RGB")


def encode_png_under_limit(img: Image.Image, out_path: Path, max_bytes: int = PNG_MAX_BYTES) -> dict[str, Any]:
    """Save crisp PNG strictly under max_bytes, keeping native resolution via indexed palette if needed."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Attempt 1: Full 24-bit lossless PNG with max zlib compression
    img.save(out_path, format="PNG", optimize=True, compress_level=9)
    sz = out_path.stat().st_size
    if sz <= max_bytes:
        return {"width": img.width, "height": img.height, "bytes": sz, "mode": "rgb24_lossless"}

    # Attempt 2: Full-resolution 256-color FFmpeg palettegen/paletteuse PNG (keeps exact 1920x1080)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        src_png = tmp / "src.png"
        pal_png = tmp / "palette.png"
        opt_png = tmp / "opt.png"
        img.save(src_png, format="PNG")

        for max_colors, dither in [(256, "sierra2_4a"), (256, "bayer:bayer_scale=2"), (192, "bayer:bayer_scale=2")]:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(src_png),
                    "-vf", f"palettegen=max_colors={max_colors}:stats_mode=full",
                    str(pal_png),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(src_png), "-i", str(pal_png),
                    "-lavfi", f"paletteuse=dither={dither}",
                    "-compression_level", "100",
                    str(opt_png),
                ],
                check=True,
            )
            osz = opt_png.stat().st_size
            if osz <= max_bytes:
                out_path.write_bytes(opt_png.read_bytes())
                return {
                    "width": img.width,
                    "height": img.height,
                    "bytes": osz,
                    "mode": f"indexed_{max_colors}_{dither}",
                }

    # Attempt 3: Gentle downscale while preserving 16:9 if even indexed 256 exceeded limit
    for target_w, target_h in [(1600, 900), (1440, 810), (1280, 720)]:
        scaled = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        scaled.save(out_path, format="PNG", optimize=True, compress_level=9)
        sz = out_path.stat().st_size
        if sz <= max_bytes:
            return {"width": target_w, "height": target_h, "bytes": sz, "mode": "rgb24_scaled"}

    raise RuntimeError(f"Could not compress {out_path.name} under {max_bytes} bytes (last size={sz})")


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ]
    for p in candidates:
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def capture_raw_loop_frames(
    page: Any,
    n_frames: int,
    cycle_span_sec: float,
    blend_k: int,
) -> list[np.ndarray]:
    """Capture N + blend_k deterministic frames at uniform phase steps."""
    total_capture = n_frames + blend_k
    raw_frames: list[np.ndarray] = []
    dt = cycle_span_sec / float(n_frames)
    for i in range(total_capture):
        t_sec = ANCHOR_T_SEC + i * dt
        page.evaluate(f"() => {{ window.__SILVER_PALACE_DEBUG__.setDeterministicTime({t_sec:.6f}); }}")
        img = capture_png_image(page)
        raw_frames.append(np.asarray(img, dtype=np.uint8))
        if (i + 1) % 40 == 0 or i + 1 == total_capture:
            log(f"    Captured frame {i + 1}/{total_capture} (t={t_sec:.3f}s)")
    return raw_frames


def make_seamless_loop(raw_slice: list[np.ndarray], n_frames: int, blend_k: int, deadband: int) -> list[np.ndarray]:
    """Tail-blend raw frames into head and suppress sub-threshold background sensor shimmer."""
    blended_frames = [f.copy() for f in raw_slice[:n_frames]]
    for k in range(blend_k):
        alpha = float(blend_k - k) / float(blend_k + 1)
        head = raw_slice[k].astype(np.float32)
        tail = raw_slice[n_frames + k].astype(np.float32)
        blended_frames[k] = np.clip(np.rint(head * (1.0 - alpha) + tail * alpha), 0, 255).astype(np.uint8)

    if deadband <= 0:
        return blended_frames

    out = [blended_frames[0]]
    prev = blended_frames[0].astype(np.int16)
    for idx in range(1, len(blended_frames)):
        cur_u8 = blended_frames[idx]
        cur = cur_u8.astype(np.int16)
        max_diff = np.max(np.abs(cur - prev), axis=2)
        keep_cur = max_diff > deadband
        nxt = np.where(keep_cur[:, :, None], cur_u8, out[-1])
        out.append(nxt)
        prev = nxt.astype(np.int16)
    return out


def encode_gif_two_pass_from_dir(
    frames_dir: Path,
    fps: int,
    out_gif: Path,
    max_colors: int,
    bayer_scale: int,
    scale_wh: tuple[int, int] | None = None,
) -> int:
    pal_path = frames_dir / "palette.png"
    scale_prefix = f"scale={scale_wh[0]}:{scale_wh[1]}:flags=lanczos," if scale_wh is not None else ""
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-framerate", str(fps),
            "-i", str(frames_dir / "f%04d.png"),
            "-vf", f"{scale_prefix}palettegen=max_colors={max_colors}:stats_mode=diff",
            str(pal_path),
        ],
        check=True,
    )
    if scale_wh is not None:
        lavfi = (
            f"[0:v]scale={scale_wh[0]}:{scale_wh[1]}:flags=lanczos[x];"
            f"[x][1:v]paletteuse=dither=bayer:bayer_scale={bayer_scale}:diff_mode=rectangle"
        )
    else:
        lavfi = f"paletteuse=dither=bayer:bayer_scale={bayer_scale}:diff_mode=rectangle"

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-framerate", str(fps),
            "-i", str(frames_dir / "f%04d.png"),
            "-i", str(pal_path),
            "-lavfi", lavfi,
            "-loop", "0",
            str(out_gif),
        ],
        check=True,
    )
    return out_gif.stat().st_size


def generate_preview_gif(browser: Any, base_url: str, inspect_dir: Path | None) -> dict[str, Any]:
    log("[1/3] Generating docs/media/preview.gif (960x540 seamless 2-pass FFmpeg loop, <= 4.8 MB)...")
    ctx = browser.new_context(viewport={"width": 960, "height": 540}, device_scale_factor=1, locale="en-US")
    page = ctx.new_page()
    page.goto(base_url, wait_until="load")
    page.wait_for_function(READINESS_JS, timeout=30000)
    page.evaluate(
        "() => {"
        "  window.livelyPropertyListener('resolutionPreset', '1080p');"
        "  window.livelyPropertyListener('colorPreset', 'Original Silver Palace');"
        "  const p = document.getElementById('sp-controls-panel'); if (p) p.hidden = true;"
        "}"
    )
    wait_for_settled(page)

    fps = 15
    n_frames_4s = 60
    blend_k = 10
    raw_frames = capture_raw_loop_frames(page, n_frames_4s, CYCLE_PERIOD_SEC / 2.0, blend_k)
    ctx.close()

    out_gif = DOCS_MEDIA_DIR / "preview.gif"
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    target_limit = 4_700_000  # stay safely <= 4.80 MB

    # Try 960x540 @ 15fps first, then fallback to 854x480 if needed
    specs: list[tuple[tuple[int, int] | None, int, float, int, int, int]] = [
        (None, 60, 4.0, 8, 160, 5),
        (None, 60, 4.0, 10, 160, 5),
        (None, 60, 4.0, 10, 144, 5),
        (None, 60, 4.0, 12, 144, 5),
        (None, 60, 4.0, 12, 128, 5),
        (None, 60, 4.0, 14, 128, 5),
        (None, 60, 4.0, 14, 112, 5),
        ((854, 480), 60, 4.0, 6, 192, 4),
        ((854, 480), 60, 4.0, 10, 160, 5),
    ]

    chosen: dict[str, Any] | None = None
    last_written_key: tuple[int, int] | None = None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for scale_wh, n_frames, dur_sec, deadband, max_colors, bayer_scale in specs:
            if last_written_key != (n_frames, deadband):
                for old_png in tmp.glob("f*.png"):
                    old_png.unlink()
                seq = make_seamless_loop(raw_frames, n_frames, blend_k, deadband)
                for idx, arr in enumerate(seq):
                    Image.fromarray(arr).save(tmp / f"f{idx:04d}.png", format="PNG", compress_level=1)
                last_written_key = (n_frames, deadband)

            sz = encode_gif_two_pass_from_dir(tmp, fps, out_gif, max_colors, bayer_scale, scale_wh=scale_wh)
            w_out, h_out = scale_wh if scale_wh is not None else (960, 540)
            mb_dec = sz / 1_000_000.0
            log(
                f"    2-pass GIF ({w_out}x{h_out}, {dur_sec:.2f}s, {fps}fps, deadband={deadband}, colors={max_colors}, bayer={bayer_scale}): "
                f"{mb_dec:.2f} MB"
            )
            if sz <= target_limit:
                chosen = {
                    "width": w_out,
                    "height": h_out,
                    "duration_sec": dur_sec,
                    "fps": fps,
                    "frames": n_frames,
                    "deadband": deadband,
                    "max_colors": max_colors,
                    "bayer_scale": bayer_scale,
                    "bytes": sz,
                }
                break

    if chosen is None and out_gif.exists() and out_gif.stat().st_size <= GIF_MAX_BYTES:
        w_out, h_out = specs[-1][0] if specs[-1][0] is not None else (960, 540)
        chosen = {
            "width": w_out,
            "height": h_out,
            "duration_sec": specs[-1][2],
            "fps": fps,
            "frames": specs[-1][1],
            "deadband": specs[-1][3],
            "max_colors": specs[-1][4],
            "bayer_scale": specs[-1][5],
            "bytes": out_gif.stat().st_size,
        }

    if chosen is None:
        raise RuntimeError(f"Failed to pack preview.gif <= {GIF_MAX_BYTES} bytes")

    if inspect_dir is not None:
        inspect_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(out_gif) as gif_img:
            n_gif = getattr(gif_img, "n_frames", chosen["frames"])
            for label, f_idx in [("start", 0), ("mid", n_gif // 2), ("end", n_gif - 1)]:
                gif_img.seek(f_idx)
                gif_img.convert("RGB").save(inspect_dir / f"gif_{label}.png", format="PNG")

    chosen["mb"] = round(chosen["bytes"] / (1024.0 * 1024.0), 2)
    chosen["mb_decimal"] = round(chosen["bytes"] / 1_000_000.0, 2)
    return chosen


def generate_stills_and_gallery(browser: Any, base_url: str, hero_out: Path | None = None) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1. Controls UI (1920x1080 EN UI with H-key panel open at 4K render target)
    log("[2/3] Generating docs/media/controls_ui.png (1920x1080 EN UI with H-key panel)...")
    ctx1080 = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1, locale="en-US")
    page1080 = ctx1080.new_page()
    page1080.goto(f"{base_url}?lang=en", wait_until="load")
    page1080.wait_for_function(READINESS_JS, timeout=30000)

    if hero_out is not None:
        page1080.evaluate(
            f"() => {{"
            f"  window.livelyPropertyListener('resolutionPreset', '1080p');"
            f"  window.livelyPropertyListener('colorPreset', 'Original Silver Palace');"
            f"  window.__SILVER_PALACE_DEBUG__.setDeterministicTime({ANCHOR_T_SEC});"
            f"}}"
        )
        hero_img = capture_png_image(page1080)
        results["hero_banner"] = encode_png_under_limit(hero_img, hero_out)
        log(f"    Saved hero banner to {hero_out} ({results['hero_banner']})")

    page1080.evaluate(
        f"() => {{"
        f"  window.livelyPropertyListener('resolutionPreset', '4K (3840x2160)');"
        f"  window.livelyPropertyListener('colorPreset', 'Original Silver Palace');"
        f"  window.__SILVER_PALACE_DEBUG__.setDeterministicTime({ANCHOR_T_SEC});"
        f"}}"
    )
    page1080.keyboard.press("h")
    wait_for_settled(page1080)

    lang_attr = page1080.evaluate("() => document.documentElement.lang")
    status_text = page1080.evaluate(
        "() => (document.getElementById('sp-status-readout') || {}).textContent || ''"
    )
    panel_hidden = page1080.evaluate(
        "() => Boolean((document.getElementById('sp-controls-panel') || {}).hidden)"
    )
    if (
        lang_attr != "en"
        or panel_hidden
        or "3840" not in status_text
        or "HDR16F" not in status_text
        or "Loading" in status_text
        or "Initializing" in status_text
    ):
        raise RuntimeError(
            f"Controls panel state invalid: lang={lang_attr!r}, hidden={panel_hidden}, status={status_text!r}"
        )

    controls_img = capture_png_image(page1080)
    results["controls_ui"] = encode_png_under_limit(controls_img, DOCS_MEDIA_DIR / "controls_ui.png")
    results["controls_ui"]["status_text"] = status_text
    results["controls_ui"]["lang"] = lang_attr
    log(f"    Saved controls_ui.png ({results['controls_ui']})")
    ctx1080.close()

    # 2. Presets Gallery (2x2 labeled grid of 4 presets, 1920x1080 canvas of 960x540 tiles)
    log("[3/3] Generating docs/media/presets_gallery.png (2x2 labeled grid)...")
    ctx960 = browser.new_context(viewport={"width": 960, "height": 540}, device_scale_factor=1, locale="en-US")
    page960 = ctx960.new_page()
    page960.goto(base_url, wait_until="load")
    page960.wait_for_function(READINESS_JS, timeout=30000)
    page960.evaluate(
        f"() => {{"
        f"  window.livelyPropertyListener('resolutionPreset', '1080p');"
        f"  window.__SILVER_PALACE_DEBUG__.setDeterministicTime({ANCHOR_T_SEC});"
        f"}}"
    )

    tiles: list[tuple[str, Image.Image]] = []
    for preset in PRESET_LABELS:
        page960.evaluate(f"() => {{ window.livelyPropertyListener('colorPreset', {json.dumps(preset)}); }}")
        wait_for_settled(page960)
        tile_img = capture_png_image(page960)
        tiles.append((preset, tile_img))
    ctx960.close()

    grid = Image.new("RGB", (1920, 1080), (9, 13, 28))
    positions = [(0, 0), (960, 0), (0, 540), (960, 540)]
    for (_, tile_img), (px, py) in zip(tiles, positions):
        grid.paste(tile_img, (px, py))

    # Draw subtle 4px grid crosshair divider & translucent gold-bordered preset pills
    rgba_grid = grid.convert("RGBA")
    overlay = Image.new("RGBA", rgba_grid.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([958, 0, 961, 1080], fill=(14, 20, 44, 235))
    draw.rectangle([0, 538, 1920, 541], fill=(14, 20, 44, 235))

    font = load_font(24)
    for (label, _), (px, py) in zip(tiles, positions):
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 16, 9
        box_x0 = px + 22
        box_y1 = py + 540 - 20
        box_y0 = box_y1 - th - pad_y * 2
        box_x1 = box_x0 + tw + pad_x * 2
        draw.rounded_rectangle(
            [box_x0, box_y0, box_x1, box_y1],
            radius=9,
            fill=(7, 10, 26, 214),
            outline=(224, 191, 115, 220),
            width=2,
        )
        draw.text(
            (box_x0 + pad_x, box_y0 + pad_y - bbox[1] // 2),
            label,
            font=font,
            fill=(244, 240, 228, 255),
        )

    composited = Image.alpha_composite(rgba_grid, overlay).convert("RGB")
    results["presets_gallery"] = encode_png_under_limit(composited, DOCS_MEDIA_DIR / "presets_gallery.png")
    log(f"    Saved presets_gallery.png ({results['presets_gallery']})")

    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate docs/media showcase GIF and PNGs.")
    parser.add_argument(
        "--inspect-dir",
        type=Path,
        default=None,
        help="Optional external directory to save start/mid/end GIF frames for inspection.",
    )
    parser.add_argument(
        "--hero-out",
        type=Path,
        default=None,
        help="Optional external output path for a clean 1080p social preview banner.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    DOCS_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    server, port = start_local_server(PROJECT_ROOT)
    base_url = f"http://127.0.0.1:{port}/index.html"
    log(f"Serving workspace at {base_url}")

    launch_args = [
        "--use-gl=angle",
        "--use-angle=d3d11",
        "--force_high_performance_gpu",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--autoplay-policy=no-user-gesture-required",
    ]

    report: dict[str, Any] = {}
    try:
        with sync_playwright() as p:
            executable = str(CHROME_EXE) if CHROME_EXE.exists() else None
            browser = p.chromium.launch(headless=True, executable_path=executable, args=launch_args)
            report["preview_gif"] = generate_preview_gif(browser, base_url, args.inspect_dir)
            stills = generate_stills_and_gallery(browser, base_url, args.hero_out)
            report.update(stills)
            browser.close()
    finally:
        server.shutdown()

    log("\n=== SHOWCASE MEDIA REPORT ===")
    log(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
