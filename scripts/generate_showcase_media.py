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
  - docs/media/preview.gif         (1152x648 or 1280x720 seamless loop, 24 fps, <= 4.9 MB)
  - docs/media/presets_gallery.png (2x2 labeled grid of 4 presets, < 1.5 MB)
  - docs/media/controls_ui.png     (1920x1080 EN UI with H-key panel open, < 1.5 MB)
"""

from __future__ import annotations

import argparse
import functools
import http.server
import io
import json
import shutil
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

GIF_MAX_BYTES = 4_900_000          # <= 4.9 MB strict ceiling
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


def make_seamless_loop(
    raw_slice: list[np.ndarray],
    n_frames: int,
    blend_k: int,
    deadband: int,
    static_pin: int = 0,
    despike: bool = False,
) -> list[np.ndarray]:
    """Tail-blend raw frames into head, pin static background pixels, and suppress sub-threshold shimmer."""
    blended_frames = [f.copy() for f in raw_slice[:n_frames]]
    for k in range(blend_k):
        alpha = float(blend_k - k) / float(blend_k + 1)
        head = raw_slice[k].astype(np.float32)
        tail = raw_slice[n_frames + k].astype(np.float32)
        blended_frames[k] = np.clip(np.rint(head * (1.0 - alpha) + tail * alpha), 0, 255).astype(np.uint8)

    if static_pin > 0:
        stack = np.stack(blended_frames, axis=0)
        ptp = np.max(np.ptp(stack, axis=0), axis=2)
        static_mask = ptp <= static_pin
        base = blended_frames[0]
        for idx in range(1, len(blended_frames)):
            blended_frames[idx][static_mask] = base[static_mask]

    if deadband <= 0:
        return blended_frames

    out = [blended_frames[0]]
    prev = blended_frames[0].astype(np.int16)
    for idx in range(1, len(blended_frames)):
        cur_u8 = blended_frames[idx]
        cur = cur_u8.astype(np.int16)
        max_diff = np.max(np.abs(cur - prev), axis=2)
        keep_cur = max_diff > deadband
        if despike:
            p = np.pad(keep_cur, 1, mode="constant", constant_values=False)
            has_neigh = (
                p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
                | p[1:-1, :-2] | p[1:-1, 2:]
                | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
            )
            keep_cur &= has_neigh | (max_diff > deadband * 2)
        nxt = np.where(keep_cur[:, :, None], cur_u8, out[-1])
        out.append(nxt)
        prev = nxt.astype(np.int16)
    return out


def find_gifski() -> str | None:
    """Locate gifski CLI binary (avoiding GUI-only MSI installs)."""
    candidates: list[Path] = []
    cargo_bin = Path.home() / ".cargo" / "bin" / "gifski.exe"
    if cargo_bin.is_file():
        candidates.append(cargo_bin)
    which_hit = shutil.which("gifski")
    if which_hit:
        candidates.append(Path(which_hit))

    seen: set[str] = set()
    for cand in candidates:
        resolved = str(cand.resolve())
        if resolved in seen or "Program Files\\gifski" in resolved:
            continue
        seen.add(resolved)
        try:
            res = subprocess.run([resolved, "--version"], capture_output=True, text=True, timeout=3)
            if res.returncode == 0:
                return resolved
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def prepare_frames_for_size(raw_frames: list[np.ndarray], target_wh: tuple[int, int]) -> list[np.ndarray]:
    """Resize raw captured frames cleanly before temporal pinning/deadband stabilization."""
    w, h = target_wh
    if raw_frames and raw_frames[0].shape[1] == w and raw_frames[0].shape[0] == h:
        return raw_frames
    return [
        np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
        for f in raw_frames
    ]


def encode_gif_with_gifski(
    gifski_exe: str,
    frames_dir: Path,
    fps: int,
    out_gif: Path,
    width: int,
    height: int,
    quality: int,
    motion_quality: int,
    lossy_quality: int,
) -> tuple[int, str]:
    cmd = [
        gifski_exe,
        "--quiet",
        "--fps", str(fps),
        "--repeat", "0",
        "-W", str(width),
        "-H", str(height),
        "--quality", str(quality),
        "--motion-quality", str(motion_quality),
        "--lossy-quality", str(lossy_quality),
        "-o", str(out_gif),
        *(str(p) for p in sorted(frames_dir.glob("f*.png"))),
    ]
    subprocess.run(cmd, check=True)
    return out_gif.stat().st_size, f"gifski(q={quality},mq={motion_quality},lq={lossy_quality})"


def encode_gif_two_pass_from_dir(
    frames_dir: Path,
    fps: int,
    out_gif: Path,
    max_colors: int,
    dither: str,
) -> tuple[int, str]:
    pal_path = frames_dir / "palette.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-framerate", str(fps),
            "-i", str(frames_dir / "f%04d.png"),
            "-vf", f"palettegen=max_colors={max_colors}:stats_mode=diff",
            str(pal_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-framerate", str(fps),
            "-i", str(frames_dir / "f%04d.png"),
            "-i", str(pal_path),
            "-lavfi", f"paletteuse=dither={dither}:diff_mode=rectangle",
            "-loop", "0",
            str(out_gif),
        ],
        check=True,
    )
    return out_gif.stat().st_size, f"ffmpeg({dither})"


def generate_preview_gif(browser: Any, base_url: str, inspect_dir: Path | None) -> dict[str, Any]:
    log("[1/3] Generating docs/media/preview.gif (24 fps seamless loop, <= 4.9 MB)...")
    ctx = browser.new_context(viewport={"width": 1280, "height": 720}, device_scale_factor=1, locale="en-US")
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

    fps = 24
    n_frames_4s = 96
    blend_k = 12
    raw_frames = capture_raw_loop_frames(page, n_frames_4s, CYCLE_PERIOD_SEC / 2.0, blend_k)
    ctx.close()

    out_gif = DOCS_MEDIA_DIR / "preview.gif"
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    target_limit = 4_850_000  # stay safely <= 4.90 MB

    gifski_exe = find_gifski()
    resized_cache: dict[tuple[int, int], list[np.ndarray]] = {(1280, 720): raw_frames}

    def get_resized(wh: tuple[int, int]) -> list[np.ndarray]:
        if wh not in resized_cache:
            resized_cache[wh] = prepare_frames_for_size(raw_frames, wh)
        return resized_cache[wh]

    chosen: dict[str, Any] | None = None
    last_written_key: tuple[Any, ...] | None = None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        def write_stabilized(wh: tuple[int, int], db: int, pin: int, despike: bool) -> None:
            nonlocal last_written_key
            key = (wh, db, pin, despike)
            if last_written_key == key:
                return
            for old_png in tmp.glob("f*.png"):
                old_png.unlink()
            seq = make_seamless_loop(get_resized(wh), n_frames_4s, blend_k, db, static_pin=pin, despike=despike)
            for idx, arr in enumerate(seq):
                Image.fromarray(arr).save(tmp / f"f{idx:04d}.png", format="PNG", compress_level=1)
            last_written_key = key

        if gifski_exe:
            log(f"    Using gifski CLI: {gifski_exe}")
            gifski_specs: list[tuple[tuple[int, int], int, int, bool, int, int, int]] = [
                ((1280, 720), 6, 12, False, 80, 65, 65),
                ((1280, 720), 8, 14, True, 72, 55, 55),
                ((1280, 720), 10, 16, True, 65, 45, 45),
                ((1152, 648), 6, 12, False, 82, 68, 68),
                ((1152, 648), 8, 14, True, 74, 58, 58),
                ((1152, 648), 10, 16, True, 66, 48, 48),
                ((1152, 648), 12, 18, True, 58, 40, 40),
                ((1152, 648), 14, 22, True, 50, 32, 32),
            ]
            for wh, db, pin, despike, q, mq, lq in gifski_specs:
                write_stabilized(wh, db, pin, despike)
                sz, enc_mode = encode_gif_with_gifski(gifski_exe, tmp, fps, out_gif, wh[0], wh[1], q, mq, lq)
                log(
                    f"    gifski ({wh[0]}x{wh[1]}, 4.00s, {fps}fps, db={db}, pin={pin}, q={q}, mq={mq}, lq={lq}): "
                    f"{sz / 1_000_000.0:.2f} MB"
                )
                if sz <= target_limit:
                    chosen = {
                        "width": wh[0],
                        "height": wh[1],
                        "duration_sec": 4.0,
                        "fps": fps,
                        "frames": n_frames_4s,
                        "deadband": db,
                        "static_pin": pin,
                        "encoder": enc_mode,
                        "bytes": sz,
                    }
                    break

        if chosen is None:
            ffmpeg_specs: list[tuple[tuple[int, int], int, int, bool, int, str]] = [
                ((1152, 648), 12, 18, True, 192, "bayer:bayer_scale=3"),
                ((1152, 648), 14, 22, True, 160, "bayer:bayer_scale=5"),
                ((1152, 648), 16, 24, True, 192, "none"),
                ((1152, 648), 18, 28, True, 160, "none"),
                ((1152, 648), 22, 32, True, 128, "none"),
            ]
            for wh, db, pin, despike, max_colors, dither in ffmpeg_specs:
                write_stabilized(wh, db, pin, despike)
                sz, enc_mode = encode_gif_two_pass_from_dir(tmp, fps, out_gif, max_colors, dither)
                log(
                    f"    2-pass GIF ({wh[0]}x{wh[1]}, 4.00s, {fps}fps, db={db}, pin={pin}, colors={max_colors}, {dither}): "
                    f"{sz / 1_000_000.0:.2f} MB"
                )
                if sz <= target_limit:
                    chosen = {
                        "width": wh[0],
                        "height": wh[1],
                        "duration_sec": 4.0,
                        "fps": fps,
                        "frames": n_frames_4s,
                        "deadband": db,
                        "static_pin": pin,
                        "max_colors": max_colors,
                        "dither": dither,
                        "encoder": enc_mode,
                        "bytes": sz,
                    }
                    break

    if chosen is None and out_gif.exists() and out_gif.stat().st_size <= GIF_MAX_BYTES:
        chosen = {
            "width": 1152,
            "height": 648,
            "duration_sec": 4.0,
            "fps": fps,
            "frames": n_frames_4s,
            "encoder": "fallback",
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


def generate_stills_and_gallery(browser: Any, base_url: str) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1. Controls UI (1920x1080 EN UI with H-key panel open at 4K render target)
    log("[2/3] Generating docs/media/controls_ui.png (1920x1080 EN UI with H-key panel)...")
    ctx1080 = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1, locale="en-US")
    page1080 = ctx1080.new_page()
    page1080.goto(f"{base_url}?lang=en", wait_until="load")
    page1080.wait_for_function(READINESS_JS, timeout=30000)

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
            stills = generate_stills_and_gallery(browser, base_url)
            report.update(stills)
            browser.close()
    finally:
        server.shutdown()

    log("\n=== SHOWCASE MEDIA REPORT ===")
    log(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
