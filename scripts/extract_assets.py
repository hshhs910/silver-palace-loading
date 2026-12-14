# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "opencv-python-headless>=4.10",
#   "numpy>=1.26",
#   "scipy>=1.13",
#   "pillow>=10.4",
# ]
# ///
"""Phase 2 Asset & Geometry Extractor for Silver Palace 4K Live Wallpaper.

Generates:
  1. Anti-ghosted 4K clean static plate:
     - analysis/static_plate_4k.png (visual inspection)
     - assets/static_plate_4k.webp (runtime WebP for HTTP / Lively)
     - assets/static_plate_4k.js (base64 data-URI fallback for file:// zero-CORS)
     - assets/preview_thumb.png (640x360 thumbnail for LivelyInfo.json)
  2. Exact geometry extracted from Silver_Palace_07_25.mkv & spec.json:
     - analysis/extracted_geometry.json
     - analysis/extracted_features_overlay.png
     - src/data/sceneData.js
"""

from __future__ import annotations

import base64
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage, signal


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH = PROJECT_ROOT / "Silver_Palace_07_25.mkv"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
FRAMES_KEY_DIR = ANALYSIS_DIR / "frames_key"
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "src" / "data"

W_4K = 3840
H_4K = 2160


def log(msg: str) -> None:
    print(msg, flush=True)


def load_spec() -> dict[str, Any]:
    with open(ANALYSIS_DIR / "spec.json", "r", encoding="utf-8") as f:
        return json.load(f)


def decode_4k_memmap_outer(video_path: Path, memmap_path: Path) -> tuple[np.memmap, int]:
    """Stream ~48 frames across 0.80s..16.95s at 4K RGB24 into a disk-backed memmap."""
    frame_bytes = W_4K * H_4K * 3
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        "0.80",
        "-t",
        "16.15",
        "-i",
        str(video_path),
        "-vf",
        "fps=3",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    n_written = 0
    with open(memmap_path, "wb") as fout:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            fout.write(buf)
            n_written += 1

    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0 or n_written == 0:
        raise RuntimeError(f"ffmpeg outer decode failed ({ret}, n={n_written}): {err}")

    mm = np.memmap(memmap_path, dtype=np.uint8, mode="r", shape=(n_written, H_4K, W_4K, 3))
    return mm, n_written


def decode_4k_crop_interval(
    video_path: Path,
    start_sec: float,
    dur_sec: float,
    fps_val: float,
    crop_box: tuple[int, int, int, int],
) -> np.ndarray:
    """Decode a 4K crop box across a short clean interval."""
    x1, y1, x2, y2 = crop_box
    cw, ch = x2 - x1, y2 - y1
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{dur_sec:.3f}",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps_val},crop={cw}:{ch}:{x1}:{y1}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    fb = cw * ch * 3
    cnt = len(res.stdout) // fb
    if cnt == 0:
        return np.empty((0, ch, cw, 3), dtype=np.uint8)
    return np.frombuffer(res.stdout[: cnt * fb], dtype=np.uint8).reshape((cnt, ch, cw, 3)).copy()


def build_clean_static_plate(video_path: Path, spec: dict[str, Any]) -> np.ndarray:
    """Build anti-ghosted 4K RGB static plate cleanly separating UI and dynamic layers."""
    log("[1/4] Building 4K low-percentile base plate from 0.80s..16.95s...")
    with tempfile.TemporaryDirectory() as tmpdir:
        mm_path = Path(tmpdir) / "outer_4k.bin"
        mm, n_outer = decode_4k_memmap_outer(video_path, mm_path)
        log(f"      Decoded {n_outer} 4K frames to memmap; computing chunked p12...")

        plate = np.empty((H_4K, W_4K, 3), dtype=np.uint8)
        n_strips = 12
        rows_split = np.array_split(np.arange(H_4K), n_strips)
        for r_idx in rows_split:
            y0, y1 = int(r_idx[0]), int(r_idx[-1]) + 1
            strip = np.array(mm[:, y0:y1, :, :], dtype=np.uint8)
            p12 = np.percentile(strip, 12, axis=0)
            plate[y0:y1, :, :] = np.clip(np.round(p12), 0, 255).astype(np.uint8)
        del mm

    # Clean replacement inside bottom loading zone from strictly UI-free intervals (0.85..2.45s & 16.84..16.98s)
    bx1, by1, bx2, by2 = 1220, 1660, 2620, 2160
    log("[2/4] Patching bottom_loading_overlay strictly from UI-free intervals (0.85-2.45s & 16.84-16.98s)...")
    c1 = decode_4k_crop_interval(video_path, 0.85, 1.60, 10.0, (bx1, by1, bx2, by2))
    c2 = decode_4k_crop_interval(video_path, 16.84, 0.14, 30.0, (bx1, by1, bx2, by2))
    bot_stack = np.concatenate([c1, c2], axis=0) if len(c2) > 0 else c1
    bot_p10 = np.clip(np.round(np.percentile(bot_stack, 10, axis=0)), 0, 255).astype(np.uint8)

    # Feather-blend top/left/right edges into outer plate (bottom extends cleanly to y=2160)
    bh, bw = by2 - by1, bx2 - bx1
    alpha = np.ones((bh, bw), dtype=np.float32)
    pad = 36
    alpha[:pad, :] *= np.linspace(0.0, 1.0, pad)[:, None]
    alpha[:, :pad] *= np.linspace(0.0, 1.0, pad)[None, :]
    alpha[:, -pad:] *= np.linspace(1.0, 0.0, pad)[None, :]
    alpha3 = alpha[:, :, None]
    plate_roi = plate[by1:by2, bx1:bx2].astype(np.float32)
    plate[by1:by2, bx1:bx2] = np.clip(np.round(bot_p10.astype(np.float32) * alpha3 + plate_roi * (1.0 - alpha3)), 0, 255).astype(np.uint8)

    # Suppress persistent dynamic emitters in sky/center so WebGL2 layers 3-6 never double-expose!
    log("[3/4] Suppressing persistent dynamic emitters (BH core/arch, horizon beam, vortex, sky silk)...")
    cx, cy = spec["singularity_and_accretion"]["singularity_core"]["center_px_4k"]
    slope = spec["singularity_and_accretion"]["accretion_horizon_beam"]["line_slope"]
    intercept = spec["singularity_and_accretion"]["accretion_horizon_beam"]["line_intercept_y_px_4k"]
    vx, vy = spec["upper_vortex"]["center_px_4k"]

    scale = 1.0 / 3.0
    w_s, h_s = int(W_4K * scale), int(H_4K * scale)
    plate_s = cv2.resize(plate, (w_s, h_s), interpolation=cv2.INTER_AREA)
    yy_s, xx_s = np.mgrid[0:h_s, 0:w_s]

    cx_s, cy_s = cx * scale, cy * scale
    vx_s, vy_s = vx * scale, vy * scale
    inpaint_mask = np.zeros((h_s, w_s), dtype=np.uint8)

    # A) Black hole + photon ring + upper arch + lower radial fan core zone
    dx_bh = xx_s - cx_s
    dy_bh = yy_s - cy_s
    upper_arch = (dy_bh <= 0) & (((dx_bh / 160.0) ** 2 + (dy_bh / 122.0) ** 2) < 1.0)
    lower_rim = (dy_bh > 0) & (((dx_bh / 155.0) ** 2 + (dy_bh / 135.0) ** 2) < 1.0)
    inpaint_mask[upper_arch | lower_rim] = 255

    # B) Horizontal accretion horizon beam
    y_beam_s = (slope * (xx_s / scale) + intercept) * scale
    beam_band = (np.abs(yy_s - y_beam_s) < 9.0) & (xx_s > 400 * scale) & (xx_s < 3480 * scale)
    inpaint_mask[beam_band] = 255

    # C) Upper-left spiral vortex
    vortex_disc = ((xx_s - vx_s) ** 2 + (yy_s - vy_s) ** 2) < (36.0 ** 2)
    inpaint_mask[vortex_disc] = 255

    # D) Residual bright silk ribbon cores in the upper/mid sky (y < 0.57H)
    lum_s = 0.2126 * plate_s[:, :, 0] + 0.7152 * plate_s[:, :, 1] + 0.0722 * plate_s[:, :, 2]
    sky_ribbon_core = (yy_s < 0.57 * h_s) & (lum_s > 42.0)
    sky_ribbon_core = cv2.dilate(sky_ribbon_core.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    inpaint_mask[sky_ribbon_core] = 255

    inpainted_s = cv2.inpaint(plate_s, inpaint_mask, inpaintRadius=14, flags=cv2.INPAINT_TELEA)
    # Apply heavy Gaussian smoothing on the central black hole/fan zone to eliminate TELEA shock lines
    bh_zone = upper_arch | lower_rim
    bh_zone_f = cv2.GaussianBlur(bh_zone.astype(np.float32), (0, 0), sigmaX=10.0)[:, :, None]
    inpainted_heavy = cv2.GaussianBlur(inpainted_s.astype(np.float32), (0, 0), sigmaX=28.0)
    inpainted_mild = cv2.GaussianBlur(inpainted_s.astype(np.float32), (0, 0), sigmaX=2.5)
    inpainted_smooth = inpainted_mild * (1.0 - bh_zone_f) + inpainted_heavy * bh_zone_f

    mask_alpha_s = cv2.GaussianBlur((inpaint_mask > 0).astype(np.float32), (0, 0), sigmaX=8.0)
    mask_alpha_4k = cv2.resize(mask_alpha_s, (W_4K, H_4K), interpolation=cv2.INTER_LINEAR)[:, :, None]
    inpainted_4k = cv2.resize(inpainted_smooth, (W_4K, H_4K), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    rng = np.random.default_rng(123)
    grain = rng.normal(0.0, 1.3, size=(H_4K, W_4K, 3)).astype(np.float32)
    inpainted_4k = np.clip(inpainted_4k + grain, 0.0, 255.0)

    plate_f = plate.astype(np.float32)
    plate_clean = np.clip(np.round(plate_f * (1.0 - mask_alpha_4k) + inpainted_4k * mask_alpha_4k), 0, 255).astype(np.uint8)
    return plate_clean


def rotate_image_around(img: np.ndarray, cx: float, cy: float, angle_deg: float) -> np.ndarray:
    """Rotate image around (cx, cy) by angle_deg (positive = CW in image coords)."""
    # cv2.getRotationMatrix2D uses positive = CCW in screen coords! Negate so +angle_deg = CW!
    mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    return cv2.warpAffine(img, mat, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def extract_all_geometry(spec: dict[str, Any], static_plate_rgb: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """Extract exact outer glyphs, inner dots, lower rays, and silk splines from 4K frames."""
    log("[4/4] Extracting exact glyphs, inner dots, lower rays, and silk splines from 4K frames...")

    f_early = np.array(Image.open(FRAMES_KEY_DIR / "frame_t01.66s_clean_early.png").convert("RGB"))
    f_t4 = np.array(Image.open(FRAMES_KEY_DIR / "frame_t04.00s_cycle.png").convert("RGB"))
    f_t12 = np.array(Image.open(FRAMES_KEY_DIR / "frame_t12.00s_cycle.png").convert("RGB"))
    f_late = np.array(Image.open(FRAMES_KEY_DIR / "frame_t16.97s_clean_late.png").convert("RGB"))

    ui_mask_4k = np.array(Image.open(ANALYSIS_DIR / "ui_mask.png").convert("L"))
    bot_reg = next(r for r in spec["ui_detection"]["regions"] if r["name"] == "bottom_loading_overlay")
    bx1, by1, bx2, by2 = bot_reg["bbox_4k_px"]

    cx_bh, cy_bh = spec["singularity_and_accretion"]["singularity_core"]["center_px_4k"]
    cx_ring = spec["orbital_rings"]["outer_glyph_ring"]["center_norm"][0] * W_4K
    cy_ring = spec["orbital_rings"]["outer_glyph_ring"]["center_norm"][1] * H_4K
    omega_outer = spec["orbital_rings"]["outer_glyph_ring"]["rotation"]["angular_velocity_deg_per_sec"]  # -5.9237 deg/s
    omega_inner = spec["orbital_rings"]["inner_dots_band"]["rotation"]["angular_velocity_deg_per_sec"]   # -8.8774 deg/s

    # Work at 1080p (0.5x) for crisp, fast connected-component & spline extraction
    s = 0.5
    w2, h2 = int(W_4K * s), int(H_4K * s)
    plate2 = cv2.resize(static_plate_rgb, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32)

    def to2(arr: np.ndarray) -> np.ndarray:
        return cv2.resize(arr, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32)

    frames_ref = [
        (1.658, to2(f_early), False),
        (4.000, to2(f_t4), True),
        (12.000, to2(f_t12), True),
        (16.970, to2(f_late), False),
    ]

    cx_r2, cy_r2 = cx_ring * s, cy_ring * s
    cx_b2, cy_b2 = cx_bh * s, cy_bh * s

    yy, xx = np.mgrid[0:h2, 0:w2]
    r_ring2 = np.hypot(xx - cx_r2, yy - cy_r2)
    r_bh2 = np.hypot(xx - cx_b2, yy - cy_b2)
    th_bh2 = np.rad2deg(np.arctan2(yy - cy_b2, xx - cx_b2))

    # --- 1. Outer Ring Glyphs extracted per-frame (zero cross-frame smearing!) & shifted analytically to t=0 ---
    def extract_outer_from_frame(t_val: float, f2: np.ndarray, has_bot_ui: bool) -> list[dict[str, Any]]:
        diff_rgb = np.maximum(0.0, f2 - plate2)
        diff_lum = 0.2126 * diff_rgb[:, :, 0] + 0.7152 * diff_rgb[:, :, 1] + 0.0722 * diff_rgb[:, :, 2]
        if has_bot_ui:
            diff_lum[int(by1 * s) - 6 : int(by2 * s) + 6, int(bx1 * s) - 6 : int(bx2 * s) + 6] = 0.0
        glyph_hp = np.maximum(0.0, diff_lum - 0.72 * cv2.GaussianBlur(diff_lum, (0, 0), sigmaX=16.0))
        outer_ann = (r_ring2 >= 0.292 * h2) & (r_ring2 <= 0.392 * h2)
        g_bin = ((glyph_hp > 18.0) & outer_ann).astype(np.uint8)
        g_bin = cv2.morphologyEx(g_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        n_g, g_lbl, g_stats, g_cent = cv2.connectedComponentsWithStats(g_bin, connectivity=8)

        out_list: list[dict[str, Any]] = []
        for lbl in range(1, n_g):
            x, y, w, h, area = g_stats[lbl]
            if area < 10 or area > 4800:
                continue
            gx, gy = float(g_cent[lbl][0]), float(g_cent[lbl][1])
            r_g = math.hypot(gx - cx_r2, gy - cy_r2) / h2
            th_at_t = math.degrees(math.atan2(gy - cy_r2, gx - cx_r2))
            th_t0 = ((th_at_t - omega_outer * t_val + 180.0) % 360.0) - 180.0
            comp_mask = (g_lbl == lbl).astype(np.uint8)
            pk_lum = float(np.percentile(diff_lum[g_lbl == lbl], 95))
            if pk_lum < 28.0:
                continue

            _, hier = cv2.findContours(comp_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            n_holes = 0
            if hier is not None:
                for hi in hier[0]:
                    if hi[3] >= 0:
                        n_holes += 1

            fill_ratio = float(area) / max(1.0, float(w * h))
            aspect = float(max(w, h)) / max(1.0, float(min(w, h)))
            cy_i, cx_i = int(round(gy)), int(round(gx))
            center_val = float(diff_lum[max(0, min(h2 - 1, cy_i)), max(0, min(w2 - 1, cx_i))])
            if n_holes >= 1:
                shape_type = 1 if center_val > 0.45 * pk_lum else 2
            elif aspect > 1.55:
                shape_type = 3
            elif fill_ratio < 0.56:
                shape_type = 5
            elif 0.56 <= fill_ratio <= 0.72 and w >= 10 and h >= 10:
                shape_type = 4
            else:
                shape_type = 0

            pix_vals = f2[g_lbl == lbl]
            lum_p = 0.2126 * pix_vals[:, 0] + 0.7152 * pix_vals[:, 1] + 0.0722 * pix_vals[:, 2]
            top_pix = pix_vals[lum_p >= np.percentile(lum_p, 65)]
            rgb_mean = np.clip(np.mean(top_pix, axis=0) / 255.0, 0.0, 1.0)

            rad_vis = float(np.clip(0.5 * (max(w, h) / h2) * 0.78, 0.0045, 0.028))
            out_list.append(
                {
                    "angle_t0_deg": float(th_t0),
                    "radius_norm_h": float(r_g),
                    "size_norm_h": rad_vis,
                    "aspect": float(min(2.4, aspect)),
                    "shape_type": int(shape_type),
                    "brightness": float(np.clip(pk_lum / 185.0, 0.28, 1.40)),
                    "rgb": [float(rgb_mean[0]), float(rgb_mean[1]), float(rgb_mean[2])],
                }
            )
        return out_list

    outer_glyphs = (
        extract_outer_from_frame(1.658, frames_ref[0][1], False)
        + extract_outer_from_frame(16.970, frames_ref[3][1], False)
        + extract_outer_from_frame(4.000, frames_ref[1][1], True)
    )
    outer_glyphs.sort(key=lambda g: -(g["brightness"] * (0.5 + g["size_norm_h"] * 30.0)))
    kept_outer: list[dict[str, Any]] = []
    for g in outer_glyphs:
        too_close = False
        for k in kept_outer:
            d_th = abs(((g["angle_t0_deg"] - k["angle_t0_deg"] + 180.0) % 360.0) - 180.0)
            d_r = abs(g["radius_norm_h"] - k["radius_norm_h"])
            if d_th < 2.2 and d_r < 0.016:
                too_close = True
                break
        if not too_close:
            kept_outer.append(g)
        if len(kept_outer) >= 58:
            break
    kept_outer.sort(key=lambda g: g["angle_t0_deg"])

    # --- 2. Inner Dots & Diamonds derotated to t = 0.0s ---
    # Primarily sample clean t=1.66s and t=16.97s where inner dots are crisp and UI-free
    inner_diff_max = np.zeros((h2, w2), dtype=np.float32)
    inner_rgb_at_max = np.zeros((h2, w2, 3), dtype=np.float32)
    for t_val, f2, has_bot_ui in frames_ref:
        diff_rgb = np.maximum(0.0, f2 - plate2)
        diff_lum = 0.2126 * diff_rgb[:, :, 0] + 0.7152 * diff_rgb[:, :, 1] + 0.0722 * diff_rgb[:, :, 2]
        if has_bot_ui:
            diff_lum[int(by1 * s) - 6 : int(by2 * s) + 6, int(bx1 * s) - 6 : int(bx2 * s) + 6] = 0.0
        # Suppress thin straight radial lines via morphological opening (keep compact dots > 4px)
        dots_only = cv2.morphologyEx(diff_lum, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        rot_back = -omega_inner * t_val
        d_derot = rotate_image_around(dots_only, cx_b2, cy_b2, rot_back)
        f_derot = rotate_image_around(f2, cx_b2, cy_b2, rot_back)
        better = d_derot > inner_diff_max
        inner_diff_max[better] = d_derot[better]
        inner_rgb_at_max[better] = f_derot[better]

    inner_annulus = (r_bh2 >= 0.115 * h2) & (r_bh2 <= 0.265 * h2)
    dot_bin = ((inner_diff_max > 26.0) & inner_annulus).astype(np.uint8)
    n_d, d_lbl, d_stats, d_cent = cv2.connectedComponentsWithStats(dot_bin, connectivity=8)
    inner_dots: list[dict[str, Any]] = []
    for lbl in range(1, n_d):
        x, y, w, h, area = d_stats[lbl]
        if area < 10 or area > 900:
            continue
        aspect = float(max(w, h)) / max(1.0, float(min(w, h)))
        if aspect > 2.2:
            continue  # skip residual ray fragments
        dx, dy = float(d_cent[lbl][0]), float(d_cent[lbl][1])
        r_d = math.hypot(dx - cx_b2, dy - cy_b2) / h2
        th_d = math.degrees(math.atan2(dy - cy_b2, dx - cx_b2))
        pk = float(np.percentile(inner_diff_max[d_lbl == lbl], 95))
        pix_vals = inner_rgb_at_max[d_lbl == lbl]
        rgb_mean = np.clip(np.mean(pix_vals, axis=0) / 255.0, 0.0, 1.0)
        # Alternate square/diamond vs dot based on fill ratio
        fill_r = float(area) / max(1.0, float(w * h))
        sh_type = 4 if (fill_r < 0.68 and w >= 7) else 0
        rad_d = float(np.clip(math.sqrt(area / math.pi) / h2, 0.003, 0.014))
        inner_dots.append(
            {
                "angle_t0_deg": float(th_d),
                "radius_norm_h": float(r_d),
                "size_norm_h": rad_d,
                "shape_type": int(sh_type),
                "brightness": float(np.clip(pk / 215.0, 0.25, 1.25)),
                "rgb": [float(rgb_mean[0]), float(rgb_mean[1]), float(rgb_mean[2])],
            }
        )
    inner_dots.sort(key=lambda d: -d["brightness"])
    kept_inner: list[dict[str, Any]] = []
    for d in inner_dots:
        if all(
            not (abs(((d["angle_t0_deg"] - k["angle_t0_deg"] + 180.0) % 360.0) - 180.0) < 4.5 and abs(d["radius_norm_h"] - k["radius_norm_h"]) < 0.025)
            for k in kept_inner
        ):
            kept_inner.append(d)
        if len(kept_inner) >= 60:
            break
    kept_inner.sort(key=lambda d: d["angle_t0_deg"])

    # --- 3. Lower Radial Fan Stationary Spokes (from clean t=1.66s & t=16.97s) ---
    fan_diff = 0.5 * (
        np.maximum(0.0, to2(f_early) - plate2) + np.maximum(0.0, to2(f_late) - plate2)
    )
    fan_lum = 0.2126 * fan_diff[:, :, 0] + 0.7152 * fan_diff[:, :, 1] + 0.0722 * fan_diff[:, :, 2]

    n_fan_th = 360
    fan_th = np.linspace(8.0, 172.0, n_fan_th)
    r_in_px = 0.078 * h2
    r_out_px = 0.252 * h2
    fan_rs = np.linspace(r_in_px, r_out_px, int(r_out_px - r_in_px))
    fmx = (cx_b2 + fan_rs[None, :] * np.cos(np.deg2rad(fan_th))[:, None]).astype(np.float32)
    fmy = (cy_b2 + fan_rs[None, :] * np.sin(np.deg2rad(fan_th))[:, None]).astype(np.float32)
    fan_polar = cv2.remap(fan_lum, fmx, fmy, interpolation=cv2.INTER_LINEAR)
    fan_rel = fan_polar - np.percentile(fan_polar, 25, axis=0, keepdims=True)
    ray_score = np.percentile(fan_rel, 45, axis=1)
    ray_hp = ray_score - ndimage.gaussian_filter1d(ray_score, sigma=7.0)
    ray_pks, _ = signal.find_peaks(ray_hp, prominence=2.2, distance=5)

    rng_ray = np.random.default_rng(77)
    rays_out: list[dict[str, Any]] = []
    for rp in ray_pks[:48]:
        prof = fan_polar[rp]
        last_on = 8
        gap = 0
        for ri, val in enumerate(prof):
            if val > 18.0:
                last_on = ri
                gap = 0
            else:
                gap += 1
                if gap >= 5 and ri > 8:
                    break
        r_end_h = float(fan_rs[last_on] / h2)
        bright = float(np.clip(np.percentile(prof[: max(10, last_on)], 85) / 170.0, 0.35, 1.3))
        rays_out.append(
            {
                "angle_deg": float(fan_th[rp]),
                "r_start_norm_h": float(0.074),
                "r_end_norm_h": float(np.clip(r_end_h, 0.115, 0.245)),
                "brightness": bright,
                "phase": float(rng_ray.uniform(0.0, 2.0 * math.pi)),
            }
        )

    # --- 4. Silk Ribbon Centerline Splines (snap guide curves cleanly to true ridge peaks) ---
    clean_rib_diff = np.maximum(
        np.maximum(0.0, to2(f_early) - plate2),
        np.maximum(0.0, to2(f_late) - plate2),
    )
    rib_lum = 0.2126 * clean_rib_diff[:, :, 0] + 0.7152 * clean_rib_diff[:, :, 1] + 0.0722 * clean_rib_diff[:, :, 2]
    # Mask out bright BH core and bright orbital beads before tracing continuous silk ridges
    rib_lum[r_bh2 < 0.16 * h2] = 0.0
    rib_smooth = cv2.GaussianBlur(rib_lum, (0, 0), sigmaX=11.0)

    def snap_guide_spline(anchors: list[tuple[float, float]], default_w: float, search_r_n: float = 0.045) -> list[list[float]]:
        # Interpolate 12 points along smooth piecewise guide curve, then snap each locally to rib_smooth ridge
        anc = np.array(anchors, dtype=np.float64)
        diffs = np.diff(anc, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        t_eval = np.linspace(0.0, cum[-1], 12)
        xs = np.interp(t_eval, cum, anc[:, 0])
        ys = np.interp(t_eval, cum, anc[:, 1])

        pts: list[list[float]] = []
        sr_x = int(search_r_n * w2)
        sr_y = int(search_r_n * h2)
        for i in range(12):
            cx_i = int(np.clip(round(xs[i] * w2), 0, w2 - 1))
            cy_i = int(np.clip(round(ys[i] * h2), 0, h2 - 1))
            x0, x1 = max(0, cx_i - sr_x), min(w2, cx_i + sr_x + 1)
            y0, y1 = max(0, cy_i - sr_y), min(h2, cy_i + sr_y + 1)
            patch = rib_smooth[y0:y1, x0:x1]
            pk_val = float(np.max(patch)) if patch.size else 0.0
            if pk_val > 12.0:
                py_rel, px_rel = np.unravel_index(np.argmax(patch), patch.shape)
                # Blend 60% toward measured local peak so curve stays smooth and centered on the filament
                xn = 0.45 * xs[i] + 0.55 * ((x0 + px_rel) / w2)
                yn = 0.45 * ys[i] + 0.55 * ((y0 + py_rel) / h2)
                inten = float(np.clip(pk_val / 85.0, 0.42, 1.25))
            else:
                xn, yn = float(xs[i]), float(ys[i])
                inten = 0.55
            pts.append([float(xn), float(yn), default_w, inten])

        xs_s = ndimage.gaussian_filter1d([p[0] for p in pts], sigma=0.9, mode="nearest")
        ys_s = ndimage.gaussian_filter1d([p[1] for p in pts], sigma=0.9, mode="nearest")
        for i in range(12):
            pts[i][0] = float(xs_s[i])
            pts[i][1] = float(ys_s[i])
        return pts

    splines = [
        {
            "name": "upper_left_main",
            "flow_speed_norm": spec["silk_ribbons"][0]["speed_norm_width_per_sec"],
            "pulse_period_sec": spec["silk_ribbons"][0]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.01, 0.43), (0.09, 0.36), (0.17, 0.34), (0.26, 0.40), (0.33, 0.49), (0.41, 0.54)],
                default_w=0.026,
            ),
        },
        {
            "name": "upper_left_vortex_arc",
            "flow_speed_norm": 0.032,
            "pulse_period_sec": spec["upper_vortex"]["brightness_pulse"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.04, 0.08), (0.12, 0.25), (0.19, 0.24), (0.25, 0.13), (0.35, 0.10), (0.44, 0.18)],
                default_w=0.018,
            ),
        },
        {
            "name": "lower_left_underloop",
            "flow_speed_norm": spec["silk_ribbons"][1]["speed_norm_width_per_sec"],
            "pulse_period_sec": spec["silk_ribbons"][1]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.23, 0.52), (0.31, 0.60), (0.39, 0.64), (0.47, 0.62), (0.54, 0.59)],
                default_w=0.024,
            ),
        },
        {
            "name": "bottom_right_ascending",
            "flow_speed_norm": spec["silk_ribbons"][3]["speed_norm_width_per_sec"],
            "pulse_period_sec": spec["silk_ribbons"][3]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.59, 0.99), (0.55, 0.87), (0.58, 0.74), (0.64, 0.64), (0.73, 0.57)],
                default_w=0.034,
            ),
        },
        {
            "name": "right_sweeping_main",
            "flow_speed_norm": spec["silk_ribbons"][2]["speed_norm_width_per_sec"],
            "pulse_period_sec": spec["silk_ribbons"][2]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.66, 0.58), (0.76, 0.53), (0.85, 0.45), (0.91, 0.34), (0.96, 0.16)],
                default_w=0.026,
            ),
        },
    ]
    for sp in splines:
        pts = np.array(sp["points"])
        pad_x = 0.09
        pad_y = 0.11
        sp["aabb_norm"] = [
            float(max(0.0, np.min(pts[:, 0]) - pad_x)),
            float(max(0.0, np.min(pts[:, 1]) - pad_y)),
            float(min(1.0, np.max(pts[:, 0]) + pad_x)),
            float(min(1.0, np.max(pts[:, 1]) + pad_y)),
        ]

    # Render verification overlay on top of clean t=1.66s (1080p)
    overlay = cv2.resize(f_early, (w2, h2), interpolation=cv2.INTER_AREA).copy()
    # Draw outer glyphs shifted to t=1.658s
    for g in kept_outer:
        th = math.radians(g["angle_t0_deg"] + omega_outer * 1.658)
        r_px = g["radius_norm_h"] * h2
        gx = int(round(cx_r2 + r_px * math.cos(th)))
        gy = int(round(cy_r2 + r_px * math.sin(th)))
        rad = max(3, int(round(g["size_norm_h"] * h2)))
        cv2.circle(overlay, (gx, gy), rad, (46, 213, 115), 2)
    # Draw inner dots shifted to t=1.658s
    for d in kept_inner:
        th = math.radians(d["angle_t0_deg"] + omega_inner * 1.658)
        r_px = d["radius_norm_h"] * h2
        dx = int(round(cx_b2 + r_px * math.cos(th)))
        dy = int(round(cy_b2 + r_px * math.sin(th)))
        cv2.circle(overlay, (dx, dy), 4, (112, 161, 255), 1)
    # Draw lower rays
    for r_item in rays_out:
        th = math.radians(r_item["angle_deg"])
        x0 = int(round(cx_b2 + r_item["r_start_norm_h"] * h2 * math.cos(th)))
        y0 = int(round(cy_b2 + r_item["r_start_norm_h"] * h2 * math.sin(th)))
        x1 = int(round(cx_b2 + r_item["r_end_norm_h"] * h2 * math.cos(th)))
        y1 = int(round(cy_b2 + r_item["r_end_norm_h"] * h2 * math.sin(th)))
        cv2.line(overlay, (x0, y0), (x1, y1), (255, 218, 121), 1)
    # Draw silk splines
    for sp in splines:
        pts_px = [(int(round(p[0] * w2)), int(round(p[1] * h2))) for p in sp["points"]]
        for i in range(len(pts_px) - 1):
            cv2.line(overlay, pts_px[i], pts_px[i + 1], (24, 220, 255), 2)
        for p in pts_px:
            cv2.circle(overlay, p, 4, (255, 99, 72), -1)

    geometry = {
        "spec": {
            "bh_center_norm": spec["singularity_and_accretion"]["singularity_core"]["center_norm"],
            "bh_r_core_norm_h": spec["singularity_and_accretion"]["singularity_core"]["radius_norm_height"],
            "bh_ellipticity": spec["singularity_and_accretion"]["singularity_core"]["ellipticity_ratio_min_over_max"],
            "photon_r_peak_norm_h": spec["singularity_and_accretion"]["photon_ring"]["non_horizontal_overall"]["r_peak_norm_height"],
            "upper_arch_r_outer_norm_h": spec["singularity_and_accretion"]["photon_ring"]["upper_lensing_arch"]["r_arch_outer_norm_height"],
            "beam_x_tips_norm": [
                spec["singularity_and_accretion"]["accretion_horizon_beam"]["x_left_tip_norm"],
                spec["singularity_and_accretion"]["accretion_horizon_beam"]["x_right_tip_norm"],
            ],
            "beam_tilt_deg": spec["singularity_and_accretion"]["accretion_horizon_beam"]["tilt_deg"],
            "outer_ring_center_norm": spec["orbital_rings"]["outer_glyph_ring"]["center_norm"],
            "outer_ring_r_norm_h": spec["orbital_rings"]["outer_glyph_ring"]["fitted_circle_radius_norm_height"],
            "outer_ring_omega_deg_s": omega_outer,
            "outer_ring_wave_period_sec": spec["loop_analysis"]["primary_orbital_period_sec"] or 8.0,
            "inner_dots_omega_deg_s": omega_inner,
            "inner_dots_wave_period_sec": spec["orbital_rings"]["inner_dots_band"]["brightness_wave"]["dominant_period_sec"],
            "upper_vortex_center_norm": spec["upper_vortex"]["center_norm"],
            "upper_vortex_r_norm_h": spec["upper_vortex"]["outer_radius_norm_height"],
            "upper_vortex_pulse_sec": spec["upper_vortex"]["brightness_pulse"]["dominant_period_sec"],
            "lower_fan_twinkle_hz": spec["lower_radial_fan"]["per_ray_median_freq_hz"],
            "arch_flow_deg_s": spec["accretion_dynamics"]["photon_ring_and_arch"]["azimuthal_flow"]["angular_velocity_deg_per_sec"],
            "arch_flicker_sec": spec["accretion_dynamics"]["photon_ring_and_arch"]["luminance_flicker"]["dominant_period_sec"],
        },
        "outer_glyphs": kept_outer,
        "inner_dots": kept_inner,
        "lower_rays": rays_out,
        "silk_splines": splines,
    }
    return geometry, overlay


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    spec = load_spec()

    static_plate = build_clean_static_plate(VIDEO_PATH, spec)
    Image.fromarray(static_plate).save(ANALYSIS_DIR / "static_plate_4k.png")
    webp_path = ASSETS_DIR / "static_plate_4k.webp"
    Image.fromarray(static_plate).save(webp_path, format="WEBP", quality=92, method=6)
    log(f"      Saved static_plate_4k.png & static_plate_4k.webp ({webp_path.stat().st_size / (1024*1024):.2f} MB)")

    # Base64 data URI JS wrapper so file:///index.html loads with zero CORS error
    b64_str = base64.b64encode(webp_path.read_bytes()).decode("ascii")
    js_plate = (
        "window.SilverPalace = window.SilverPalace || {};\n"
        f'window.SilverPalace.STATIC_PLATE_DATA_URL = "data:image/webp;base64,{b64_str}";\n'
    )
    (ASSETS_DIR / "static_plate_4k.js").write_text(js_plate, encoding="utf-8")

    # Save clean 640x360 preview thumbnail for LivelyInfo.json
    clean_img = Image.open(FRAMES_KEY_DIR / "frame_t01.66s_clean_early.png").convert("RGB")
    clean_img.resize((640, 360), Image.Resampling.LANCZOS).save(ASSETS_DIR / "preview_thumb.png")

    geometry, overlay = extract_all_geometry(spec, static_plate)
    Image.fromarray(overlay).save(ANALYSIS_DIR / "extracted_features_overlay.png")

    with open(ANALYSIS_DIR / "extracted_geometry.json", "w", encoding="utf-8") as f:
        json.dump(geometry, f, indent=2)

    scene_js = (
        "window.SilverPalace = window.SilverPalace || {};\n"
        f"window.SilverPalace.SCENE_DATA = {json.dumps(geometry, separators=(',', ':'))};\n"
    )
    (DATA_DIR / "sceneData.js").write_text(scene_js, encoding="utf-8")
    log(
        f"Done! Extracted outer_glyphs={len(geometry['outer_glyphs'])}, "
        f"inner_dots={len(geometry['inner_dots'])}, lower_rays={len(geometry['lower_rays'])}, "
        f"silk_splines={len(geometry['silk_splines'])}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
