# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "opencv-python-headless>=4.10",
#   "numpy>=1.26",
#   "scipy>=1.13",
#   "pillow>=10.4",
# ]
# ///
"""Stream A V3 Forensic Asset Extractor for Silver Palace 4K Live Wallpaper.

Extracts all 7 V3 asset bundles & metadata from Silver_Palace_07_25.mkv,
static_plate_4k.png, spec.json, ui_mask.png, and clean 4K anchor frames:
  1. assets/ribbon_flow_4k.png (1920x1080 RGBA, A=255 everywhere) + .js
  2. assets/ribbon_pigment_4k.webp (3840x2160 RGB WebP q=90) + .js
  3. assets/impasto_brush_atlas.webp (1024x1024 RGB WebP q=92) + .js
  4. lensingContour360 + horizon_profile (128) + assets/arch_polar_tex.webp + .js
  5. assets/glyph_atlas.png (2048x1024 straight RGBA) + .js + outer_glyphs + vortex_sprite
  6. src/data/sceneData.js (preserving spec & silk_splines, adding V3 fields)
  7. analysis/v3_forensics_overlay.png
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import subprocess
import sys
import time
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
W2 = 1920
H2 = 1080
V_MAX_UV_PER_SEC = 0.085
OMEGA_OUTER_MEASURED = -5.975
CYCLE_PERIOD_SEC = 8.033333
ANCHOR_T_SEC = 1.658


def log(msg: str) -> None:
    print(msg, flush=True)


def rgb_lum(arr: np.ndarray) -> np.ndarray:
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def smoothstep(edge0: float | np.ndarray, edge1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / np.maximum(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def wrap_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def unpremultiply_linear_srgb(
    fg_u8: np.ndarray,
    bg_u8: np.ndarray,
    alpha: np.ndarray,
    min_a: float = 0.20,
) -> np.ndarray:
    """Recover straight foreground sRGB in linear light for exact HDR premultiplied compositing."""
    fg_lin = np.power(np.clip(fg_u8.astype(np.float32) / 255.0, 0.0, 1.0), 2.2)
    bg_lin = np.power(np.clip(bg_u8.astype(np.float32) / 255.0, 0.0, 1.0), 2.2)
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)[:, :, None]
    denom = np.maximum(float(min_a), a)
    pure_lin = np.clip((fg_lin - bg_lin * (1.0 - a)) / denom, 0.0, 1.0)
    return np.clip(np.round(np.power(pure_lin, 1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)


def bleed_rgb_into_transparent(rgb_u8: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Diffuse nearby opaque RGB colors into transparent pixels to prevent bilinear/WebP dark halos."""
    rgb_f = rgb_u8.astype(np.float32)
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    src_w = (a > 0.06).astype(np.float32)

    w1 = cv2.GaussianBlur(src_w, (0, 0), sigmaX=3.5)
    c1 = cv2.GaussianBlur(rgb_f * src_w[:, :, None], (0, 0), sigmaX=3.5) / np.maximum(w1[:, :, None], 1e-4)

    w2 = cv2.GaussianBlur(src_w, (0, 0), sigmaX=14.0)
    c2 = cv2.GaussianBlur(rgb_f * src_w[:, :, None], (0, 0), sigmaX=14.0) / np.maximum(w2[:, :, None], 1e-4)

    use_c2 = np.clip(1.0 - w1 * 3.0, 0.0, 1.0)[:, :, None]
    filled = c1 * (1.0 - use_c2) + c2 * use_c2
    keep = smoothstep(0.01, 0.07, a)[:, :, None]
    out = rgb_f * keep + filled * (1.0 - keep)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def decode_window_2k(start_sec: float, duration_sec: float, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Decode video segment at 1920x1080 RGB uint8."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(VIDEO_PATH),
        "-vf",
        f"fps={fps},scale={W2}:{H2}:flags=lanczos",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    fb = W2 * H2 * 3
    cnt = len(res.stdout) // fb
    if cnt == 0:
        raise RuntimeError(f"Decoded 0 frames for {start_sec}..{start_sec + duration_sec}")
    arr = np.frombuffer(res.stdout[: cnt * fb], dtype=np.uint8).reshape((cnt, H2, W2, 3)).copy()
    times = start_sec + (np.arange(cnt, dtype=np.float64) + 0.5) / fps
    return arr, times


def read_frame_4k(time_sec: float) -> np.ndarray:
    """Decode a single 3840x2160 RGB uint8 frame at time_sec."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{time_sec:.4f}",
        "-i",
        str(VIDEO_PATH),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    expected = W_4K * H_4K * 3
    if len(res.stdout) != expected:
        raise RuntimeError(f"Failed reading 4K frame at {time_sec}s: got {len(res.stdout)} bytes")
    return np.frombuffer(res.stdout, dtype=np.uint8).reshape((H_4K, W_4K, 3)).copy()


def build_ui_masks(spec: dict[str, Any], ui_mask_4k: np.ndarray) -> dict[str, Any]:
    """Build strict 2K & 4K UI exclusion masks from ui_mask.png and spec.json."""
    ui_2k = (ui_mask_4k[0::2, 0::2] | ui_mask_4k[0::2, 1::2] | ui_mask_4k[1::2, 0::2] | ui_mask_4k[1::2, 1::2]) > 0
    ker2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    bot_mask_2k = np.zeros((H2, W2), dtype=bool)
    right_mask_2k = np.zeros((H2, W2), dtype=bool)
    bot_box_2k = (0, 0, 0, 0)
    right_intervals: list[tuple[float, float]] = [(0.0, 0.85)]

    for reg in spec["ui_detection"]["regions"]:
        x1, y1, x2, y2 = reg["bbox_4k_px"]
        bx0 = max(0, int(math.floor(x1 * 0.5)) - 6)
        by0 = max(0, int(math.floor(y1 * 0.5)) - 6)
        bx1 = min(W2, int(math.ceil(x2 * 0.5)) + 6)
        by1 = min(H2, int(math.ceil(y2 * 0.5)) + 6)
        if reg["name"] == "bottom_loading_overlay":
            bot_mask_2k[by0:by1, bx0:bx1] = True
            bot_mask_2k |= cv2.dilate((ui_2k & (np.arange(H2)[:, None] > int(0.70 * H2))).astype(np.uint8), ker2) > 0
            bot_box_2k = (bx0, by0, bx1, by1)
        else:
            right_mask_2k[by0:by1, bx0:bx1] = True
            for iv in reg.get("active_intervals_sec", []):
                right_intervals.append((float(iv["start_sec"]) - 0.25, float(iv["end_sec"]) + 0.25))

    right_mask_2k |= (cv2.dilate(ui_2k.astype(np.uint8), ker2) > 0) & (~bot_mask_2k)
    return {
        "bot_mask_2k": bot_mask_2k,
        "bot_box_2k": bot_box_2k,
        "right_mask_2k": right_mask_2k,
        "right_intervals": right_intervals,
        "bot_interval": (2.55, 16.80),
    }


def frame_valid_mask_2k(t_sec: float, ui_info: dict[str, Any]) -> np.ndarray:
    """Return boolean mask (H2, W2) of pixels guaranteed free of UI at timestamp t_sec."""
    valid = np.ones((H2, W2), dtype=bool)
    b0, b1 = ui_info["bot_interval"]
    if b0 <= t_sec <= b1:
        valid &= ~ui_info["bot_mask_2k"]
    for s0, s1 in ui_info["right_intervals"]:
        if s0 <= t_sec <= s1:
            valid &= ~ui_info["right_mask_2k"]
            break
    return valid


def fast_spot_inpaint_2k(
    frame_u8: np.ndarray,
    p2: np.ndarray,
    ring_zone: np.ndarray,
    ray_mask_2k: np.ndarray,
) -> np.ndarray:
    """Inpaint compact rotating glyphs/dots (by area/aspect) and thin radial fan spokes per-frame inside ring ROI."""
    x0, x1 = int(0.24 * W2), int(0.77 * W2)
    y0, y1 = int(0.06 * H2), int(0.94 * H2)
    out_full = frame_u8.copy()
    ff = frame_u8[y0:y1, x0:x1].astype(np.float32)
    p_sub = p2[y0:y1, x0:x1]
    rz_sub = ring_zone[y0:y1, x0:x1]
    rm_sub = ray_mask_2k[y0:y1, x0:x1]

    df = np.max(np.maximum(0.0, ff - p_sub), axis=2)
    bg = cv2.GaussianBlur(df, (0, 0), sigmaX=7.5)
    hp = np.maximum(0.0, df - bg)
    cand = ((hp > 11.5) & rz_sub).astype(np.uint8)
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    spot_mask = np.zeros_like(cand)
    for l in range(1, n_cc):
        _, _, w, h, area = st[l]
        asp = max(w, h) / max(1, min(w, h))
        if 3 <= area <= 2600 and asp <= 3.2:
            spot_mask[lbl == l] = 255
    spot_mask = cv2.dilate(spot_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    full_mask = np.maximum(spot_mask, rm_sub)

    m_f = cv2.GaussianBlur((full_mask > 0).astype(np.float32), (0, 0), sigmaX=1.2)
    keep = np.clip(1.0 - (full_mask > 0).astype(np.float32), 0.0, 1.0)
    w_fill = cv2.GaussianBlur(keep, (0, 0), sigmaX=5.5)
    rgb_fill = cv2.GaussianBlur(ff * keep[:, :, None], (0, 0), sigmaX=5.5) / np.maximum(w_fill[:, :, None], 1e-4)
    w_wide = cv2.GaussianBlur(keep, (0, 0), sigmaX=14.0)
    rgb_wide = cv2.GaussianBlur(ff * keep[:, :, None], (0, 0), sigmaX=14.0) / np.maximum(w_wide[:, :, None], 1e-4)
    alpha_wide = np.clip(1.0 - w_fill * 2.5, 0.0, 1.0)[:, :, None]
    fill_comb = rgb_fill * (1.0 - alpha_wide) + rgb_wide * alpha_wide

    out_sub = ff * (1.0 - m_f[:, :, None]) + fill_comb * m_f[:, :, None]
    out_full[y0:y1, x0:x1] = np.clip(np.round(out_sub), 0, 255).astype(np.uint8)
    return out_full


def extract_lensing_contour_360(
    e4: np.ndarray,
    f969_4k: np.ndarray,
    l4: np.ndarray,
    p4: np.ndarray,
    cx_bh: float,
    cy_bh: float,
    slope: float,
    intercept_4k: float,
) -> tuple[list[list[float]], list[list[float]], np.ndarray]:
    """Extract 360-angle [r_core, r_peak, r_mid, r_outer] at 4K + legacy 64-angle arch_profile."""
    diff_e = rgb_lum(np.maximum(0.0, e4 - p4))
    diff_9 = rgb_lum(np.maximum(0.0, f969_4k - p4))
    diff_l = rgb_lum(np.maximum(0.0, l4 - p4))
    diff_arch = 0.45 * diff_e + 0.30 * diff_9 + 0.25 * diff_l
    lum_clean = 0.45 * rgb_lum(e4) + 0.30 * rgb_lum(f969_4k) + 0.25 * rgb_lum(l4)

    # Suppress razor outer horizontal beam ONLY beyond |dx| > 0.25H so cat-eye flare shoulders remain intact
    arch_sup = diff_arch.copy()
    lum_sup = lum_clean.copy()
    y_beam = slope * np.arange(W_4K, dtype=np.float32) + intercept_4k
    for px in range(W_4K):
        if abs(px - cx_bh) > 0.25 * H_4K:
            yb = int(round(float(y_beam[px])))
            yt, yb2 = max(0, yb - 14), min(H_4K - 1, yb + 14)
            sh_d = 0.5 * (diff_arch[yt, px] + diff_arch[yb2, px])
            sh_l = 0.5 * (lum_clean[yt, px] + lum_clean[yb2, px])
            y0, y1 = max(0, yb - 10), min(H_4K, yb + 11)
            arch_sup[y0:y1, px] = np.minimum(arch_sup[y0:y1, px], sh_d)
            lum_sup[y0:y1, px] = np.minimum(lum_sup[y0:y1, px], sh_l)

    thetas_360 = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    rs_grid = np.linspace(0.0, 0.31 * H_4K, 620)
    rc_arr = np.empty(360, dtype=np.float64)
    rp_arr = np.empty(360, dtype=np.float64)
    rm_arr = np.empty(360, dtype=np.float64)
    ro_arr = np.empty(360, dtype=np.float64)
    bw_arr = np.empty(360, dtype=np.float64)

    for idx, th in enumerate(thetas_360):
        xs_r = np.clip(np.round(cx_bh + rs_grid * math.cos(th)).astype(int), 0, W_4K - 1)
        ys_r = np.clip(np.round(cy_bh + rs_grid * math.sin(th)).astype(int), 0, H_4K - 1)
        pd = ndimage.gaussian_filter1d(arch_sup[ys_r, xs_r], sigma=2.4)
        pc = ndimage.gaussian_filter1d(lum_sup[ys_r, xs_r], sigma=2.0)

        i0 = int(np.searchsorted(rs_grid, 0.055 * H_4K))
        i1 = int(np.searchsorted(rs_grid, 0.088 * H_4K))
        pk_i = i0 + int(np.argmax(pd[i0:i1]))
        rp = float(rs_grid[pk_i] / H_4K)
        pk_val = float(pd[pk_i])

        core_thr = min(82.0, 0.44 * float(pc[pk_i]))
        below_c = np.where(pc[:pk_i] < core_thr)[0]
        rc = float(rs_grid[below_c[-1]] / H_4K) if len(below_c) else 0.055

        sin_th = math.sin(th)
        after = pd[pk_i:]
        mid_thr = max(44.0, 0.36 * pk_val)
        below_m = np.where(after < mid_thr)[0]
        rm = float(rs_grid[pk_i + below_m[0]] / H_4K) if len(below_m) else float(rs_grid[-1] / H_4K)

        if sin_th > 0.25:
            out_thr = max(46.0, 0.26 * pk_val)
        elif abs(sin_th) < 0.30:
            out_thr = max(17.5, 0.092 * pk_val)
        else:
            out_thr = max(19.5, 0.105 * pk_val)
        below_o = np.where(after < out_thr)[0]
        ro = float(rs_grid[pk_i + below_o[0]] / H_4K) if len(below_o) else float(rs_grid[-1] / H_4K)
        if sin_th > 0.25:
            ro = min(ro, 0.095)

        rc = float(np.clip(rc, 0.048, 0.064))
        rp = float(np.clip(rp, rc + 0.005, 0.085))
        rm = float(np.clip(rm, rp + 0.005, 0.165))
        ro = float(np.clip(ro, rm + 0.004, 0.275))

        rc_arr[idx] = rc
        rp_arr[idx] = rp
        rm_arr[idx] = rm
        ro_arr[idx] = ro
        bw_arr[idx] = float(np.clip(pk_val / 225.0, 0.25, 1.35))

    # Periodic gentle smoothing (no analytic oval blending)
    rc_s = ndimage.gaussian_filter1d(rc_arr, sigma=1.5, mode="wrap")
    rp_s = ndimage.gaussian_filter1d(rp_arr, sigma=1.5, mode="wrap")
    rm_s = ndimage.gaussian_filter1d(rm_arr, sigma=1.5, mode="wrap")
    ro_s = ndimage.gaussian_filter1d(ro_arr, sigma=1.5, mode="wrap")

    contour360: list[list[float]] = []
    for i in range(360):
        c_v = float(rc_s[i])
        p_v = float(max(c_v + 0.005, rp_s[i]))
        m_v = float(max(p_v + 0.005, rm_s[i]))
        o_v = float(max(m_v + 0.004, ro_s[i]))
        contour360.append([c_v, p_v, m_v, o_v])

    # Backward-compatible 64-angle arch_profile
    arch_profile: list[list[float]] = []
    for k in range(64):
        idx360 = int(round(k * 360.0 / 64.0)) % 360
        c_v, p_v, _, o_v = contour360[idx360]
        arch_profile.append([c_v, p_v, o_v, float(bw_arr[idx360])])

    return contour360, arch_profile, np.array([c[3] for c in contour360], dtype=np.float32)


def build_arch_polar_tex(
    e4: np.ndarray,
    contour360: list[list[float]],
    cx_bh: float,
    cy_bh: float,
    outer_pad_h: float = 0.008,
) -> np.ndarray:
    """Sample crisp 2048x384 RGB polar texture from 4K t=1.658s spanning r=0 (BH core swirls) to r_outer+pad."""
    w_pol, h_pol = 2048, 384
    c_arr = np.array(contour360, dtype=np.float32)
    thetas = np.linspace(-math.pi, math.pi, w_pol, endpoint=False)
    th_idx = (thetas + math.pi) / (2.0 * math.pi) * 360.0
    i0 = np.floor(th_idx).astype(int) % 360
    i1 = (i0 + 1) % 360
    fr = (th_idx - np.floor(th_idx)).astype(np.float32)

    r_outer = (c_arr[i0, 3] * (1.0 - fr) + c_arr[i1, 3] * fr + outer_pad_h) * H_4K
    v_grid = np.linspace(0.0, 1.0, h_pol, dtype=np.float32)[:, None]

    r_sample = v_grid * r_outer[None, :]
    map_x = (cx_bh + r_sample * np.cos(thetas)[None, :]).astype(np.float32)
    map_y = (cy_bh + r_sample * np.sin(thetas)[None, :]).astype(np.float32)

    pol_e = cv2.remap(e4, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return np.clip(np.round(pol_e), 0, 255).astype(np.uint8)


def get_glyph_4k_circle(g: dict[str, Any], cx_ring_4k: float, cy_ring_4k: float) -> tuple[float, float, float]:
    """Return 4K center (gx, gy) and radius in px for an outer_glyph record (raw or cleaned)."""
    if "_cx4" in g and "_cy4" in g:
        return float(g["_cx4"]), float(g["_cy4"]), float(g.get("_rad4", 20.0))
    ang_g = math.radians(g["angle_t1658_deg"])
    rg = g["radius_norm_h"] * H_4K
    gx = cx_ring_4k + rg * math.cos(ang_g)
    gy = cy_ring_4k + rg * math.sin(ang_g)
    rad = float(g.get("size_norm_h", 0.012)) * H_4K
    return gx, gy, rad


def build_horizon_beam_4k(
    e4: np.ndarray,
    f_085_4k: np.ndarray,
    f_248_4k: np.ndarray,
    p4: np.ndarray,
    contour360: list[list[float]],
    outer_glyphs: list[dict[str, Any]],
    cx_bh_4k: float,
    cy_bh_4k: float,
    cx_ring_4k: float,
    cy_ring_4k: float,
    slope: float,
    intercept_4k: float,
    half_h: float = 0.022,
) -> np.ndarray:
    """Build 2048x128 RGBA strip of the painted horizon beam anchored at t=1.658s with glyph donor cleanup."""
    w_s, h_s = 2048, 128
    xs_n = np.linspace(0.08, 0.94, w_s, dtype=np.float32)
    vs_dy = np.linspace(-half_h * H_4K, half_h * H_4K, h_s, dtype=np.float32)
    map_x = np.broadcast_to((xs_n * W_4K)[None, :], (h_s, w_s)).astype(np.float32)
    y_spine = slope * map_x + intercept_4k
    map_y = (y_spine + vs_dy[:, None]).astype(np.float32)

    st_e = cv2.remap(e4.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    st_p = cv2.remap(p4.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    st_085 = cv2.remap(f_085_4k.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    st_248 = cv2.remap(f_248_4k.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    # Swap clean donor pixels where rotating outer_glyphs sit on the beam at t=1.658s
    if outer_glyphs:
        near_e = np.zeros((h_s, w_s), dtype=bool)
        near_085 = np.zeros((h_s, w_s), dtype=bool)
        near_248 = np.zeros((h_s, w_s), dtype=bool)
        dt085 = math.radians(OMEGA_OUTER_MEASURED * (0.850 - ANCHOR_T_SEC))
        dt248 = math.radians(OMEGA_OUTER_MEASURED * (2.483 - ANCHOR_T_SEC))
        for g in outer_glyphs:
            gx, gy, rad_raw = get_glyph_4k_circle(g, cx_ring_4k, cy_ring_4k)
            rad = max(22.0, rad_raw + 10.0)
            if abs(gy - (slope * gx + intercept_4k)) > rad + half_h * H_4K + 16.0:
                continue
            dx0, dy0 = gx - cx_ring_4k, gy - cy_ring_4k
            gx085 = cx_ring_4k + dx0 * math.cos(dt085) - dy0 * math.sin(dt085)
            gy085 = cy_ring_4k + dx0 * math.sin(dt085) + dy0 * math.cos(dt085)
            gx248 = cx_ring_4k + dx0 * math.cos(dt248) - dy0 * math.sin(dt248)
            gy248 = cy_ring_4k + dx0 * math.sin(dt248) + dy0 * math.cos(dt248)
            near_e |= ((map_x - gx) ** 2 + (map_y - gy) ** 2) <= rad * rad
            near_085 |= ((map_x - gx085) ** 2 + (map_y - gy085) ** 2) <= (rad + 4.0) ** 2
            near_248 |= ((map_x - gx248) ** 2 + (map_y - gy248) ** 2) <= (rad + 4.0) ** 2
        swap_248 = near_e & (~near_248)
        swap_085 = near_e & (~swap_248) & (~near_085)
        st_e[swap_248] = st_248[swap_248]
        st_e[swap_085] = st_085[swap_085]

    dx_bh = map_x - cx_bh_4k
    dy_bh = map_y - cy_bh_4k
    r_bh = np.hypot(dx_bh, dy_bh)
    th_bh = np.arctan2(dy_bh, dx_bh)
    c_arr = np.array(contour360, dtype=np.float32)
    th_idx = np.mod(np.round((th_bh + math.pi) / (2.0 * math.pi) * 360.0).astype(int), 360)
    r_core_px = c_arr[th_idx, 0] * H_4K

    d_rgb = np.maximum(0.0, st_e - st_p)
    d_mag = np.maximum(rgb_lum(d_rgb), 0.78 * np.max(d_rgb, axis=2))
    v_env = (1.0 - smoothstep(0.0085 * H_4K, 0.0215 * H_4K, np.abs(vs_dy)))[:, None]
    core_gate = smoothstep(r_core_px - 0.002 * H_4K, r_core_px + 0.005 * H_4K, r_bh)
    x_gate = (smoothstep(0.082, 0.115, xs_n) * (1.0 - smoothstep(0.914, 0.938, xs_n)))[None, :]
    a_strip = smoothstep(7.0, 32.0, d_mag) * v_env * core_gate * x_gate

    rgb_pure = unpremultiply_linear_srgb(
        np.clip(np.round(st_e), 0, 255).astype(np.uint8),
        np.clip(np.round(st_p), 0, 255).astype(np.uint8),
        a_strip,
        min_a=0.20,
    )
    rgb_bleed = bleed_rgb_into_transparent(rgb_pure, a_strip)
    a_u8 = np.clip(np.round(a_strip * 255.0), 0, 255).astype(np.uint8)
    return np.dstack([rgb_bleed, a_u8])


def build_lower_fan_4k(
    e4: np.ndarray,
    p4: np.ndarray,
    frames_early_2k: np.ndarray,
    times_early: np.ndarray,
    contour360: list[list[float]],
    cx_bh_4k: float,
    cy_bh_4k: float,
    slope: float,
    intercept_4k: float,
    omega_fan_deg_s: float = -9.25,
    b_u8_2k: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 1024x1024 RGBA seamlessly wrapped rotating wheel for lower radial fan spokes (omega=-9.25 deg/s)."""
    n_th, n_r = 1440, 256
    r_min_px = 0.056 * H_4K
    r_max_px = 512.0  # matches 1024x1024 half_px -> 0.237037H
    thetas = np.linspace(-math.pi, math.pi, n_th, endpoint=False).astype(np.float32)
    rs = np.linspace(r_min_px, r_max_px, n_r, dtype=np.float32)

    mx4 = (cx_bh_4k + rs[:, None] * np.cos(thetas)[None, :]).astype(np.float32)
    my4 = (cy_bh_4k + rs[:, None] * np.sin(thetas)[None, :]).astype(np.float32)
    pol_e4 = cv2.remap(e4.astype(np.float32), mx4, my4, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    pol_p4 = cv2.remap(p4.astype(np.float32), mx4, my4, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    pol_diff4 = np.maximum(0.0, pol_e4 - pol_p4)
    pol_lum4 = rgb_lum(pol_diff4)
    az_bg4 = ndimage.percentile_filter(pol_lum4, percentile=25, size=(1, 29), mode="wrap")
    spoke_hp4 = np.maximum(0.0, pol_lum4 - az_bg4)

    # Confirm -9.25 deg/s rotation alignment across clean early frames
    p2 = cv2.resize(p4, (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32)
    mx2 = (mx4 * 0.5).astype(np.float32)
    my2 = (my4 * 0.5).astype(np.float32)
    sel_idx = np.where((times_early >= 1.10) & (times_early <= 2.20))[0]
    if len(sel_idx) >= 5:
        pick = sel_idx[np.linspace(0, len(sel_idx) - 1, min(7, len(sel_idx)), dtype=int)]
    else:
        pick = np.linspace(0, len(frames_early_2k) - 1, min(7, len(frames_early_2k)), dtype=int)

    dth_deg_bin = 360.0 / float(n_th)
    derot_stack = []
    # Sanity sign check on lower fan sector (th_deg in [25..155])
    lower_cols = (np.degrees(thetas) >= 25.0) & (np.degrees(thetas) <= 155.0)
    spoke_hp2 = cv2.GaussianBlur(spoke_hp4, (0, 0), sigmaX=0.8)
    for fi in pick:
        t_val = float(times_early[fi])
        d_f2 = rgb_lum(np.maximum(0.0, frames_early_2k[fi].astype(np.float32) - p2))
        pol_f = cv2.remap(d_f2, mx2, my2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        shift_bins = int(round(omega_fan_deg_s * (ANCHOR_T_SEC - t_val) / dth_deg_bin))
        pol_rot = np.roll(pol_f, shift_bins, axis=1)
        derot_stack.append(pol_rot)
        if abs(t_val - ANCHOR_T_SEC) > 0.38:
            pol_opp = np.roll(pol_f, -shift_bins, axis=1)
            c_ok = float(np.corrcoef(spoke_hp2[:, lower_cols].ravel(), pol_rot[:, lower_cols].ravel())[0, 1])
            c_bad = float(np.corrcoef(spoke_hp2[:, lower_cols].ravel(), pol_opp[:, lower_cols].ravel())[0, 1])
            assert c_ok > c_bad, f"Fan rotation sign check failed at t={t_val:.2f}: c_ok={c_ok:.3f} <= c_bad={c_bad:.3f}"

    med_rot9 = np.median(np.stack(derot_stack, axis=0), axis=0)
    med_hp9 = np.maximum(0.0, med_rot9 - ndimage.percentile_filter(med_rot9, percentile=25, size=(1, 29), mode="wrap"))

    spoke_sig = np.where((spoke_hp4 > 6.5) & (med_hp9 > 3.5), 0.58 * spoke_hp4 + 0.42 * med_hp9, 0.0)
    spoke_sig = cv2.GaussianBlur(spoke_sig, (3, 3), 0.55)

    # Enforce radial spoke continuity (+ attached star tips up to 16 radial bins beyond shaft end)
    # so isolated round dots and diagonal oil ribbons are cleanly excluded
    rad_med4 = ndimage.median_filter(spoke_sig, size=(21, 1))
    shaft_bin = (rad_med4 > 6.0).astype(np.float32)
    has_inward_shaft = np.zeros_like(rad_med4)
    for off in range(0, 17, 2):
        if off == 0:
            has_inward_shaft = np.maximum(has_inward_shaft, shaft_bin)
        else:
            has_inward_shaft[off:] = np.maximum(has_inward_shaft[off:], shaft_bin[:-off])
    has_inward_shaft = smoothstep(0.15, 0.65, cv2.GaussianBlur(has_inward_shaft, (5, 5), sigmaX=1.1))
    spoke_sig *= has_inward_shaft
    if b_u8_2k is not None:
        b_pol = cv2.remap(b_u8_2k.astype(np.float32) / 255.0, mx2, my2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        not_strong_shaft = 1.0 - smoothstep(10.0, 22.0, rad_med4)
        rib_suppr = 1.0 - smoothstep(0.20, 0.38, b_pol) * not_strong_shaft
        spoke_sig *= rib_suppr

    c_arr = np.array(contour360, dtype=np.float32)
    th_idx = np.mod(np.round((thetas + math.pi) / (2.0 * math.pi) * 360.0).astype(int), 360)
    r_core_px = c_arr[th_idx, 0][None, :] * H_4K

    th_deg = np.degrees(thetas)[None, :]
    ang_env = smoothstep(4.0, 14.0, th_deg) * (1.0 - smoothstep(166.0, 176.0, th_deg))
    r_env = smoothstep(r_core_px + 0.001 * H_4K, r_core_px + 0.007 * H_4K, rs[:, None]) * (
        1.0 - smoothstep(0.220 * H_4K, 0.233 * H_4K, rs[:, None])
    )
    beam_excl = smoothstep(0.008 * H_4K, 0.014 * H_4K, np.abs(my4 - (slope * mx4 + intercept_4k)))

    a_lower_pol = smoothstep(7.5, 36.0, spoke_sig) * ang_env * r_env * beam_excl
    rgb_lower_pol = unpremultiply_linear_srgb(
        np.clip(np.round(pol_e4), 0, 255).astype(np.uint8),
        np.clip(np.round(pol_p4), 0, 255).astype(np.uint8),
        a_lower_pol,
        min_a=0.22,
    )

    # Save a Cartesian lower-hemisphere-only alpha mask for build_inner_orbit_4k before copying upper half
    sz = 1024
    half = sz // 2
    yy_c, xx_c = np.mgrid[0:sz, 0:sz].astype(np.float32) - float(half)
    r_cart = np.hypot(xx_c, yy_c)
    th_cart = np.arctan2(yy_c, xx_c)
    u_cart = ((th_cart + math.pi) / (2.0 * math.pi) * n_th).astype(np.float32)
    v_cart = ((r_cart - r_min_px) / max(1.0, r_max_px - r_min_px) * (n_r - 1)).astype(np.float32)

    a_lower_pad = np.hstack([a_lower_pol, a_lower_pol[:, :1]])
    a_fan_lower_1024 = cv2.remap(a_lower_pad, u_cart, v_cart, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    a_fan_lower_1024[(r_cart < r_min_px) | (r_cart > r_max_px)] = 0.0

    # Seamless 360-deg wrap: copy [720..1439] (0..180 deg) onto [0..719] (-180..0 deg)
    a_wrap_pol = a_lower_pol.copy()
    rgb_wrap_pol = rgb_lower_pol.copy()
    a_wrap_pol[:, :720] = a_lower_pol[:, 720:]
    rgb_wrap_pol[:, :720] = rgb_lower_pol[:, 720:]

    a_wrap_pad = np.hstack([a_wrap_pol, a_wrap_pol[:, :1]])
    rgb_wrap_pad = np.hstack([rgb_wrap_pol.astype(np.float32), rgb_wrap_pol[:, :1].astype(np.float32)])
    a_cart = cv2.remap(a_wrap_pad, u_cart, v_cart, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    rgb_cart = cv2.remap(rgb_wrap_pad, u_cart, v_cart, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    valid_r = (r_cart >= r_min_px) & (r_cart <= r_max_px)
    a_cart = np.where(valid_r, np.clip(a_cart, 0.0, 1.0), 0.0)
    rgb_cart_u8 = bleed_rgb_into_transparent(np.clip(np.round(rgb_cart), 0, 255).astype(np.uint8), a_cart)
    rgba_fan = np.dstack([rgb_cart_u8, np.clip(np.round(a_cart * 255.0), 0, 255).astype(np.uint8)])
    return rgba_fan, a_fan_lower_1024


def build_inner_orbit_4k(
    e4: np.ndarray,
    f_085_4k: np.ndarray,
    f_248_4k: np.ndarray,
    p4: np.ndarray,
    frames_early_2k: np.ndarray,
    times_early: np.ndarray,
    b_u8_2k: np.ndarray,
    contour360: list[list[float]],
    outer_glyphs: list[dict[str, Any]],
    lower_fan_alpha_1024: np.ndarray,
    cx_bh_4k: float,
    cy_bh_4k: float,
    cx_ring_4k: float,
    cy_ring_4k: float,
    slope: float,
    intercept_4k: float,
    omega_inner_deg_s: float = -5.25,
) -> np.ndarray:
    """Build 1280x1280 RGBA rotating wheel of all inner pearls, hollow rings, diamonds & fine dotted arcs."""
    sz = 1280
    half = sz // 2
    x0 = int(round(cx_bh_4k)) - half
    y0 = int(round(cy_bh_4k)) - half
    map_x = np.broadcast_to((x0 + np.arange(sz, dtype=np.float32))[None, :], (sz, sz))
    map_y = np.broadcast_to((y0 + np.arange(sz, dtype=np.float32))[:, None], (sz, sz))

    e4_crop = cv2.remap(e4.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    p4_crop = cv2.remap(p4.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    b_4k = cv2.resize(b_u8_2k.astype(np.float32) / 255.0, (W_4K, H_4K), interpolation=cv2.INTER_LINEAR)
    b_crop = cv2.remap(b_4k, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    dx_bh = map_x - cx_bh_4k
    dy_bh = map_y - cy_bh_4k
    r_bh = np.hypot(dx_bh, dy_bh)
    th_bh = np.arctan2(dy_bh, dx_bh)

    # Donor-fill narrow horizontal beam band inside e4_crop using -5.25 deg/s derotated 0.85s & 2.483s frames
    def warp_to_crop_rot(img4: np.ndarray, t_src: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dth_rad = math.radians(omega_inner_deg_s * (t_src - ANCHOR_T_SEC))
        sx = cx_bh_4k + dx_bh * math.cos(dth_rad) - dy_bh * math.sin(dth_rad)
        sy = cy_bh_4k + dx_bh * math.sin(dth_rad) + dy_bh * math.cos(dth_rad)
        im_rot = cv2.remap(img4.astype(np.float32), sx.astype(np.float32), sy.astype(np.float32), interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        return im_rot, sx, sy

    f085_rot, sx085, sy085 = warp_to_crop_rot(f_085_4k, 0.850)
    f248_rot, sx248, sy248 = warp_to_crop_rot(f_248_4k, 2.483)
    y_beam_crop = slope * map_x + intercept_4k
    dist_beam_e = np.abs(map_y - y_beam_crop)
    dist_beam_085 = np.abs(sy085 - (slope * sx085 + intercept_4k))
    dist_beam_248 = np.abs(sy248 - (slope * sx248 + intercept_4k))
    donor_fade = smoothstep(0.115 * H_4K, 0.145 * H_4K, r_bh) * (1.0 - smoothstep(0.006 * H_4K, 0.015 * H_4K, dist_beam_e))
    use_248 = dist_beam_248 >= dist_beam_085
    donor_rgb = np.where(use_248[:, :, None], f248_rot, f085_rot)
    # Only replace where donor itself is clear of beam
    donor_clear = np.maximum(dist_beam_248, dist_beam_085) > 0.014 * H_4K
    donor_w = (donor_fade * donor_clear.astype(np.float32))[:, :, None]
    e4_filled = e4_crop * (1.0 - donor_w) + donor_rgb * donor_w

    # 7-frame -5.25 deg/s derotated median over early window (0.95..2.35s)
    p2 = cv2.resize(p4, (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32)
    sel_idx = np.where((times_early >= 0.95) & (times_early <= 2.35))[0]
    if len(sel_idx) >= 5:
        pick = sel_idx[np.linspace(0, len(sel_idx) - 1, min(7, len(sel_idx)), dtype=int)]
    else:
        pick = np.linspace(0, len(frames_early_2k) - 1, min(7, len(frames_early_2k)), dtype=int)

    half2 = sz // 2
    cx2, cy2 = cx_bh_4k * 0.5, cy_bh_4k * 0.5
    e2_crop = cv2.resize(e4_filled, (sz // 2, sz // 2), interpolation=cv2.INTER_AREA)
    p2_crop = cv2.resize(p4_crop, (sz // 2, sz // 2), interpolation=cv2.INTER_AREA)
    e2_hp = np.maximum(0.0, rgb_lum(np.maximum(0.0, e2_crop - p2_crop)) - cv2.GaussianBlur(rgb_lum(np.maximum(0.0, e2_crop - p2_crop)), (0, 0), 5.5))
    r2_crop = np.hypot((map_x[::2, ::2] - cx_bh_4k) * 0.5, (map_y[::2, ::2] - cy_bh_4k) * 0.5)
    ann_check = (r2_crop >= 0.14 * H2) & (r2_crop <= 0.25 * H2) & (b_crop[::2, ::2] < 0.20)

    derot2_stack = []
    for fi in pick:
        t_val = float(times_early[fi])
        d_f2 = rgb_lum(np.maximum(0.0, frames_early_2k[fi].astype(np.float32) - p2))
        dth = omega_inner_deg_s * (ANCHOR_T_SEC - t_val)
        sx2 = cx2 + (map_x[::2, ::2] - cx_bh_4k) * 0.5 * math.cos(math.radians(-dth)) - (map_y[::2, ::2] - cy_bh_4k) * 0.5 * math.sin(math.radians(-dth))
        sy2 = cy2 + (map_x[::2, ::2] - cx_bh_4k) * 0.5 * math.sin(math.radians(-dth)) + (map_y[::2, ::2] - cy_bh_4k) * 0.5 * math.cos(math.radians(-dth))
        rot_d = cv2.remap(d_f2, sx2.astype(np.float32), sy2.astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        hp_d = np.maximum(0.0, rot_d - cv2.GaussianBlur(rot_d, (0, 0), 5.5))
        derot2_stack.append(hp_d)
        if abs(t_val - ANCHOR_T_SEC) > 0.45 and np.any(ann_check):
            sx2_b = cx2 + (map_x[::2, ::2] - cx_bh_4k) * 0.5 * math.cos(math.radians(dth)) - (map_y[::2, ::2] - cy_bh_4k) * 0.5 * math.sin(math.radians(dth))
            sy2_b = cy2 + (map_x[::2, ::2] - cx_bh_4k) * 0.5 * math.sin(math.radians(dth)) + (map_y[::2, ::2] - cy_bh_4k) * 0.5 * math.cos(math.radians(dth))
            rot_bad = cv2.remap(d_f2, sx2_b.astype(np.float32), sy2_b.astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            hp_bad = np.maximum(0.0, rot_bad - cv2.GaussianBlur(rot_bad, (0, 0), 5.5))
            c_ok = float(np.corrcoef(e2_hp[ann_check], hp_d[ann_check])[0, 1])
            c_bad = float(np.corrcoef(e2_hp[ann_check], hp_bad[ann_check])[0, 1])
            assert c_ok > c_bad, f"Inner orbit rotation sign check failed at t={t_val:.2f}: c_ok={c_ok:.3f} <= c_bad={c_bad:.3f}"

    med_rot2 = np.median(np.stack(derot2_stack, axis=0), axis=0)
    med_rot5 = cv2.resize(med_rot2, (sz, sz), interpolation=cv2.INTER_CUBIC)

    diff_4 = np.maximum(0.0, e4_filled - p4_crop)
    lum_4 = rgb_lum(diff_4)
    hp_4 = np.maximum(0.0, lum_4 - cv2.GaussianBlur(lum_4, (0, 0), sigmaX=11.0))

    c_arr = np.array(contour360, dtype=np.float32)
    th_idx = np.mod(np.round((th_bh + math.pi) / (2.0 * math.pi) * 360.0).astype(int), 360)
    ro_px = c_arr[th_idx, 3] * H_4K
    arch_out = smoothstep(ro_px - 0.004 * H_4K, ro_px + 0.004 * H_4K, r_bh)
    outer_fade = 1.0 - smoothstep(0.268 * H_4K, 0.288 * H_4K, r_bh)

    # Softly exclude outer_glyphs so Pass 2 sprites never get occluded by inner_orbit
    glyph_excl = np.ones((sz, sz), dtype=np.float32)
    for g in outer_glyphs:
        gx, gy, grad = get_glyph_4k_circle(g, cx_ring_4k, cy_ring_4k)
        d_g = np.hypot(map_x - gx, map_y - gy)
        if np.min(d_g) < grad + 18.0:
            glyph_excl *= smoothstep(max(12.0, grad + 2.0), max(22.0, grad + 14.0), d_g)

    # Exclude pixels already painted in stationary lower_fan_alpha_1024
    a_fan_1280 = np.zeros((sz, sz), dtype=np.float32)
    pad_f = (sz - lower_fan_alpha_1024.shape[0]) // 2
    a_fan_1280[pad_f : pad_f + lower_fan_alpha_1024.shape[0], pad_f : pad_f + lower_fan_alpha_1024.shape[1]] = lower_fan_alpha_1024
    fan_excl = 1.0 - np.clip(cv2.dilate(a_fan_1280, np.ones((3, 3), np.float32)), 0.0, 1.0)

    ker_dot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    tophat_4 = cv2.morphologyEx(lum_4, cv2.MORPH_TOPHAT, ker_dot)
    hp_5 = np.maximum(0.0, lum_4 - cv2.GaussianBlur(lum_4, (0, 0), sigmaX=5.5))
    w_rib = smoothstep(0.06, 0.18, b_crop)
    sig_clean = np.maximum(lum_4 * 0.95, hp_4 * 1.15)
    sig_rib = np.minimum(tophat_4 * 1.35, med_rot5 * 1.65) * (hp_5 > 6.0).astype(np.float32)
    sig = sig_clean * (1.0 - w_rib) + sig_rib * w_rib

    w_hor = 1.0 - smoothstep(0.011 * H_4K, 0.024 * H_4K, dist_beam_e)
    sig = sig * (1.0 - w_hor) + np.minimum(sig, med_rot5 * 1.45) * w_hor

    a_inner = smoothstep(9.0, 38.0, sig) * arch_out * outer_fade * glyph_excl * fan_excl
    rgb_pure = unpremultiply_linear_srgb(
        np.clip(np.round(e4_filled), 0, 255).astype(np.uint8),
        np.clip(np.round(p4_crop), 0, 255).astype(np.uint8),
        a_inner,
        min_a=0.22,
    )
    rgb_bleed = bleed_rgb_into_transparent(rgb_pure, a_inner)
    a_u8 = np.clip(np.round(a_inner * 255.0), 0, 255).astype(np.uint8)
    return np.dstack([rgb_bleed, a_u8])


def extract_horizon_profile_128(
    e4: np.ndarray,
    p4: np.ndarray,
    frames_early_2k: np.ndarray,
    times_early: np.ndarray,
    cx_bh_4k: float,
    slope: float,
    intercept_4k: float,
) -> list[list[float]]:
    """Extract 128-sample horizon_profile across x in [0.08, 0.94]:
    [half_w_top_norm_h, half_w_bot_norm_h, peak_lum_norm, motion_amp_norm, y_off_norm_h, warmth].
    """
    sel = (times_early >= 0.98) & (times_early <= 2.42)
    hw_frames = frames_early_2k[sel].astype(np.float32)
    hw_std_t = np.std(rgb_lum(hw_frames), axis=0)

    diff_e4 = np.maximum(0.0, e4 - p4)
    diff_lum4 = rgb_lum(diff_e4)

    xs_h = np.linspace(0.08, 0.94, 128)
    raw_prof = np.zeros((128, 6), dtype=np.float64)
    cx_n = cx_bh_4k / W_4K

    for i, xn in enumerate(xs_h):
        px4 = int(round(xn * W_4K))
        yb4 = slope * px4 + intercept_4k
        dys = np.arange(-48, 49)
        ys4 = np.clip(np.round(yb4 + dys).astype(int), 0, H_4K - 1)
        prof = diff_lum4[ys4, px4]
        c_idx = 48

        # Search tight window +-7px around fitted beam line for true beam spine
        pk_off = int(np.argmax(prof[c_idx - 7 : c_idx + 8])) - 7
        pk_i = c_idx + pk_off
        pk_val = float(prof[pk_i])

        # Subpixel parabolic refinement of y_off
        if 0 < pk_i < len(prof) - 1:
            denom = 2.0 * (prof[pk_i - 1] - 2.0 * prof[pk_i] + prof[pk_i + 1])
            delta = (prof[pk_i - 1] - prof[pk_i + 1]) / denom if abs(denom) > 1e-4 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
        else:
            delta = 0.0
        y_off_norm_h = float((pk_off + delta) / H_4K)

        # Estimate local flank background at +-14..26px so BH arch dome doesn't inflate outer width
        bg_top = float(np.percentile(prof[max(0, pk_i - 28) : max(1, pk_i - 10)], 25))
        bg_bot = float(np.percentile(prof[min(len(prof) - 1, pk_i + 11) : min(len(prof), pk_i + 29)], 25))

        if abs(xn - cx_n) < 0.029 or pk_val < 14.0:
            hw_top = 0.0005
            hw_bot = 0.0005
            peak_lum_norm = 0.0 if abs(xn - cx_n) < 0.029 else float(np.clip(pk_val / 255.0, 0.0, 1.0))
        else:
            # 50% prominence half-widths separately for top and bottom
            lvl_top = bg_top + 0.50 * max(0.0, pk_val - bg_top)
            lvl_bot = bg_bot + 0.50 * max(0.0, pk_val - bg_bot)
            up_i = pk_i
            while up_i > 0 and prof[up_i - 1] >= lvl_top and (pk_i - up_i) < 28:
                up_i -= 1
            dn_i = pk_i
            while dn_i < len(prof) - 1 and prof[dn_i + 1] >= lvl_bot and (dn_i - pk_i) < 28:
                dn_i += 1
            hw_top = float(np.clip((pk_i - up_i + 0.5) / H_4K, 0.0010, 0.014))
            hw_bot = float(np.clip((dn_i - pk_i + 0.5) / H_4K, 0.0010, 0.014))
            peak_lum_norm = float(np.clip(pk_val / 255.0, 0.0, 1.0))

        # Motion amplitude from 2K 1.0..2.4s kymograph
        px2 = int(np.clip(round(xn * W2), 0, W2 - 1))
        yb2 = int(np.clip(round(yb4 * 0.5), 2, H2 - 3))
        mot_amp = float(np.clip(np.max(hw_std_t[yb2 - 2 : yb2 + 3, px2]) / 45.0, 0.0, 1.2))

        rgb_pt = e4[ys4[pk_i], px4]
        warmth = float(np.clip(((rgb_pt[0] - rgb_pt[2]) / 110.0) * 0.5 + 0.5, 0.0, 1.0))
        raw_prof[i] = [hw_top, hw_bot, peak_lum_norm, mot_amp, y_off_norm_h, warmth]

    # Gentle smoothing outside BH core shadow so tips are smooth & non-spiky
    non_core = np.abs(xs_h - cx_n) >= 0.032
    for col_idx in [0, 1, 2, 3, 4, 5]:
        vals = raw_prof[:, col_idx].copy()
        sm_vals = ndimage.gaussian_filter1d(vals, sigma=1.1, mode="nearest")
        raw_prof[non_core, col_idx] = 0.35 * vals[non_core] + 0.65 * sm_vals[non_core]

    return [[float(v) for v in row] for row in raw_prof]


def extract_lower_rays(
    e2: np.ndarray,
    l2: np.ndarray,
    frames_early_2k: np.ndarray,
    p2: np.ndarray,
    cx_bh: float,
    cy_bh: float,
) -> list[dict[str, Any]]:
    """Extract 52-64 refined lower radial fan rays across 4..176 deg."""
    fan_diff = 0.5 * (np.maximum(0.0, e2 - p2) + np.maximum(0.0, l2 - p2))
    win_diff = np.maximum(0.0, np.mean(frames_early_2k.astype(np.float32), axis=0) - p2)
    fan_lum = rgb_lum(0.50 * fan_diff + 0.50 * win_diff)

    n_fan_th = 720
    fan_th = np.linspace(4.0, 176.0, n_fan_th)
    fan_rs = np.linspace(0.074 * H2, 0.265 * H2, 210)
    fmx = (cx_bh + fan_rs[None, :] * np.cos(np.deg2rad(fan_th))[:, None]).astype(np.float32)
    fmy = (cy_bh + fan_rs[None, :] * np.sin(np.deg2rad(fan_th))[:, None]).astype(np.float32)
    fan_polar = cv2.remap(fan_lum, fmx, fmy, interpolation=cv2.INTER_LINEAR)

    fan_rel = np.maximum(0.0, fan_polar - np.percentile(fan_polar, 22, axis=0, keepdims=True))
    ray_score = np.percentile(fan_rel, 55, axis=1) + 0.35 * np.percentile(fan_rel, 80, axis=1)
    ray_hp = ray_score - ndimage.gaussian_filter1d(ray_score, sigma=6.0)
    ray_pks, _ = signal.find_peaks(ray_hp, prominence=1.45, distance=7)

    rng_ray = np.random.default_rng(77)
    chosen = sorted(ray_pks, key=lambda idx: -ray_hp[idx])[:62]
    chosen.sort()

    rays_out: list[dict[str, Any]] = []
    for rp in chosen:
        prof = fan_rel[rp]
        last_on = 12
        gap = 0
        for ri, val in enumerate(prof):
            if val > 10.0:
                last_on = ri
                gap = 0
            else:
                gap += 1
                if gap >= 8 and ri > 14:
                    break
        r_end_h = float(np.clip(fan_rs[last_on] / H2, 0.10, 0.26))
        shaft_b = float(np.clip(np.percentile(prof[: max(12, last_on)], 80) / 145.0, 0.28, 1.35))
        tip_slice = prof[max(0, last_on - 6) : min(len(prof), last_on + 6)]
        tip_b = float(np.clip(np.max(tip_slice) / 165.0, 0.25, 1.45)) if len(tip_slice) else shaft_b
        rays_out.append(
            {
                "angle_deg": float(fan_th[rp]),
                "r_start_norm_h": 0.072,
                "r_end_norm_h": r_end_h,
                "brightness": shaft_b,
                "tip_brightness": tip_b,
                "phase": float(rng_ray.uniform(0.0, 2.0 * math.pi)),
            }
        )
    return rays_out


def build_ray_mask_2k(lower_rays: list[dict[str, Any]], cx_bh: float, cy_bh: float) -> np.ndarray:
    yy, xx = np.mgrid[0:H2, 0:W2]
    ray_mask = np.zeros((H2, W2), dtype=np.uint8)
    for r_item in lower_rays:
        th = math.radians(r_item["angle_deg"])
        dx_u, dy_u = math.cos(th), math.sin(th)
        r_proj = (xx - cx_bh) * dx_u + (yy - cy_bh) * dy_u
        d_perp = np.abs((xx - cx_bh) * (-dy_u) + (yy - cy_bh) * dx_u)
        on_ray = (r_proj >= 0.08 * H2) & (r_proj <= r_item["r_end_norm_h"] * H2 + 4.0) & (d_perp < 2.0)
        ray_mask[on_ray] = 255
    return ray_mask


def extract_outer_glyphs_and_atlas(
    e4: np.ndarray,
    l4: np.ndarray,
    p4: np.ndarray,
    f_085_4k: np.ndarray,
    f_248_4k: np.ndarray,
    frames_early_2k: np.ndarray,
    times_early: np.ndarray,
    cx_ring_4k: float,
    cy_ring_4k: float,
    omega_outer_spec: float,
    slope: float,
    intercept_4k: float,
    vortex_center_norm: list[float],
    vortex_pulse_sec: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]:
    """Detect all rotating outer glyphs across 360 deg + 11:20 vortex, extract 4K RGBA sprites, pack 2048x1024 atlas."""
    e2 = cv2.resize(e4, (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32)
    cx_r2, cy_r2 = cx_ring_4k * 0.5, cy_ring_4k * 0.5

    def derot_2k(f_u8: np.ndarray, t_val: float) -> np.ndarray:
        dth = OMEGA_OUTER_MEASURED * (ANCHOR_T_SEC - t_val)
        mat = cv2.getRotationMatrix2D((cx_r2, cy_r2), -dth, 1.0)
        return cv2.warpAffine(f_u8.astype(np.float32), mat, (W2, H2), flags=cv2.INTER_LINEAR)

    d_a = np.median([derot_2k(frames_early_2k[i], times_early[i]) for i in range(0, 5)], axis=0)
    d_c = np.median([derot_2k(frames_early_2k[i], times_early[i]) for i in range(len(frames_early_2k) - 5, len(frames_early_2k))], axis=0)

    def hp_rgb(img: np.ndarray) -> np.ndarray:
        return img - cv2.GaussianBlur(img, (0, 0), sigmaX=18.0)

    he, ha, hc = hp_rgb(e2), hp_rgb(d_a), hp_rgb(d_c)

    def local_ncc(A: np.ndarray, B: np.ndarray, win: int = 21) -> np.ndarray:
        num = cv2.boxFilter(np.sum(A * B, axis=2), -1, (win, win))
        na = cv2.boxFilter(np.sum(A * A, axis=2), -1, (win, win))
        nb = cv2.boxFilter(np.sum(B * B, axis=2), -1, (win, win))
        return num / (np.sqrt(np.maximum(na * nb, 1e-6)) + 1e-4)

    ncc_ea = local_ncc(he, ha)
    ncc_ec = local_ncc(he, hc)
    ncc_ac = local_ncc(ha, hc)
    rot_coh = np.minimum(ncc_ea, np.minimum(ncc_ec, ncc_ac))

    en_e = np.sqrt(cv2.GaussianBlur(np.sum(he * he, axis=2), (0, 0), sigmaX=2.0))
    en_a = np.sqrt(cv2.GaussianBlur(np.sum(ha * ha, axis=2), (0, 0), sigmaX=2.0))
    en_c = np.sqrt(cv2.GaussianBlur(np.sum(hc * hc, axis=2), (0, 0), sigmaX=2.0))
    en_min = np.minimum(en_e, np.minimum(en_a, en_c))

    yy2, xx2 = np.mgrid[0:H2, 0:W2]
    r_r2 = np.hypot(xx2 - cx_r2, yy2 - cy_r2) / H2
    vx2, vy2 = vortex_center_norm[0] * W2, vortex_center_norm[1] * H2
    not_vtx2 = np.hypot(xx2 - vx2, yy2 - vy2) > 0.044 * H2
    ann2 = (r_r2 >= 0.275) & (r_r2 <= 0.410) & not_vtx2

    # Also allow beam-crossing right-arc bullseye where ha & hc agree strongly even if he had beam overlap
    y_beam2 = slope * (xx2 * 2.0) * 0.5 + intercept_4k * 0.5
    near_beam2 = np.abs(yy2 - y_beam2) < 0.012 * H2
    coh_use = np.where(near_beam2, ncc_ac, rot_coh)
    en_use = np.where(near_beam2, np.minimum(en_a, en_c), en_min)

    score = en_use * np.clip((coh_use - 0.25) / 0.50, 0.0, 1.0)
    mx = ndimage.maximum_filter(score, size=13)
    ys_pk, xs_pk = np.where((score == mx) & (score > 10.0) & ann2)

    raw_cands: list[dict[str, Any]] = []
    for y2, x2 in zip(ys_pk, xs_pk):
        sc = float(score[y2, x2])
        coh = float(coh_use[y2, x2])
        rh = float(math.hypot(x2 - cx_r2, y2 - cy_r2) / H2)
        ang = float(math.degrees(math.atan2(y2 - cy_r2, x2 - cx_r2)))
        in_delicate_top = (-148.0 <= ang <= -66.0)
        # Keep genuine rotating glyphs: reject tiny faint stars/specks
        if not in_delicate_top and sc < 15.0:
            continue
        if in_delicate_top and sc < 10.0:
            continue
        if rh < 0.305 and sc < 18.0:
            continue
        if -124.0 <= ang <= -100.0 and rh < 0.320 and sc < 28.0:
            continue
        raw_cands.append({"x2": float(x2), "y2": float(y2), "sc": sc, "coh": coh, "r_h": rh, "ang": ang})

    # Sort descending by score & valley-aware merge peaks belonging to the same glyph
    raw_cands.sort(key=lambda c: -c["sc"])
    merged: list[dict[str, Any]] = []
    for c in raw_cands:
        x2, y2 = c["x2"], c["y2"]
        same_glyph = False
        for m in merged:
            d_px = math.hypot(x2 - m["x2"], y2 - m["y2"])
            if d_px < 12.0:
                same_glyph = True
                break
            if d_px < 34.0:
                ts = np.linspace(0.20, 0.80, 9)
                xs_l = np.clip(np.round(x2 + ts * (m["x2"] - x2)).astype(int), 0, W2 - 1)
                ys_l = np.clip(np.round(y2 + ts * (m["y2"] - y2)).astype(int), 0, H2 - 1)
                line_min = float(np.min(en_use[ys_l, xs_l]))
                end_min = min(float(en_use[int(round(y2)), int(round(x2))]), float(en_use[int(round(m["y2"])), int(round(m["x2"]))]))
                if line_min > 0.56 * end_min:
                    same_glyph = True
                    break
        if not same_glyph:
            merged.append(c)

    p4_f = p4.astype(np.float32)
    e4_f = e4.astype(np.float32)
    l4_f = l4.astype(np.float32)
    f085_f = f_085_4k.astype(np.float32)
    f248_f = f_248_4k.astype(np.float32)

    def sample_rotated_4k(src_img: np.ndarray, cx4: float, cy4: float, dt_src: float, half_ext: int) -> np.ndarray:
        """Sample 4K patch at t=ANCHOR_T_SEC from src_img captured at t=ANCHOR_T_SEC+dt_src."""
        dth_rad = math.radians(OMEGA_OUTER_MEASURED * dt_src)
        dx0, dy0 = cx4 - cx_ring_4k, cy4 - cy_ring_4k
        sx4 = cx_ring_4k + dx0 * math.cos(dth_rad) - dy0 * math.sin(dth_rad)
        sy4 = cy_ring_4k + dx0 * math.sin(dth_rad) + dy0 * math.cos(dth_rad)
        pad = half_ext + 14
        x0 = max(0, int(round(sx4)) - pad)
        y0 = max(0, int(round(sy4)) - pad)
        x1 = min(W_4K, int(round(sx4)) + pad + 1)
        y1 = min(H_4K, int(round(sy4)) + pad + 1)
        sub = src_img[y0:y1, x0:x1]
        rot_back_deg = -OMEGA_OUTER_MEASURED * dt_src
        if abs(rot_back_deg) > 0.05:
            mat = cv2.getRotationMatrix2D((sx4 - x0, sy4 - y0), -rot_back_deg, 1.0)
            sub = cv2.warpAffine(sub, mat, (sub.shape[1], sub.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        sz = 2 * half_ext
        cx_l, cy_l = sx4 - x0, sy4 - y0
        mx, my = np.meshgrid(
            np.linspace(cx_l - half_ext, cx_l + half_ext - 1, sz, dtype=np.float32),
            np.linspace(cy_l - half_ext, cy_l + half_ext - 1, sz, dtype=np.float32),
        )
        return cv2.remap(sub, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    def get_clean_4k_patch(cx4: float, cy4: float, half_ext: int, is_vortex: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract clean 4K glyph patch (with beam donor swap) + brightness-invariant rotated highpass NCC."""
        sz = 2 * half_ext
        x0 = int(round(cx4)) - half_ext
        y0 = int(round(cy4)) - half_ext
        mx, my = np.meshgrid(
            np.linspace(x0, x0 + sz - 1, sz, dtype=np.float32),
            np.linspace(y0, y0 + sz - 1, sz, dtype=np.float32),
        )
        p_e4 = cv2.remap(e4_f, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        p_plt = cv2.remap(p4_f, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if is_vortex:
            return p_e4, p_plt, p_plt, np.ones((sz, sz), dtype=np.float32)

        p_085_rot = sample_rotated_4k(f085_f, cx4, cy4, 0.850 - ANCHOR_T_SEC, half_ext)
        p_248_rot = sample_rotated_4k(f248_f, cx4, cy4, 2.483 - ANCHOR_T_SEC, half_ext)

        # Replace any pixels overlapping the horizontal beam using rotated 0.85s / 2.48s view (pick source farther from beam)
        yb_patch = slope * mx + intercept_4k
        near_beam = np.abs(my - yb_patch) < 0.015 * H_4K
        if np.any(near_beam):
            dt_085_rad = math.radians(OMEGA_OUTER_MEASURED * (0.850 - ANCHOR_T_SEC))
            dt_248_rad = math.radians(OMEGA_OUTER_MEASURED * (2.483 - ANCHOR_T_SEC))
            dx0, dy0 = cx4 - cx_ring_4k, cy4 - cy_ring_4k
            sx085 = cx_ring_4k + dx0 * math.cos(dt_085_rad) - dy0 * math.sin(dt_085_rad)
            sy085 = cy_ring_4k + dx0 * math.sin(dt_085_rad) + dy0 * math.cos(dt_085_rad)
            sx248 = cx_ring_4k + dx0 * math.cos(dt_248_rad) - dy0 * math.sin(dt_248_rad)
            sy248 = cy_ring_4k + dx0 * math.sin(dt_248_rad) + dy0 * math.cos(dt_248_rad)
            d085 = abs(sy085 - (slope * sx085 + intercept_4k))
            d248 = abs(sy248 - (slope * sx248 + intercept_4k))
            p_rot_clean = p_085_rot if d085 > d248 + 4.0 else (p_248_rot if d248 > d085 + 4.0 else 0.5 * (p_085_rot + p_248_rot))
            beam_w = (1.0 - smoothstep(0.008 * H_4K, 0.015 * H_4K, np.abs(my - yb_patch)))[:, :, None]
            p_e4 = p_e4 * (1.0 - beam_w) + p_rot_clean * beam_w

        # Contrast-invariant 4K local NCC between anchor highpass & derotated 0.85s/2.48s highpass:
        # immune to pulsing glyph interiors while zero on non-rotating UL/S-river ribbons & sky mosaic!
        def ncc_hp(A: np.ndarray, B: np.ndarray, sig_hp: float = 24.0, win: int = 15) -> np.ndarray:
            ha_p = A - cv2.GaussianBlur(A, (0, 0), sigmaX=sig_hp, borderType=cv2.BORDER_REFLECT)
            hb_p = B - cv2.GaussianBlur(B, (0, 0), sigmaX=sig_hp, borderType=cv2.BORDER_REFLECT)
            num = cv2.boxFilter(np.sum(ha_p * hb_p, axis=2), -1, (win, win))
            na = cv2.boxFilter(np.sum(ha_p * ha_p, axis=2), -1, (win, win))
            nb = cv2.boxFilter(np.sum(hb_p * hb_p, axis=2), -1, (win, win))
            return num / (np.sqrt(np.maximum(na * nb, 1e-6)) + 1e-3)

        ncc_e0 = ncc_hp(p_e4, p_085_rot)
        ncc_e2 = ncc_hp(p_e4, p_248_rot)
        ncc_02 = ncc_hp(p_085_rot, p_248_rot)
        rot_ncc = np.where(near_beam, ncc_02, np.maximum(ncc_e0, ncc_e2))
        rot_ncc = cv2.GaussianBlur(rot_ncc.astype(np.float32), (0, 0), sigmaX=1.4)

        # Clean spatial lowpass background (free of temporal flicker artifacts on ribbons)
        p_stat_bg = cv2.GaussianBlur(p_e4, (0, 0), sigmaX=max(14.0, half_ext * 0.42), borderType=cv2.BORDER_REFLECT)
        return p_e4, p_plt, p_stat_bg, rot_ncc

    def extract_sprite_rgba(
        patch_rgb: np.ndarray,
        patch_plt: np.ndarray,
        patch_stat_bg: np.ndarray,
        rot_ncc: np.ndarray,
        is_vortex: bool = False,
    ) -> tuple[np.ndarray, float, int, float, list[float], float, int, int]:
        """Background subtraction -> clean straight-alpha matte + 4px RGB dilation + shape stats."""
        sz = patch_rgb.shape[0]
        half = sz * 0.5
        yy_p, xx_p = np.mgrid[0:sz, 0:sz]
        rr_p = np.hypot(xx_p - (half - 0.5), yy_p - (half - 0.5))

        border_m = (rr_p >= 0.78 * half) & (rr_p <= 0.98 * half)
        # Use 30th percentile of annular border so crossing bright ribbons do not inflate border sky estimate
        border_rgb = np.percentile(patch_rgb[border_m], 35, axis=0) if np.any(border_m) else np.median(patch_plt, axis=(0, 1))
        plt_smooth = cv2.GaussianBlur(patch_plt, (0, 0), sigmaX=max(4.0, sz * 0.10))
        if is_vortex:
            plt_border = np.median(patch_plt[border_m], axis=0) if np.any(border_m) else border_rgb
            bg_est = np.clip(patch_plt + (border_rgb - plt_border)[None, None, :], 0.0, 255.0)
            bg_ref = 0.45 * cv2.GaussianBlur(bg_est, (0, 0), sigmaX=max(4.0, sz * 0.12)) + 0.55 * border_rgb[None, None, :]
            fg_sig = np.maximum(np.linalg.norm(patch_rgb - bg_ref, axis=2), 0.75 * np.max(np.maximum(0.0, patch_rgb - bg_ref), axis=2))
            rot_gate = np.ones((sz, sz), dtype=np.float32)
        else:
            plt_border = np.percentile(patch_plt[border_m], 35, axis=0) if np.any(border_m) else border_rgb
            bg_ref = border_rgb[None, None, :] + 0.35 * (plt_smooth - plt_border[None, None, :])
            diff_vec = patch_rgb - bg_ref
            diff_norm = np.linalg.norm(diff_vec, axis=2)
            pos_excess = np.max(np.maximum(0.0, diff_vec), axis=2)
            fg_sig = np.maximum(diff_norm, 0.75 * pos_excess)
            rot_gate = np.where(rr_p <= 0.28 * half, 1.0, smoothstep(0.14, 0.42, rot_ncc))

        b_noise = float(np.percentile(fg_sig[border_m], 75)) if np.any(border_m) else 8.0
        thr_lo = max(11.5, min(22.0, b_noise + 6.5))
        thr_hi = max(28.0, min(48.0, b_noise + 24.0))

        inner_zone = rr_p <= 0.84 * half
        fg_bin = (((fg_sig * rot_gate) > thr_lo) & inner_zone).astype(np.uint8)
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        n_c, c_lbl, c_st, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
        cent_zone = rr_p <= 0.42 * half
        keep_fg = np.zeros_like(fg_bin)
        for lc in range(1, n_c):
            if np.any((c_lbl == lc) & cent_zone) and c_st[lc, cv2.CC_STAT_AREA] >= 24:
                keep_fg[c_lbl == lc] = 1

        cent_core = rr_p <= 0.16 * half
        cent_diff = float(np.median(fg_sig[cent_core])) if np.any(cent_core) else 0.0
        filled_fg = ndimage.binary_fill_holes(keep_fg > 0).astype(np.uint8)
        hole_pixels = (filled_fg > 0) & (keep_fg == 0)
        if np.any(hole_pixels):
            hole_dark_vs_bg = float(np.median(fg_sig[hole_pixels]))
            if hole_dark_vs_bg > thr_lo * 0.72 or is_vortex:
                sil = filled_fg
            else:
                sil = keep_fg
        else:
            sil = keep_fg

        sil_area = int(np.sum(sil > 0))
        pys, pxs = np.where(sil > 0)
        if sil_area < 24:
            alpha_f = np.exp(-0.5 * (rr_p / (0.38 * half)) ** 2)
            aspect_g, shape_t = 1.0, 0
            rad_h = (0.45 * half) / H_4K
        else:
            bw = int(pxs.max() - pxs.min() + 1)
            bh = int(pys.max() - pys.min() + 1)
            aspect_g = float(max(bw, bh) / max(1, min(bw, bh)))
            rad_h = float(0.5 * max(bw, bh) / H_4K)
            sil_soft = cv2.GaussianBlur(sil.astype(np.float32), (0, 0), sigmaX=1.6)
            sig_soft = np.clip(((fg_sig * rot_gate) - thr_lo * 0.65) / max(8.0, thr_hi - thr_lo * 0.65), 0.0, 1.0)
            sig_soft = cv2.GaussianBlur(sig_soft, (0, 0), sigmaX=1.2)
            alpha_f = np.clip(np.maximum(sil_soft * 0.96, sig_soft * (0.90 if not is_vortex else 1.0)), 0.0, 1.0)
            if is_vortex:
                shape_t = 0
            elif np.any(hole_pixels) and not np.any(sil & hole_pixels):
                shape_t = 2
            elif aspect_g >= 1.42:
                shape_t = 3
            elif cent_diff > thr_lo and np.any(hole_pixels):
                shape_t = 1
            else:
                shape_t = 0

        r_fade_0 = half - 7.5
        r_fade_1 = half - 4.0
        radial_fade = 1.0 - smoothstep(r_fade_0, r_fade_1, rr_p)
        alpha_f *= radial_fade
        if not is_vortex:
            halo_guard = cv2.GaussianBlur(ndimage.binary_dilation(sil > 0, iterations=5).astype(np.float32), (0, 0), sigmaX=2.2)
            alpha_f *= np.clip(halo_guard * 1.15, 0.0, 1.0)

        alpha_safe = np.maximum(alpha_f, 0.18)[:, :, None]
        rgb_unmix = np.where(
            alpha_f[:, :, None] > 0.72,
            patch_rgb,
            np.clip(bg_ref + (patch_rgb - bg_ref) / alpha_safe, 0.0, 255.0),
        )

        valid_rgb = alpha_f >= 0.08
        if np.any(valid_rgb):
            dists, inds = ndimage.distance_transform_edt(~valid_rgb, return_indices=True)
            rgb_dil = rgb_unmix[inds[0], inds[1]]
            rgb_out = np.where((valid_rgb | (dists <= 4.5))[:, :, None], rgb_dil, 0.0)
        else:
            rgb_out = rgb_unmix

        a_u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
        rgb_u8 = np.clip(np.round(rgb_out), 0, 255).astype(np.uint8)
        rgba_sprite = np.dstack([rgb_u8, a_u8])

        opaque_m = alpha_f > 0.35
        if np.any(opaque_m):
            pix = patch_rgb[opaque_m]
            lum_p = rgb_lum(pix)
            top = pix[lum_p >= np.percentile(lum_p, 65)]
            mean_rgb = np.clip(np.mean(top, axis=0) / 255.0, 0.0, 1.0)
            pk_lum = float(np.percentile(lum_p, 96))
        else:
            mean_rgb = np.array([0.7, 0.7, 0.8])
            pk_lum = 120.0

        orient_mode = 1 if (not is_vortex and aspect_g >= 1.38) else 0
        return rgba_sprite, rad_h, orient_mode, aspect_g, [float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])], pk_lum, shape_t, sil_area

    glyph_records: list[dict[str, Any]] = []
    for m in merged:
        cx4, cy4 = m["x2"] * 2.0, m["y2"] * 2.0
        # Measure tight glyph extent using rotation-coherent 2K map `score` (zero inflation from S-river/UL ribbons!)
        cx2_i, cy2_i = int(round(m["x2"])), int(round(m["y2"]))
        sx0, sx1 = max(0, cx2_i - 55), min(W2, cx2_i + 56)
        sy0, sy1 = max(0, cy2_i - 55), min(H2, cy2_i + 56)
        sc_sub = score[sy0:sy1, sx0:sx1]
        c_h2, c_w2 = cy2_i - sy0, cx2_i - sx0
        pk_sc = float(np.max(sc_sub[max(0, c_h2 - 10) : c_h2 + 11, max(0, c_w2 - 10) : c_w2 + 11]))
        bin_ext = (sc_sub > max(6.5, 0.28 * pk_sc)).astype(np.uint8)
        n_l, lbl_l, st_l, _ = cv2.connectedComponentsWithStats(bin_ext, connectivity=8)
        rad_est = 22
        for ll in range(1, n_l):
            lx, ly, lw, lh, la = st_l[ll]
            if lx <= c_w2 <= lx + lw and ly <= c_h2 <= ly + lh and la >= 6:
                rad_est = max(rad_est, int(math.ceil(max(lw, lh))))  # 2K diameter ~ 4K radius
        half_ext = int(np.clip(((rad_est + 14 + 3) // 4) * 4, 32, 88))
        p_rgb, p_plt, p_stat_bg, rot_ncc = get_clean_4k_patch(cx4, cy4, half_ext, is_vortex=False)
        rgba_sp, rad_h, orient_m, aspect_g, mean_rgb, pk_lum, shape_t, sil_area = extract_sprite_rgba(
            p_rgb, p_plt, p_stat_bg, rot_ncc, is_vortex=False
        )
        # Skip tiny star specks (< 120 px at 4K ~ 6px radius)
        if sil_area < 120:
            continue

        ang_1658 = float(m["ang"])
        ang_t0 = wrap_deg(ang_1658 - omega_outer_spec * ANCHOR_T_SEC)
        d_right = abs(wrap_deg(ang_1658 - 26.0))
        spot_est = float(np.clip(0.32 + 0.85 * math.exp(-((d_right / 48.0) ** 2)), 0.25, 1.25))

        glyph_records.append(
            {
                "sprite": rgba_sp,
                "cell_px": rgba_sp.shape[0],
                "angle_t1658_deg": ang_1658,
                "angle_t0_deg": ang_t0,
                "radius_norm_h": float(m["r_h"]),
                "size_norm_h": float(half_ext / H_4K),
                "feature_rad_norm_h": float(rad_h),
                "orient_mode": int(orient_m),
                "base_spot_factor": spot_est,
                "aspect": float(min(2.6, aspect_g)),
                "shape_type": int(shape_t),
                "brightness": float(np.clip(pk_lum / 195.0, 0.22, 1.38)),
                "rgb": mean_rgb,
                "_cx4": cx4,
                "_cy4": cy4,
            }
        )

    glyph_records.sort(key=lambda g: g["angle_t1658_deg"])

    # Extract 11:20 vortex sprite (~192x192 px)
    v_cx4 = vortex_center_norm[0] * W_4K
    v_cy4 = vortex_center_norm[1] * H_4K
    v_half = 96  # 192x192 px
    vp_rgb, vp_plt, vp_stat, vp_ncc = get_clean_4k_patch(v_cx4, v_cy4, v_half, is_vortex=True)
    v_rgba, _, _, _, _, _, _, _ = extract_sprite_rgba(vp_rgb, vp_plt, vp_stat, vp_ncc, is_vortex=True)

    # Pack all sprites into 2048x1024 RGBA atlas with >= 4px empty padding between cells
    AW, AH = 2048, 1024
    PAD = 6
    atlas = np.zeros((AH, AW, 4), dtype=np.uint8)

    pack_items: list[tuple[int, int, np.ndarray]] = [(-1, v_rgba.shape[0], v_rgba)]
    for gi, g in enumerate(glyph_records):
        pack_items.append((gi, g["cell_px"], g["sprite"]))
    # Sort tallest first for tight shelf packing
    pack_items.sort(key=lambda it: -it[1])

    cur_x, cur_y, shelf_h = PAD, PAD, 0
    vortex_uv = [0.0, 0.0, 0.0, 0.0]
    for idx_it, sz_it, sp_img in pack_items:
        if cur_x + sz_it + PAD > AW:
            cur_x = PAD
            cur_y += shelf_h + PAD
            shelf_h = 0
        if cur_y + sz_it + PAD > AH:
            raise RuntimeError(f"glyph_atlas 2048x1024 overflow at y={cur_y}, sz={sz_it}")
        atlas[cur_y : cur_y + sz_it, cur_x : cur_x + sz_it] = sp_img
        uv = [cur_x / AW, cur_y / AH, (cur_x + sz_it) / AW, (cur_y + sz_it) / AH]
        if idx_it == -1:
            vortex_uv = uv
        else:
            glyph_records[idx_it]["atlas_uv"] = uv
        cur_x += sz_it + PAD
        shelf_h = max(shelf_h, sz_it)

    vortex_sprite = {
        "center_norm": list(vortex_center_norm),
        "size_norm_h": float(v_half / H_4K),
        "atlas_uv": vortex_uv,
        "pulse_period_sec": float(vortex_pulse_sec),
    }

    # Strip internal image buffers before returning metadata
    outer_meta: list[dict[str, Any]] = []
    for g in glyph_records:
        outer_meta.append(
            {
                "angle_t1658_deg": g["angle_t1658_deg"],
                "angle_t0_deg": g["angle_t0_deg"],
                "radius_norm_h": g["radius_norm_h"],
                "size_norm_h": g["size_norm_h"],
                "atlas_uv": g["atlas_uv"],
                "orient_mode": g["orient_mode"],
                "base_spot_factor": g["base_spot_factor"],
                "aspect": g["aspect"],
                "shape_type": g["shape_type"],
                "brightness": g["brightness"],
                "rgb": g["rgb"],
                "_cx4": g["_cx4"],
                "_cy4": g["_cy4"],
                "_rad4": g["feature_rad_norm_h"] * H_4K,
            }
        )

    return outer_meta, vortex_sprite, atlas


def extract_inner_dots_v3(
    e2: np.ndarray,
    l2: np.ndarray,
    frames_early_2k: np.ndarray,
    times_early: np.ndarray,
    p2: np.ndarray,
    cx_bh: float,
    cy_bh: float,
    omega_inner: float,
    contour360: list[list[float]],
    slope: float,
    intercept_2k: float,
) -> list[dict[str, Any]]:
    """Extract ~95-115 cleaned discrete inner dots in 0.11H..0.275H, spacing >= 0.014H, pinpoint 4K radii 2.0-5.5px."""
    rad_crop = int(math.ceil(0.305 * H2))
    x0, x1 = int(cx_bh) - rad_crop, int(cx_bh) + rad_crop
    y0, y1 = int(cy_bh) - rad_crop, int(cy_bh) + rad_crop
    cw, ch = x1 - x0, y1 - y0
    cx_c, cy_c = cx_bh - x0, cy_bh - y0

    yy_c, xx_c = np.mgrid[0:ch, 0:cw]
    r_c = np.hypot(xx_c - cx_c, yy_c - cy_c)
    th_c = np.arctan2(yy_c - cy_c, xx_c - cx_c)
    c_arr = np.array(contour360, dtype=np.float32)
    th_idx = np.mod(np.round((th_c + math.pi) / (2.0 * math.pi) * 360.0).astype(int), 360)
    ro_c = c_arr[th_idx, 3] * H2

    y_b_crop = slope * (xx_c + x0) + intercept_2k - y0
    horizon_mask_c = np.abs(yy_c - y_b_crop) < 0.012 * H2
    arch_mask_c = r_c < (ro_c + 0.008 * H2)
    excl_c = horizon_mask_c | arch_mask_c

    # Polar radial-spoke suppression so lower fan rays NEVER become dots
    n_pol_th, n_pol_r = 720, 240
    pol_ths = np.linspace(-math.pi, math.pi, n_pol_th, endpoint=False)
    pol_rs = np.linspace(0.08 * H2, 0.30 * H2, n_pol_r)
    pmx = (cx_c + pol_rs[None, :] * np.cos(pol_ths)[:, None]).astype(np.float32)
    pmy = (cy_c + pol_rs[None, :] * np.sin(pol_ths)[:, None]).astype(np.float32)
    r_norm_pol = ((r_c - 0.08 * H2) / (0.30 * H2 - 0.08 * H2) * (n_pol_r - 1)).astype(np.float32)
    th_norm_pol = (((th_c + math.pi) / (2.0 * math.pi)) * n_pol_th).astype(np.float32)

    def suppress_spokes(lum_crop: np.ndarray) -> np.ndarray:
        pol = cv2.remap(lum_crop, pmx, pmy, cv2.INTER_LINEAR)
        pol_rad_med = ndimage.median_filter(pol, size=(1, 25))
        pol_bg = cv2.GaussianBlur(pol, (0, 0), sigmaX=7.0, sigmaY=7.0)
        pol_clean = np.maximum(0.0, pol - np.maximum(pol_rad_med, pol_bg))
        pol_pad = np.vstack([pol_clean, pol_clean[:1]])
        return cv2.remap(pol_pad, r_norm_pol, th_norm_pol, cv2.INTER_LINEAR)

    def crop_rot(arr: np.ndarray, angle_deg: float) -> np.ndarray:
        mat = cv2.getRotationMatrix2D((cx_c, cy_c), -angle_deg, 1.0)
        return cv2.warpAffine(arr, mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    p_crop = p2[y0:y1, x0:x1]
    win_indices = np.linspace(0, len(frames_early_2k) - 1, 7, dtype=int)
    samples = [(ANCHOR_T_SEC, e2)] + [(float(times_early[i]), frames_early_2k[i].astype(np.float32)) for i in win_indices]

    derot_dots = []
    derot_rgb = []
    for tv, f2 in samples:
        fc = f2[y0:y1, x0:x1]
        dc = np.maximum(0.0, fc - p_crop)
        lc = rgb_lum(dc)
        lc[excl_c] = 0.0
        dots_only = suppress_spokes(lc)
        dots_only[excl_c] = 0.0
        # Derotate to t = 1.658s!
        dth = omega_inner * (ANCHOR_T_SEC - tv)
        derot_dots.append(crop_rot(dots_only, dth))
        derot_rgb.append(crop_rot(fc, dth))

    med_dots = np.median(np.stack(derot_dots, axis=0), axis=0)
    med_rgb = np.median(np.stack(derot_rgb, axis=0), axis=0)

    # Cross-check with late clean frame rotated to t=1.658s
    fc_l = l2[y0:y1, x0:x1]
    lc_l = rgb_lum(np.maximum(0.0, fc_l - p_crop))
    lc_l[excl_c] = 0.0
    dots_l = suppress_spokes(lc_l)
    dots_l[excl_c] = 0.0
    dth_l = omega_inner * (ANCHOR_T_SEC - 16.970)
    in_late = crop_rot(dots_l, dth_l)
    rgb_late = crop_rot(fc_l, dth_l)

    ann_c = (r_c >= 0.110 * H2) & (r_c <= 0.275 * H2)
    cands: list[dict[str, Any]] = []
    for src_map, src_rgb, thr_m, w_m in [
        (med_dots, med_rgb, 6.5, 1.0),
        (derot_dots[0], derot_rgb[0], 11.0, 0.96),
        (in_late, rgb_late, 9.5, 0.88),
    ]:
        mx = ndimage.maximum_filter(src_map, size=9)
        ys_d, xs_d = np.where((src_map == mx) & (src_map > thr_m) & ann_c)
        for y, x in zip(ys_d, xs_d):
            if excl_c[y, x]:
                continue
            dx, dy = float(x) - cx_c, float(y) - cy_c
            patch = src_map[max(0, y - 5) : min(ch, y + 6), max(0, x - 5) : min(cw, x + 6)]
            pk_loc = float(np.max(patch))
            sub_bin = (patch > 0.42 * pk_loc).astype(np.uint8)
            area_d = int(np.sum(sub_bin))
            if area_d < 2 or area_d > 64:
                continue
            pys_s, pxs_s = np.where(sub_bin > 0)
            bw_d = max(1, int(pxs_s.max() - pxs_s.min() + 1))
            bh_d = max(1, int(pys_s.max() - pys_s.min() + 1))
            if max(bw_d, bh_d) / min(bw_d, bh_d) > 2.0:
                continue
            fill_r = float(area_d) / float(bw_d * bh_d)
            sh_t = 4 if (fill_r < 0.68 and max(bw_d, bh_d) >= 4) else 0
            # Pinpoint 4K radius 2.0-5.5 px
            rad_2k = math.sqrt(area_d / math.pi)
            rad_4k = float(np.clip(rad_2k * 2.0, 2.0, 5.5))
            rgb_d = np.clip(src_rgb[y, x] / 255.0, 0.0, 1.0)
            ang_1658 = float(math.degrees(math.atan2(dy, dx)))
            ang_t0 = wrap_deg(ang_1658 - omega_inner * ANCHOR_T_SEC)
            cands.append(
                {
                    "_x": float(x),
                    "_y": float(y),
                    "_score": float(src_map[y, x] * w_m),
                    "angle_t1658_deg": ang_1658,
                    "angle_t0_deg": ang_t0,
                    "radius_norm_h": float(math.hypot(dx, dy) / H2),
                    "size_norm_h": float(rad_4k / H_4K),
                    "shape_type": int(sh_t),
                    "brightness": float(np.clip(pk_loc / 160.0, 0.25, 1.32)),
                    "rgb": [float(rgb_d[0]), float(rgb_d[1]), float(rgb_d[2])],
                }
            )

    cands.sort(key=lambda d: -d["_score"])
    min_dist_2k = 0.014 * H2  # >= 0.014H spacing
    kept: list[dict[str, Any]] = []
    for d in cands:
        if all(math.hypot(d["_x"] - k["_x"], d["_y"] - k["_y"]) >= min_dist_2k for k in kept):
            kept.append(d)
        if len(kept) >= 112:
            break

    for d in kept:
        d.pop("_x", None)
        d.pop("_y", None)
        d.pop("_score", None)
    kept.sort(key=lambda d: d["angle_t1658_deg"])
    return kept


def build_ribbon_flow_and_density(
    frames_early_2k: np.ndarray,
    times_early: np.ndarray,
    frames_cycle_2k: np.ndarray,
    times_cycle: np.ndarray,
    p2: np.ndarray,
    ui_info: dict[str, Any],
    cx_bh: float,
    cy_bh: float,
    cx_ring: float,
    cy_ring: float,
    contour360: list[list[float]],
    slope: float,
    intercept_2k: float,
    lower_rays: list[dict[str, Any]],
    outer_glyphs: list[dict[str, Any]],
    inner_dots: list[dict[str, Any]],
    omega_inner_deg_s: float,
    vortex_center_norm: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[float]]]:
    """Compute DIS optical flow (vx, vy) and full-width Channel B ribbon footprint density mask."""
    yy, xx = np.mgrid[0:H2, 0:W2]
    r_bh = np.hypot(xx - cx_bh, yy - cy_bh)
    th_bh = np.arctan2(yy - cy_bh, xx - cx_bh)
    r_ring = np.hypot(xx - cx_ring, yy - cy_ring)
    ring_zone = (((r_ring >= 0.268 * H2) & (r_ring <= 0.415 * H2)) | ((r_bh >= 0.110 * H2) & (r_bh <= 0.288 * H2))) & (
        np.abs(yy - (slope * xx + intercept_2k)) >= 0.011 * H2
    )
    ray_mask_2k = build_ray_mask_2k(lower_rays, cx_bh, cy_bh)
    vx2_pt = int(round(vortex_center_norm[0] * W2))
    vy2_pt = int(round(vortex_center_norm[1] * H2))
    v_rad2 = int(round(0.045 * H2))

    def mask_glyphs_dots_at_t(t_sec: float) -> np.ndarray:
        m = ray_mask_2k.copy()
        dt = t_sec - ANCHOR_T_SEC
        cv2.circle(m, (vx2_pt, vy2_pt), v_rad2, 255, -1)
        for g in outer_glyphs:
            th = math.radians(g["angle_t1658_deg"] + OMEGA_OUTER_MEASURED * dt)
            r2 = g["radius_norm_h"] * H2
            gx = int(round(cx_ring + r2 * math.cos(th)))
            gy = int(round(cy_ring + r2 * math.sin(th)))
            rad2 = int(math.ceil(max(12.0, g["_rad4"] * 0.5 + 5.0)))
            cv2.circle(m, (gx, gy), rad2, 255, -1)
        for d in inner_dots:
            th = math.radians(d["angle_t1658_deg"] + omega_inner_deg_s * dt)
            r2 = d["radius_norm_h"] * H2
            dx = int(round(cx_bh + r2 * math.cos(th)))
            dy = int(round(cy_bh + r2 * math.sin(th)))
            rad2 = int(math.ceil(max(5.0, d["size_norm_h"] * H2 * 2.0 + 3.0)))
            cv2.circle(m, (dx, dy), rad2, 255, -1)
        return m

    log("      Spot-cleaning early (12fps) & cycle (4fps) streams before temporal/DIS aggregation...")
    early_clean = np.stack(
        [fast_spot_inpaint_2k(f, p2, ring_zone, mask_glyphs_dots_at_t(float(t))) for f, t in zip(frames_early_2k, times_early)],
        axis=0,
    )
    cycle_clean = np.stack(
        [fast_spot_inpaint_2k(f, p2, ring_zone, mask_glyphs_dots_at_t(float(t))) for f, t in zip(frames_cycle_2k, times_cycle)],
        axis=0,
    )

    # --- 1. Channel B: Full-width Ribbon Footprint Density Mask ---
    early_f = early_clean.astype(np.float32)
    cycle_f = cycle_clean.astype(np.float32)

    # Motion energy md_cycle (UI-masked per pixel) & p90_cycle - static_plate
    bot_mask = ui_info["bot_mask_2k"]
    right_mask = ui_info["right_mask_2k"]

    early_lum = rgb_lum(early_f)
    md_early = np.mean(np.abs(np.diff(early_lum, axis=0)), axis=0) + 0.45 * np.std(early_lum, axis=0)
    p90_early = np.percentile(early_f, 90, axis=0)

    # For cycle window: compute per-pixel UI-masked temporal diff & p90
    cycle_lum = rgb_lum(cycle_f)
    valid_cyc = np.stack([frame_valid_mask_2k(float(t), ui_info) for t in times_cycle], axis=0)

    # Outside bot_mask and right_mask, vectorized fast stats!
    pair_diff = np.abs(np.diff(cycle_lum, axis=0))
    pair_valid = valid_cyc[:-1] & valid_cyc[1:]
    cnt_diff = np.maximum(1.0, np.sum(pair_valid, axis=0))
    md_diff_cyc = np.sum(np.where(pair_valid, pair_diff, 0.0), axis=0) / cnt_diff

    # UI-masked std & p90 on cycle
    cnt_val = np.maximum(1.0, np.sum(valid_cyc, axis=0))
    mean_cyc = np.sum(np.where(valid_cyc, cycle_lum, 0.0), axis=0) / cnt_val
    var_cyc = np.sum(np.where(valid_cyc, (cycle_lum - mean_cyc[None, :, :]) ** 2, 0.0), axis=0) / cnt_val
    std_cyc = np.sqrt(var_cyc)
    md_cycle_raw = md_diff_cyc + 0.55 * std_cyc

    p90_cycle = np.zeros((H2, W2, 3), dtype=np.float32)
    for r_idx in np.array_split(np.arange(H2), 8):
        y0_s, y1_s = int(r_idx[0]), int(r_idx[-1]) + 1
        p90_cycle[y0_s:y1_s] = np.percentile(cycle_clean[:, y0_s:y1_s], 90, axis=0)
    # Vectorized override on right_mask pixels using strictly UI-free frames
    right_valid_frames = np.all(valid_cyc[:, right_mask], axis=1)
    if np.sum(right_valid_frames) >= 4:
        p90_cycle[right_mask] = np.percentile(cycle_clean[right_valid_frames][:, right_mask], 90, axis=0)
    else:
        p90_cycle[right_mask] = p90_early[right_mask]

    # Inside bot_mask (where bottom_loading_overlay is active across 2.60..16.75s),
    # use clean early window seamlessly feathered across the box border!
    bot_feather = cv2.GaussianBlur(bot_mask.astype(np.float32), (0, 0), sigmaX=7.0)
    # Scale early motion energy slightly to match cycle S-river scale in upper S-river overlap
    sr_ov = (yy >= int(0.62 * H2)) & (yy <= int(0.75 * H2)) & (xx >= int(0.54 * W2)) & (xx <= int(0.68 * W2))
    scale_md = float(np.median(md_cycle_raw[sr_ov]) / max(1e-3, np.median(md_early[sr_ov]))) if np.any(sr_ov) else 1.15
    scale_md = float(np.clip(scale_md, 0.85, 1.55))
    md_comb = md_cycle_raw * (1.0 - bot_feather) + (md_early * scale_md) * bot_feather
    p90_comb = p90_cycle * (1.0 - bot_feather[:, :, None]) + p90_early * bot_feather[:, :, None]

    # Luminance & chroma excess over static_plate
    diff_p90 = np.maximum(0.0, p90_comb - p2)
    lum_exc = rgb_lum(diff_p90)
    chr_exc = np.max(diff_p90, axis=2)
    excess = np.maximum(lum_exc, 0.82 * chr_exc)

    # Combine md_comb (captures sweeping gossamer UR veil & S-river) + excess (captures solid pigment density)
    # Suppress static mosaic noise floor in md_comb (~1.5 levels)
    md_clean = np.maximum(0.0, md_comb - 1.9)
    exc_clean = np.maximum(0.0, excess - 4.5)

    # Build organic S-river motion hull so static mosaic outside S-river (y > 0.62H) is strictly excluded with ZERO boxes
    y_bot_fade = smoothstep(0.58 * H2, 0.64 * H2, yy.astype(np.float32))
    # Active S-river region (x=0.45..0.75, y=0.54..1.00) using smooth motion hull from md_comb
    s_corridor = (
        smoothstep(0.42 * W2, 0.47 * W2, xx.astype(np.float32))
        * (1.0 - smoothstep(0.74 * W2, 0.80 * W2, xx.astype(np.float32)))
        * smoothstep(0.50 * H2, 0.56 * H2, yy.astype(np.float32))
    )
    mot_river = md_clean * s_corridor
    hull_bin = cv2.morphologyEx(
        (mot_river > 3.2).astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
    )
    n_hc, lbl_hc, st_hc, _ = cv2.connectedComponentsWithStats((hull_bin > 0).astype(np.uint8), connectivity=8)
    hull_keep = np.zeros((H2, W2), dtype=np.float32)
    for lh in range(1, n_hc):
        if st_hc[lh, cv2.CC_STAT_AREA] >= 400:
            hull_keep[lbl_hc == lh] = 1.0
    s_hull = cv2.GaussianBlur(hull_keep, (0, 0), sigmaX=8.0) * s_corridor

    # Above y=0.62H, allow both motion and excess; below y=0.62H, strictly gate to S-river motion hull!
    sky_env = np.maximum(exc_clean * 1.05, md_clean * 2.15)
    river_env = np.maximum(exc_clean * 1.10, md_clean * 2.35) * s_hull
    raw_env = sky_env * (1.0 - y_bot_fade) + np.maximum(sky_env * (1.0 - y_bot_fade), river_env) * y_bot_fade
    # Zero left bottom mosaic strictly outside LL/S-river
    raw_env *= (1.0 - y_bot_fade * (1.0 - s_hull))

    # Strictly exclude 1: Singularity core & tight lensingContour360 arch (r < r_outer(th) + 0.005H)
    c_arr = np.array(contour360, dtype=np.float32)
    th_idx = np.mod(np.round((th_bh + math.pi) / (2.0 * math.pi) * 360.0).astype(int), 360)
    ro_full = c_arr[th_idx, 3] * H2
    arch_excl = ro_full + 0.005 * H2
    arch_keep = smoothstep(arch_excl, arch_excl + 0.007 * H2, r_bh.astype(np.float32))
    raw_env *= arch_keep

    # Suppress static radial lower-fan inter-ray haze just below BH rim cleanly with smooth angular feather
    th_deg_2k = np.degrees(th_bh)
    fan_w = smoothstep(32.0, 52.0, th_deg_2k) * (1.0 - smoothstep(116.0, 140.0, th_deg_2k))
    fan_r_end = 0.155 * H2 + 0.025 * H2 * smoothstep(45.0, 70.0, th_deg_2k) * (1.0 - smoothstep(105.0, 125.0, th_deg_2k))
    fan_fade = smoothstep(ro_full + 0.004 * H2, fan_r_end, r_bh.astype(np.float32))
    fan_keep = 1.0 - fan_w * (1.0 - fan_fade)
    raw_env *= fan_keep

    # Strictly exclude 2: Narrow horizontal beam (|y - y_beam| < 0.011H for x in [0.11, 0.92])
    y_beam_map = slope * xx + intercept_2k
    horiz_span = (xx >= 0.11 * W2) & (xx <= 0.92 * W2)
    horiz_dist = np.abs(yy - y_beam_map)
    horiz_keep = np.where(horiz_span, smoothstep(0.008 * H2, 0.013 * H2, horiz_dist.astype(np.float32)), 1.0)
    raw_env *= horiz_keep

    # Remove tiny isolated star specks (< 45 px at 2K) while keeping delicate tendrils intact
    env_pos = np.maximum(0.0, raw_env - 4.0)
    bin_cc = (env_pos > 4.5).astype(np.uint8)
    n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(bin_cc, connectivity=8)
    keep_cc = np.zeros_like(bin_cc)
    for l in range(1, n_cc):
        if st_cc[l, cv2.CC_STAT_AREA] >= 45:
            keep_cc[lbl_cc == l] = 1
    keep_soft = np.clip(cv2.GaussianBlur(keep_cc.astype(np.float32), (0, 0), sigmaX=2.2) * 1.4, 0.0, 1.0)
    env_pos *= keep_soft

    # Tone-map smoothly to [0..255] so both bright crests & UR gossamer tendrils are solidly represented
    nz = env_pos[env_pos > 5.0]
    scale_b = float(np.percentile(nz, 97.5)) if len(nz) else 90.0
    b_norm = np.clip(env_pos / max(40.0, scale_b), 0.0, 1.0)
    b_f = np.power(b_norm, 0.68) * 255.0
    b_f = cv2.GaussianBlur(b_f.astype(np.float32), (0, 0), sigmaX=1.0)
    B_u8 = np.clip(np.round(b_f), 0, 255).astype(np.uint8)

    # --- 2. DIS Optical Flow (vx_uv, vy_uv) ---
    log("      Computing DIS Optical Flow across 0.85..2.50s (12fps, finestScale=0) & 2.60..10.63s (4fps)...")
    dis_early = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis_early.setFinestScale(0)
    dis_cycle = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def run_dis(dis_obj: cv2.DISOpticalFlow, frames_u8: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
        grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames_u8]
        vxs, vys = [], []
        for i in range(len(grays) - 1):
            fl = dis_obj.calc(grays[i], grays[i + 1], None)
            vxs.append(fl[:, :, 0] * fps)
            vys.append(fl[:, :, 1] * fps)
        return np.stack(vxs, axis=0), np.stack(vys, axis=0)

    vx_e, vy_e = run_dis(dis_early, early_clean, 12.0)
    vx_c, vy_c = run_dis(dis_cycle, cycle_clean, 4.0)

    vx_med_e = np.median(vx_e, axis=0)
    vy_med_e = np.median(vy_e, axis=0)

    # Mask UI per-pair on cycle window
    pair_val_c = np.stack(
        [frame_valid_mask_2k(float(times_cycle[i]), ui_info) & frame_valid_mask_2k(float(times_cycle[i + 1]), ui_info) for i in range(len(times_cycle) - 1)],
        axis=0,
    )
    # Right UI flash masks only affect specific pairs; replace invalid pair entries with NaN and compute median only where valid
    vx_c_nan = np.where(pair_val_c, vx_c, np.nan)
    vy_c_nan = np.where(pair_val_c, vy_c, np.nan)
    vx_med_c = np.full((H2, W2), np.nan, dtype=np.float32)
    vy_med_c = np.full((H2, W2), np.nan, dtype=np.float32)
    has_cyc = np.any(pair_val_c, axis=0)
    vx_med_c[has_cyc] = np.nanmedian(vx_c_nan[:, has_cyc], axis=0)
    vy_med_c[has_cyc] = np.nanmedian(vy_c_nan[:, has_cyc], axis=0)

    # Combine 12fps early & 4fps cycle (use 12fps inside bottom UI box & on fast UL + LL left half; blend 4fps on slow UR/S-river)
    fast_zone = smoothstep(0.48 * W2, 0.58 * W2, xx.astype(np.float32))
    w_early = (1.0 - fast_zone) * 0.86 + fast_zone * 0.44
    w_early = np.where(bot_mask | (~has_cyc), 1.0, w_early)
    vx_raw = w_early * vx_med_e + (1.0 - w_early) * np.nan_to_num(vx_med_c, nan=0.0)
    vy_raw = w_early * vy_med_e + (1.0 - w_early) * np.nan_to_num(vy_med_c, nan=0.0)

    # Exclude BH arch, lower fan haze, narrow horizontal beam, and low-motion shimmer BEFORE extrapolation
    spd_raw = np.hypot(vx_raw, vy_raw)
    reliable = (
        (B_u8 >= 34)
        & (arch_keep > 0.80)
        & (fan_keep > 0.72)
        & (horiz_keep > 0.75)
        & (spd_raw > 14.5)
    )
    if np.any(reliable):
        _, inds = ndimage.distance_transform_edt(~reliable, return_indices=True)
        vx_ext = vx_raw[inds[0], inds[1]]
        vy_ext = vy_raw[inds[0], inds[1]]
    else:
        vx_ext, vy_ext = vx_raw, vy_raw

    vx_sm = cv2.GaussianBlur(vx_ext.astype(np.float32), (0, 0), sigmaX=9.0)
    vy_sm = cv2.GaussianBlur(vy_ext.astype(np.float32), (0, 0), sigmaX=9.0)

    vx_uv = vx_sm / float(W2)
    vy_uv = vy_sm / float(H2)
    R_u8 = np.clip(np.round((vx_uv / V_MAX_UV_PER_SEC * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    G_u8 = np.clip(np.round((vy_uv / V_MAX_UV_PER_SEC * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    A_u8 = np.full((H2, W2), 255, dtype=np.uint8)

    rgba_flow = np.dstack([R_u8, G_u8, B_u8, A_u8])

    # Build 128x72 active ribbon sand_density_cdf cells [x_norm, y_norm, weight_u8]
    GW, GH = 128, 72
    b_grid = cv2.resize(B_u8, (GW, GH), interpolation=cv2.INTER_AREA)
    sand_cells: list[list[float]] = []
    for gy in range(GH):
        for gx in range(GW):
            w_val = int(b_grid[gy, gx])
            if w_val >= 8:
                sand_cells.append([round((gx + 0.5) / GW, 6), round((gy + 0.5) / GH, 6), w_val])

    return rgba_flow, vx_sm, vy_sm, B_u8, sand_cells


def build_ribbon_pigment_4k(
    e4: np.ndarray,
    f_085_4k: np.ndarray,
    f_248_4k: np.ndarray,
    p4: np.ndarray,
    b_u8_2k: np.ndarray,
    contour360: list[list[float]],
    cx_bh_4k: float,
    cy_bh_4k: float,
    cx_ring_4k: float,
    cy_ring_4k: float,
    slope: float,
    intercept_4k: float,
    vortex_center_norm: list[float],
    outer_glyphs: list[dict[str, Any]],
    inner_dots: list[dict[str, Any]],
    lower_rays: list[dict[str, Any]],
) -> np.ndarray:
    """Inpaint glyphs/dots/rays/vortex/arch/beam tightly on 4K t=1.658s and composite via feathered B onto dark sky/plate tones."""
    clean = e4.copy()
    mask_inp = np.zeros((H_4K, W_4K), dtype=np.uint8)

    # 1. Outer glyphs: if over a bright ribbon, try clean replacement from t=2.483s or t=0.850s first, then TELEA
    for g in outer_glyphs:
        cx_g = int(round(g["_cx4"]))
        cy_g = int(round(g["_cy4"]))
        rad_g = int(math.ceil(max(24.0, g["_rad4"] + 12.0)))
        cv2.circle(mask_inp, (cx_g, cy_g), rad_g, 255, -1)

    # 2. Inner dots (tight circles)
    for d in inner_dots:
        th = math.radians(d["angle_t1658_deg"])
        r4 = d["radius_norm_h"] * H_4K
        dx_d = int(round(cx_bh_4k + r4 * math.cos(th)))
        dy_d = int(round(cy_bh_4k + r4 * math.sin(th)))
        rad_d = int(math.ceil(max(8.0, d["size_norm_h"] * H_4K * 2.2 + 5.0)))
        cv2.circle(mask_inp, (dx_d, dy_d), rad_d, 255, -1)

    # 3. Lower fan rays (thin lines)
    for r_item in lower_rays:
        th = math.radians(r_item["angle_deg"])
        x0 = int(round(cx_bh_4k + r_item["r_start_norm_h"] * H_4K * math.cos(th)))
        y0 = int(round(cy_bh_4k + r_item["r_start_norm_h"] * H_4K * math.sin(th)))
        x1 = int(round(cx_bh_4k + (r_item["r_end_norm_h"] * H_4K + 8.0) * math.cos(th)))
        y1 = int(round(cy_bh_4k + (r_item["r_end_norm_h"] * H_4K + 8.0) * math.sin(th)))
        cv2.line(mask_inp, (x0, y0), (x1, y1), 255, thickness=7)

    # 4. 11:20 vortex tight mask (separate pure harmonic fill below so zero pinwheel spokes ever appear)
    vx4 = int(round(vortex_center_norm[0] * W_4K))
    vy4 = int(round(vortex_center_norm[1] * H_4K))
    v_rad4 = int(round(0.046 * H_4K))

    # 5. Horizontal beam tight mask (|y - y_beam| < 0.011H for x in [0.11, 0.92])
    xs_b = np.arange(int(0.11 * W_4K), int(0.92 * W_4K))
    ys_b = slope * xs_b + intercept_4k
    half_b = int(round(0.011 * H_4K))
    for dy_b in range(-half_b, half_b + 1):
        ys_cl = np.clip(np.round(ys_b + dy_b).astype(int), 0, H_4K - 1)
        mask_inp[ys_cl, xs_b] = 255

    # 6. BH core & arch tight mask (r < r_outer(th) + 0.005H)
    yy_s, xx_s = np.mgrid[0:H2, 0:W2]
    r_bh_s = np.hypot(xx_s * 2.0 - cx_bh_4k, yy_s * 2.0 - cy_bh_4k)
    th_bh_s = np.arctan2(yy_s * 2.0 - cy_bh_4k, xx_s * 2.0 - cx_bh_4k)
    c_arr = np.array(contour360, dtype=np.float32)
    th_idx = np.mod(np.round((th_bh_s + math.pi) / (2.0 * math.pi) * 360.0).astype(int), 360)
    ro_s = c_arr[th_idx, 3] * H_4K + 0.005 * H_4K
    arch_m_4k = cv2.resize((r_bh_s < ro_s).astype(np.uint8) * 255, (W_4K, H_4K), interpolation=cv2.INTER_NEAREST)
    mask_inp = np.maximum(mask_inp, arch_m_4k)

    # First replace outer glyph pixels over ribbons using clean t=2.48s OR t=0.85s where no glyph sits at that spot!
    dt_248 = 2.483 - ANCHOR_T_SEC
    dt_085 = 0.850 - ANCHOR_T_SEC
    rot_m_248 = cv2.getRotationMatrix2D((cx_ring_4k, cy_ring_4k), -OMEGA_OUTER_MEASURED * dt_248, 1.0)
    rot_m_085 = cv2.getRotationMatrix2D((cx_ring_4k, cy_ring_4k), -OMEGA_OUTER_MEASURED * dt_085, 1.0)
    glyph_only_4k = np.zeros((H_4K, W_4K), dtype=np.uint8)
    for g in outer_glyphs:
        cv2.circle(glyph_only_4k, (int(round(g["_cx4"])), int(round(g["_cy4"]))), int(math.ceil(max(24.0, g["_rad4"] + 12.0))), 255, -1)
    glyph_at_248 = cv2.warpAffine(glyph_only_4k, rot_m_248, (W_4K, H_4K), flags=cv2.INTER_NEAREST)
    glyph_at_085 = cv2.warpAffine(glyph_only_4k, rot_m_085, (W_4K, H_4K), flags=cv2.INTER_NEAREST)
    beam_4k_band = np.zeros((H_4K, W_4K), dtype=bool)
    for dy_b in range(-half_b - 6, half_b + 7):
        ys_cl = np.clip(np.round(ys_b + dy_b).astype(int), 0, H_4K - 1)
        beam_4k_band[ys_cl, xs_b] = True
    donor_248 = (glyph_only_4k > 0) & (glyph_at_248 == 0) & (~beam_4k_band)
    donor_085 = (glyph_only_4k > 0) & (~donor_248) & (glyph_at_085 == 0) & (~beam_4k_band)
    clean[donor_248] = f_248_4k[donor_248]
    clean[donor_085] = f_085_4k[donor_085]
    donor_ok = donor_248 | donor_085
    mask_inp[ndimage.binary_erosion(donor_ok, iterations=3)] = 0

    # Fast 4K inpainting: inpaint at 2K for broad core/arch, and ROI-based 4K TELEA for crisp ribbons
    # Run TELEA on 4K connected component ROIs for crisp 4K stroke continuity without multi-minute runtime!
    n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats((mask_inp > 0).astype(np.uint8), connectivity=8)
    for l in range(1, n_cc):
        x, y, w, h, area = st_cc[l]
        if area > 120000:
            # Large BH + beam connected mask: inpaint at 2K and blend into mask
            x0, y0 = max(0, x - 32), max(0, y - 32)
            x1, y1 = min(W_4K, x + w + 32), min(H_4K, y + h + 32)
            sub_img = cv2.resize(clean[y0:y1, x0:x1], ((x1 - x0) // 2, (y1 - y0) // 2), interpolation=cv2.INTER_AREA)
            sub_m = cv2.resize((lbl_cc[y0:y1, x0:x1] == l).astype(np.uint8) * 255, (sub_img.shape[1], sub_img.shape[0]), interpolation=cv2.INTER_NEAREST)
            inp_s = cv2.inpaint(sub_img, sub_m, inpaintRadius=6, flags=cv2.INPAINT_TELEA)
            inp_4 = cv2.resize(inp_s, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
            m_loc = (lbl_cc[y0:y1, x0:x1] == l)
            clean[y0:y1, x0:x1][m_loc] = inp_4[m_loc]
        else:
            pad = 24
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(W_4K, x + w + pad), min(H_4K, y + h + pad)
            sub_m = ((lbl_cc[y0:y1, x0:x1] == l).astype(np.uint8)) * 255
            inp_roi = cv2.inpaint(clean[y0:y1, x0:x1], sub_m, inpaintRadius=6, flags=cv2.INPAINT_TELEA)
            m_loc = sub_m > 0
            clean[y0:y1, x0:x1][m_loc] = inp_roi[m_loc]

    # Smoothly fill 11:20 vortex hole using multi-scale harmonic convolution (zero TELEA/NS spokes!)
    pad_v = v_rad4 + 64
    vx0, vy0 = max(0, vx4 - pad_v), max(0, vy4 - pad_v)
    vx1, vy1 = min(W_4K, vx4 + pad_v), min(H_4K, vy4 + pad_v)
    v_roi = clean[vy0:vy1, vx0:vx1].astype(np.float32)
    vm_u8 = np.zeros((vy1 - vy0, vx1 - vx0), dtype=np.uint8)
    cv2.circle(vm_u8, (vx4 - vx0, vy4 - vy0), v_rad4, 255, -1)
    keep_v = (vm_u8 == 0).astype(np.float32)
    w_v1 = cv2.GaussianBlur(keep_v, (0, 0), sigmaX=24.0)
    c_v1 = cv2.GaussianBlur(v_roi * keep_v[:, :, None], (0, 0), sigmaX=24.0) / np.maximum(w_v1[:, :, None], 1e-4)
    w_v2 = cv2.GaussianBlur(keep_v, (0, 0), sigmaX=48.0)
    c_v2 = cv2.GaussianBlur(v_roi * keep_v[:, :, None], (0, 0), sigmaX=48.0) / np.maximum(w_v2[:, :, None], 1e-4)
    a_v = np.clip(1.0 - w_v1 * 2.0, 0.0, 1.0)[:, :, None]
    norm_v = c_v1 * (1.0 - a_v) + c_v2 * a_v
    v_blend = cv2.GaussianBlur((vm_u8 > 0).astype(np.float32), (0, 0), sigmaX=6.0)[:, :, None]
    clean[vy0:vy1, vx0:vx1] = np.clip(np.round(v_roi * (1.0 - v_blend) + norm_v * v_blend), 0, 255).astype(np.uint8)

    # Feathered Channel B blend onto dark night sky / static_plate dark sky background tones
    b_4k = cv2.resize(b_u8_2k.astype(np.float32) / 255.0, (W_4K, H_4K), interpolation=cv2.INTER_CUBIC)
    # Feather edge cleanly: solid pigment inside ribbon (b > 0.25 -> 1.0), smooth falloff across 0.02..0.28
    w_comp = smoothstep(0.02, 0.28, b_4k)[:, :, None]

    # Build clean dark night sky / static_plate dark sky background (no mosaic buildings so flow advection stays pure!)
    p4_f = p4.astype(np.float32)
    yy4 = np.arange(H_4K, dtype=np.float32)[:, None]
    y_sky_fade = smoothstep(0.54 * H_4K, 0.70 * H_4K, yy4)[:, :, None]
    # Dark indigo sky base matching lower sky trough (#050B37 / #081248)
    deep_sky = np.array([4.0, 9.0, 40.0], dtype=np.float32)[None, None, :]
    bg_plate = p4_f * (1.0 - y_sky_fade) + deep_sky * y_sky_fade
    bg_plate = np.minimum(bg_plate, np.array([24.0, 32.0, 78.0], dtype=np.float32)[None, None, :])

    pigment = clean.astype(np.float32) * w_comp + bg_plate * (1.0 - w_comp)
    return np.clip(np.round(pigment), 0, 255).astype(np.uint8)


def build_impasto_brush_atlas_4k(pigment_4k: np.ndarray) -> np.ndarray:
    """Extract clean 4K dry-brush impasto patches from pigment_4k, orient horizontally, blend onto 1024x1024 periodic torus."""
    pig_f = pigment_4k.astype(np.float32)
    TILE_SZ = 384
    HALF_T = TILE_SZ // 2
    PAD_EXTR = 28

    def extract_oriented_3ch(cx_n: float, cy_n: float, angle_deg: float, flip_x: bool = False, flip_y: bool = False) -> np.ndarray:
        """Extract clean 1:1 4K horizontally-aligned brushstroke patch, compute HF/clump/sparkle with border reflect."""
        cx, cy = cx_n * W_4K, cy_n * H_4K
        margin = HALF_T + PAD_EXTR + 48
        x0, y0 = max(0, int(cx) - margin), max(0, int(cy) - margin)
        x1, y1 = min(W_4K, int(cx) + margin), min(H_4K, int(cy) + margin)
        sub = pig_f[y0:y1, x0:x1]
        mat = cv2.getRotationMatrix2D((cx - x0, cy - y0), angle_deg, 1.0)
        rot = cv2.warpAffine(sub, mat, (sub.shape[1], sub.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        lx, ly = int(round(cx - x0)), int(round(cy - y0))
        ext_h = HALF_T + PAD_EXTR
        crop = rot[ly - ext_h : ly + ext_h, lx - ext_h : lx + ext_h]
        if crop.shape[0] != 2 * ext_h or crop.shape[1] != 2 * ext_h:
            crop = cv2.resize(crop, (2 * ext_h, 2 * ext_h), interpolation=cv2.INTER_CUBIC)
        if flip_x:
            crop = crop[:, ::-1]
        if flip_y:
            crop = crop[::-1, :]

        lum = rgb_lum(crop)
        hp = lum - cv2.GaussianBlur(lum, (0, 0), sigmaX=12.0, sigmaY=4.5, borderType=cv2.BORDER_REFLECT)
        clump = cv2.GaussianBlur(lum, (0, 0), sigmaX=1.6, borderType=cv2.BORDER_REFLECT) - cv2.GaussianBlur(
            lum, (0, 0), sigmaX=24.0, sigmaY=12.0, borderType=cv2.BORDER_REFLECT
        )
        # Gate down flat dark-sky mosaic triangles in inter-stroke troughs while keeping crisp dry-brush ridges intact
        ridge_amp = cv2.GaussianBlur(np.abs(hp), (0, 0), sigmaX=10.0, borderType=cv2.BORDER_REFLECT)
        ridge_gate = smoothstep(3.5, 11.5, ridge_amp)
        hp = hp * ridge_gate
        clump = clump * (0.25 + 0.75 * ridge_gate)
        warm = np.maximum(0.0, crop[:, :, 0] - crop[:, :, 2])
        bright = np.maximum(0.0, hp)
        sparkle = (0.65 * warm + 0.85 * bright) * ridge_gate
        feat = np.stack([hp, clump, sparkle], axis=2)[PAD_EXTR:-PAD_EXTR, PAD_EXTR:-PAD_EXTR]

        out = np.empty_like(feat)
        for ch in range(3):
            mv = float(np.mean(feat[:, :, ch]))
            sv = max(1e-4, float(np.std(feat[:, :, ch])))
            out[:, :, ch] = (feat[:, :, ch] - mv) / sv
        return out

    # 9 high-coverage pure-ribbon brushstroke centers (zero blank olive gaps or sky mosaic)
    specs = [
        (0.205, 0.365, 24.0),
        (0.602, 0.742, -52.0),
        (0.822, 0.435, -32.0),
        (0.185, 0.354, 27.0),
        (0.596, 0.768, -54.0),
        (0.842, 0.430, -35.0),
        (0.228, 0.372, 21.0),
        (0.610, 0.718, -48.0),
        (0.832, 0.445, -33.0),
    ]

    # Toroidal 4x4 overlapping placement on 1024x1024 (stride=256, patch=384x384, wide 128px feather [64..192])
    N = 1024
    STRIDE = 256
    acc = np.zeros((N, N, 3), dtype=np.float32)
    w_sq = np.zeros((N, N), dtype=np.float32)

    d_ax = np.abs(np.arange(TILE_SZ, dtype=np.float32) - (HALF_T - 0.5))
    w_1d = 1.0 - smoothstep(64.0, float(HALF_T), d_ax)
    win2d = w_1d[:, None] * w_1d[None, :]
    win2d_sq = win2d * win2d
    rel_offs = np.arange(TILE_SZ, dtype=np.int32) - HALF_T

    idx = 0
    for gy in range(4):
        for gx in range(4):
            cx_n, cy_n, ang = specs[idx % len(specs)]
            fx = ((idx // len(specs)) + gx) % 2 == 1
            fy = ((gx + gy * 2) % 3) == 1
            tile = extract_oriented_3ch(cx_n, cy_n, ang, flip_x=fx, flip_y=fy)
            ys = np.mod(gy * STRIDE + rel_offs, N)
            xs = np.mod(gx * STRIDE + rel_offs, N)
            acc[ys[:, None], xs[None, :], :] += tile * win2d[:, :, None]
            w_sq[ys[:, None], xs[None, :]] += win2d_sq
            idx += 1

    blended = acc / np.sqrt(np.maximum(1e-6, w_sq))[:, :, None]

    # Pack channels:
    # R: centered ~128 high-frequency ridge modulation
    R = np.clip(np.round(128.0 + blended[:, :, 0] * 38.0), 0, 255).astype(np.uint8)
    # G: medium-frequency bristle clump mask [0..255]
    G = np.clip(np.round(118.0 + blended[:, :, 1] * 56.0), 0, 255).astype(np.uint8)
    # B: dry-brush golden pigment speck / warmth sparkle [0..255]
    b_sig = np.maximum(0.0, blended[:, :, 2] + 0.35)
    B = np.clip(np.round(np.clip(b_sig / 2.6, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    return np.dstack([R, G, B])


def render_v3_forensics_overlay(
    e4: np.ndarray,
    contour360: list[list[float]],
    horizon_profile: list[list[float]],
    outer_glyphs: list[dict[str, Any]],
    vortex_sprite: dict[str, Any],
    inner_dots: list[dict[str, Any]],
    lower_rays: list[dict[str, Any]],
    rgba_flow: np.ndarray,
    vx_sm: np.ndarray,
    vy_sm: np.ndarray,
    pigment_4k: np.ndarray,
    glyph_atlas: np.ndarray,
    impasto_atlas: np.ndarray,
    arch_polar: np.ndarray,
    cx_bh: float,
    cy_bh: float,
    cx_ring: float,
    cy_ring: float,
    slope: float,
    intercept_2k: float,
) -> np.ndarray:
    """Create 1920x2160 3-row diagnostic contact sheet analysis/v3_forensics_overlay.png."""
    # Row 1 (1920x720 -> actually keep 1920x1080 top + two 960x540 rows = 1920x2160)
    top = cv2.resize(e4, (W2, H2), interpolation=cv2.INTER_AREA).copy()

    # Plot lensingContour360
    thetas = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    for c_idx, col, thk in [(0, (180, 120, 255), 1), (1, (255, 220, 60), 1), (2, (255, 140, 70), 1), (3, (0, 255, 190), 2)]:
        pts = [
            (int(round(cx_bh + contour360[i][c_idx] * H2 * math.cos(thetas[i]))), int(round(cy_bh + contour360[i][c_idx] * H2 * math.sin(thetas[i]))))
            for i in range(360)
        ]
        cv2.polylines(top, [np.array(pts)], True, col, thk)

    # Plot 128-sample horizon_profile
    xs_h = np.linspace(0.08, 0.94, 128)
    pts_ht, pts_hb = [], []
    for i, xn in enumerate(xs_h):
        px = int(round(xn * W2))
        yb = slope * px + intercept_2k + horizon_profile[i][4] * H2
        pts_ht.append((px, int(round(yb - horizon_profile[i][0] * H2))))
        pts_hb.append((px, int(round(yb + horizon_profile[i][1] * H2))))
    cv2.polylines(top, [np.array(pts_ht)], False, (255, 110, 200), 1)
    cv2.polylines(top, [np.array(pts_hb)], False, (255, 110, 200), 1)

    # Outer glyphs & vortex
    for g in outer_glyphs:
        th = math.radians(g["angle_t1658_deg"])
        gx = int(round(cx_ring + g["radius_norm_h"] * H2 * math.cos(th)))
        gy = int(round(cy_ring + g["radius_norm_h"] * H2 * math.sin(th)))
        rad = max(4, int(round(g["size_norm_h"] * H2 * 0.72)))
        cv2.circle(top, (gx, gy), rad, (46, 230, 120), 2)
    vx_i = int(round(vortex_sprite["center_norm"][0] * W2))
    vy_i = int(round(vortex_sprite["center_norm"][1] * H2))
    cv2.circle(top, (vx_i, vy_i), int(round(vortex_sprite["size_norm_h"] * H2)), (255, 200, 50), 2)

    # Inner dots & lower rays
    for d in inner_dots:
        th = math.radians(d["angle_t1658_deg"])
        dx = int(round(cx_bh + d["radius_norm_h"] * H2 * math.cos(th)))
        dy = int(round(cy_bh + d["radius_norm_h"] * H2 * math.sin(th)))
        cv2.circle(top, (dx, dy), 4, (90, 220, 255), 1)
    for r_item in lower_rays:
        th = math.radians(r_item["angle_deg"])
        x0 = int(round(cx_bh + r_item["r_start_norm_h"] * H2 * math.cos(th)))
        y0 = int(round(cy_bh + r_item["r_start_norm_h"] * H2 * math.sin(th)))
        x1 = int(round(cx_bh + r_item["r_end_norm_h"] * H2 * math.cos(th)))
        y1 = int(round(cy_bh + r_item["r_end_norm_h"] * H2 * math.sin(th)))
        cv2.line(top, (x0, y0), (x1, y1), (255, 215, 110), 1)

    cv2.putText(
        top,
        f"V3 Anchor t=1.658s | Contour360 | Horizon128 | Outer:{len(outer_glyphs)}+Vortex | Inner:{len(inner_dots)} | Rays:{len(lower_rays)}",
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (250, 250, 255),
        2,
        cv2.LINE_AA,
    )

    # Row 2 Left (960x540): DIS Flow HSV + Density Mask & Quiver
    ang_f = np.arctan2(vy_sm, vx_sm)
    spd_f = np.hypot(vx_sm, vy_sm) * 2.0  # 4K px/s
    hsv = np.zeros((H2, W2, 3), dtype=np.uint8)
    hsv[:, :, 0] = np.clip(np.round((ang_f + math.pi) / (2.0 * math.pi) * 179.0), 0, 179).astype(np.uint8)
    hsv[:, :, 1] = 220
    hsv[:, :, 2] = np.clip(np.round((rgba_flow[:, :, 2].astype(np.float32) / 255.0) * np.clip(spd_f / 140.0, 0.28, 1.0) * 255.0), 0, 255).astype(np.uint8)
    flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    for gy in range(24, H2, 40):
        for gx in range(24, W2, 40):
            if rgba_flow[gy, gx, 2] > 28 and spd_f[gy, gx] > 8.0:
                sp_len = min(26.0, max(6.0, float(spd_f[gy, gx]) * 0.14))
                ang_g = float(ang_f[gy, gx])
                cv2.arrowedLine(flow_rgb, (gx, gy), (int(round(gx + sp_len * math.cos(ang_g))), int(round(gy + sp_len * math.sin(ang_g)))), (255, 255, 255), 1, tipLength=0.35)
    p_flow = cv2.resize(flow_rgb, (960, 540), interpolation=cv2.INTER_AREA)
    cv2.putText(p_flow, "DIS Flow HSV + Channel B Density Quiver", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)

    # Row 2 Right (960x540): Cleaned 4K ribbon_pigment_4k + B mask edge check
    p_pig = cv2.resize(pigment_4k, (960, 540), interpolation=cv2.INTER_AREA)
    cv2.putText(p_pig, "ribbon_pigment_4k (Inpainted + Feathered B)", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)

    # Row 3 Left (960x540): glyph_atlas (2048x1024 scaled over checkerboard)
    cb = np.indices((540, 960)).sum(axis=0) // 16 % 2
    bg_cb = np.where(cb[:, :, None] == 0, 18, 34).astype(np.float32)
    ga_s = cv2.resize(glyph_atlas, (960, 480), interpolation=cv2.INTER_AREA).astype(np.float32)
    a_ga = ga_s[:, :, 3:4] / 255.0
    p_glyph = np.zeros((540, 960, 3), dtype=np.uint8)
    p_glyph[30:510] = np.clip(np.round(ga_s[:, :, :3] * a_ga + bg_cb[30:510] * (1.0 - a_ga)), 0, 255).astype(np.uint8)
    cv2.putText(p_glyph, f"glyph_atlas.png (2048x1024 RGBA, {len(outer_glyphs)} glyphs + vortex)", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 255), 1, cv2.LINE_AA)

    # Row 3 Right (960x540): impasto_brush_atlas (left 540x540) + arch_polar_tex (right 420x256)
    p_right = np.full((540, 960, 3), 14, dtype=np.uint8)
    p_right[:, :540] = cv2.resize(impasto_atlas, (540, 540), interpolation=cv2.INTER_AREA)
    p_right[140:260, 552:948] = cv2.resize(arch_polar, (396, 120), interpolation=cv2.INTER_AREA)
    cv2.putText(p_right, "impasto_brush_atlas (1024x1024)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(p_right, "arch_polar_tex (1024x256)", (552, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    row2 = np.hstack([p_flow, p_pig])
    row3 = np.hstack([p_glyph, p_right])
    return np.vstack([top, row2, row3])


def write_data_url_js(asset_path: Path, js_path: Path, var_name: str, mime: str) -> int:
    b64 = base64.b64encode(asset_path.read_bytes()).decode("ascii")
    content = (
        "window.SilverPalace = window.SilverPalace || {};\n"
        f'window.SilverPalace.{var_name} = "data:{mime};base64,{b64}";\n'
    )
    js_path.write_text(content, encoding="utf-8")
    return js_path.stat().st_size


def build_base_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Preserve all existing sceneData.spec fields intact."""
    return {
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
        "outer_ring_omega_deg_s": spec["orbital_rings"]["outer_glyph_ring"]["rotation"]["angular_velocity_deg_per_sec"],
        "outer_ring_wave_period_sec": spec["loop_analysis"]["primary_orbital_period_sec"] or 8.0,
        "inner_dots_omega_deg_s": spec["orbital_rings"]["inner_dots_band"]["rotation"]["angular_velocity_deg_per_sec"],
        "inner_dots_wave_period_sec": spec["orbital_rings"]["inner_dots_band"]["brightness_wave"]["dominant_period_sec"],
        "upper_vortex_center_norm": spec["upper_vortex"]["center_norm"],
        "upper_vortex_r_norm_h": spec["upper_vortex"]["outer_radius_norm_height"],
        "upper_vortex_pulse_sec": spec["upper_vortex"]["brightness_pulse"]["dominant_period_sec"],
        "lower_fan_twinkle_hz": spec["lower_radial_fan"]["per_ray_median_freq_hz"],
        "arch_flow_deg_s": spec["accretion_dynamics"]["photon_ring_and_arch"]["azimuthal_flow"]["angular_velocity_deg_per_sec"],
        "arch_flicker_sec": spec["accretion_dynamics"]["photon_ring_and_arch"]["luminance_flicker"]["dominant_period_sec"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract Silver Palace V3 assets.")
    parser.add_argument(
        "--bh-inner-only",
        action="store_true",
        help="Regenerate only arch_polar_tex, horizon_beam_4k, lower_fan_4k, inner_orbit_4k and update sceneData.js v3_meta.",
    )
    args = parser.parse_args(argv)
    t0 = time.time()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    spec = json.loads((ANALYSIS_DIR / "spec.json").read_text(encoding="utf-8"))
    existing_scene = {}
    scene_js_path = DATA_DIR / "sceneData.js"
    if scene_js_path.exists():
        raw_js = scene_js_path.read_text(encoding="utf-8")
        marker = "window.SilverPalace.SCENE_DATA ="
        if marker in raw_js:
            json_part = raw_js.split(marker, 1)[1].strip()
            if json_part.endswith(";"):
                json_part = json_part[:-1]
            existing_scene = json.loads(json_part)

    log("[1/7] Loading 4K anchor frames, static_plate_4k, and ui_mask.png...")
    p4_path = ASSETS_DIR / "static_plate_4k.webp"
    if args.bh_inner_only and p4_path.exists():
        p4 = np.array(Image.open(p4_path).convert("RGB"))
    else:
        p4 = np.array(Image.open(ANALYSIS_DIR / "static_plate_4k.png").convert("RGB"))
    e4 = np.array(Image.open(FRAMES_KEY_DIR / "frame_t01.66s_clean_early.png").convert("RGB"))
    l4 = np.array(Image.open(FRAMES_KEY_DIR / "frame_t16.97s_clean_late.png").convert("RGB"))
    ui_mask_4k = np.array(Image.open(ANALYSIS_DIR / "ui_mask.png").convert("L"))
    ui_info = build_ui_masks(spec, ui_mask_4k)

    f_085_4k = read_frame_4k(0.850)
    f_248_4k = read_frame_4k(2.483)

    cx_bh_4k, cy_bh_4k = [c * s for c, s in zip(spec["singularity_and_accretion"]["singularity_core"]["center_norm"], (W_4K, H_4K))]
    cx_bh_2k, cy_bh_2k = cx_bh_4k * 0.5, cy_bh_4k * 0.5
    cx_ring_4k = spec["orbital_rings"]["outer_glyph_ring"]["center_norm"][0] * W_4K
    cy_ring_4k = spec["orbital_rings"]["outer_glyph_ring"]["center_norm"][1] * H_4K
    cx_ring_2k, cy_ring_2k = cx_ring_4k * 0.5, cy_ring_4k * 0.5
    omega_outer_spec = spec["orbital_rings"]["outer_glyph_ring"]["rotation"]["angular_velocity_deg_per_sec"]
    omega_inner_spec = spec["orbital_rings"]["inner_dots_band"]["rotation"]["angular_velocity_deg_per_sec"]
    slope = spec["singularity_and_accretion"]["accretion_horizon_beam"]["line_slope"]
    intercept_4k = spec["singularity_and_accretion"]["accretion_horizon_beam"]["line_intercept_y_px_4k"]
    intercept_2k = intercept_4k * 0.5

    log("[2/7] Decoding clean early window (0.85..2.50s @ 12fps) at 1920x1080...")
    frames_early_2k, times_early = decode_window_2k(0.85, 1.65, 12.0)

    if args.bh_inner_only:
        contour360 = existing_scene["lensingContour360"]
        outer_glyphs_clean = existing_scene.get("outer_glyphs", [])
        flow_rgb = np.array(Image.open(ASSETS_DIR / "ribbon_flow_4k.png").convert("RGB"))
        b_u8_2k = flow_rgb[:, :, 2]

        log("[BH+Inner 1/4] Building crisp 2048x384 arch_polar_tex.webp...")
        arch_polar = build_arch_polar_tex(e4.astype(np.float32), contour360, cx_bh_4k, cy_bh_4k, outer_pad_h=0.008)
        arch_webp_path = ASSETS_DIR / "arch_polar_tex.webp"
        Image.fromarray(arch_polar, mode="RGB").save(arch_webp_path, format="WEBP", quality=93, method=6)
        arch_js_sz = write_data_url_js(arch_webp_path, ASSETS_DIR / "arch_polar_tex.js", "ARCH_POLAR_DATA_URL", "image/webp")

        log("[BH+Inner 2/4] Building 2048x128 RGBA horizon_beam_4k.webp...")
        horizon_beam_rgba = build_horizon_beam_4k(
            e4, f_085_4k, f_248_4k, p4, contour360, outer_glyphs_clean,
            cx_bh_4k, cy_bh_4k, cx_ring_4k, cy_ring_4k, slope, intercept_4k, half_h=0.022,
        )
        hb_webp_path = ASSETS_DIR / "horizon_beam_4k.webp"
        Image.fromarray(horizon_beam_rgba, mode="RGBA").save(hb_webp_path, format="WEBP", quality=94, method=6)
        hb_js_sz = write_data_url_js(hb_webp_path, ASSETS_DIR / "horizon_beam_4k.js", "HORIZON_BEAM_DATA_URL", "image/webp")

        log("[BH+Inner 3/4] Building 1024x1024 RGBA lower_fan_4k.webp (-9.25 deg/s)...")
        lower_fan_rgba, lower_fan_alpha_1024 = build_lower_fan_4k(
            e4, p4, frames_early_2k, times_early, contour360, cx_bh_4k, cy_bh_4k, slope, intercept_4k,
            omega_fan_deg_s=-9.25, b_u8_2k=b_u8_2k,
        )
        fan_webp_path = ASSETS_DIR / "lower_fan_4k.webp"
        Image.fromarray(lower_fan_rgba, mode="RGBA").save(fan_webp_path, format="WEBP", quality=92, method=6)
        fan_js_sz = write_data_url_js(fan_webp_path, ASSETS_DIR / "lower_fan_4k.js", "LOWER_FAN_DATA_URL", "image/webp")

        log("[BH+Inner 4/4] Building 1280x1280 RGBA inner_orbit_4k.webp (-5.25 deg/s)...")
        inner_orbit_rgba = build_inner_orbit_4k(
            e4, f_085_4k, f_248_4k, p4, frames_early_2k, times_early, b_u8_2k,
            contour360, outer_glyphs_clean, lower_fan_alpha_1024,
            cx_bh_4k, cy_bh_4k, cx_ring_4k, cy_ring_4k, slope, intercept_4k, omega_inner_deg_s=-5.25,
        )
        io_webp_path = ASSETS_DIR / "inner_orbit_4k.webp"
        Image.fromarray(inner_orbit_rgba, mode="RGBA").save(io_webp_path, format="WEBP", quality=92, method=6)
        io_js_sz = write_data_url_js(io_webp_path, ASSETS_DIR / "inner_orbit_4k.js", "INNER_ORBIT_DATA_URL", "image/webp")

        v3_meta = dict(existing_scene.get("v3_meta") or {})
        v3_meta.update({
            "arch_polar_size_px": [2048, 384],
            "arch_polar_row0_is_r_core": False,
            "arch_polar_includes_core": True,
            "arch_polar_outer_pad_h": 0.008,
            "horizon_beam_size_px": [2048, 128],
            "horizon_strip_half_h": 0.022,
            "lower_fan_size_px": [1024, 1024],
            "lower_fan_r_max_h": 512.0 / 2160.0,
            "omega_fan_deg_s_measured": -9.25,
            "inner_orbit_size_px": [1280, 1280],
            "inner_orbit_r_max_h": 640.0 / 2160.0,
            "omega_inner_deg_s_measured": -5.25,
        })
        existing_scene["v3_meta"] = v3_meta
        scene_js = (
            "window.SilverPalace = window.SilverPalace || {};\n"
            f"window.SilverPalace.SCENE_DATA = {json.dumps(existing_scene, separators=(',', ':'))};\n"
        )
        scene_js_path.write_text(scene_js, encoding="utf-8")
        log(f"\n=== BH+Inner Regeneration Complete ({time.time() - t0:.2f}s) ===")
        for p, jsz in [
            (arch_webp_path, arch_js_sz),
            (hb_webp_path, hb_js_sz),
            (fan_webp_path, fan_js_sz),
            (io_webp_path, io_js_sz),
        ]:
            log(f"  {p.name:24s}: {p.stat().st_size / 1024:7.1f} KB | .js = {jsz / 1024:7.1f} KB")
        log(f"  {'sceneData.js':24s}: {scene_js_path.stat().st_size / 1024:7.1f} KB")
        return 0

    f_969_4k = read_frame_4k(9.691)
    p2 = cv2.resize(p4, (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32)
    e2 = cv2.resize(e4, (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32)
    l2 = cv2.resize(l4, (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32)

    frames_cycle_2k, times_cycle = decode_window_2k(2.60, 8.033, 4.0)

    log("[3/7] Extracting lensingContour360, horizon_profile (128), and arch_polar_tex.webp...")
    contour360, arch_profile_64, _ = extract_lensing_contour_360(
        e4.astype(np.float32), f_969_4k.astype(np.float32), l4.astype(np.float32), p4.astype(np.float32),
        cx_bh_4k, cy_bh_4k, slope, intercept_4k,
    )
    arch_polar = build_arch_polar_tex(
        e4.astype(np.float32), contour360, cx_bh_4k, cy_bh_4k, outer_pad_h=0.008
    )
    arch_webp_path = ASSETS_DIR / "arch_polar_tex.webp"
    Image.fromarray(arch_polar, mode="RGB").save(arch_webp_path, format="WEBP", quality=93, method=6)
    arch_js_sz = write_data_url_js(arch_webp_path, ASSETS_DIR / "arch_polar_tex.js", "ARCH_POLAR_DATA_URL", "image/webp")

    horizon_profile = extract_horizon_profile_128(
        e4.astype(np.float32), p4.astype(np.float32), frames_early_2k, times_early, cx_bh_4k, slope, intercept_4k
    )

    log("[4/7] Extracting lower_rays (52-64), outer_glyphs + 11:20 vortex -> glyph_atlas.png, and inner_dots...")
    lower_rays = extract_lower_rays(e2, l2, frames_early_2k, p2, cx_bh_2k, cy_bh_2k)
    outer_glyphs_raw, vortex_sprite, glyph_atlas = extract_outer_glyphs_and_atlas(
        e4=e4,
        l4=l4,
        p4=p4,
        f_085_4k=f_085_4k,
        f_248_4k=f_248_4k,
        frames_early_2k=frames_early_2k,
        times_early=times_early,
        cx_ring_4k=cx_ring_4k,
        cy_ring_4k=cy_ring_4k,
        omega_outer_spec=omega_outer_spec,
        slope=slope,
        intercept_4k=intercept_4k,
        vortex_center_norm=spec["upper_vortex"]["center_norm"],
        vortex_pulse_sec=spec["upper_vortex"]["brightness_pulse"]["dominant_period_sec"],
    )
    glyph_png_path = ASSETS_DIR / "glyph_atlas.png"
    Image.fromarray(glyph_atlas, mode="RGBA").save(glyph_png_path, format="PNG", compress_level=9, optimize=True)
    glyph_js_sz = write_data_url_js(glyph_png_path, ASSETS_DIR / "glyph_atlas.js", "GLYPH_ATLAS_DATA_URL", "image/png")

    inner_dots = extract_inner_dots_v3(
        e2, l2, frames_early_2k, times_early, p2, cx_bh_2k, cy_bh_2k, omega_inner_spec, contour360, slope, intercept_2k
    )

    log("[5/7] Building 1920x1080 ribbon_flow_4k.png (A=255) & sand_density_cdf...")
    rgba_flow, vx_sm, vy_sm, b_u8_2k, sand_cells = build_ribbon_flow_and_density(
        frames_early_2k=frames_early_2k,
        times_early=times_early,
        frames_cycle_2k=frames_cycle_2k,
        times_cycle=times_cycle,
        p2=p2,
        ui_info=ui_info,
        cx_bh=cx_bh_2k,
        cy_bh=cy_bh_2k,
        cx_ring=cx_ring_2k,
        cy_ring=cy_ring_2k,
        contour360=contour360,
        slope=slope,
        intercept_2k=intercept_2k,
        lower_rays=lower_rays,
        outer_glyphs=outer_glyphs_raw,
        inner_dots=inner_dots,
        omega_inner_deg_s=omega_inner_spec,
        vortex_center_norm=spec["upper_vortex"]["center_norm"],
    )
    assert int(rgba_flow[:, :, 3].min()) == 255 and int(rgba_flow[:, :, 3].max()) == 255
    flow_png_path = ASSETS_DIR / "ribbon_flow_4k.png"
    Image.fromarray(rgba_flow, mode="RGBA").save(flow_png_path, format="PNG", compress_level=9, optimize=True)
    flow_js_sz = write_data_url_js(flow_png_path, ASSETS_DIR / "ribbon_flow_4k.js", "RIBBON_FLOW_DATA_URL", "image/png")

    log("[6/7] Building 3840x2160 ribbon_pigment_4k.webp & 1024x1024 impasto_brush_atlas.webp...")
    pigment_4k = build_ribbon_pigment_4k(
        e4=e4,
        f_085_4k=f_085_4k,
        f_248_4k=f_248_4k,
        p4=p4,
        b_u8_2k=b_u8_2k,
        contour360=contour360,
        cx_bh_4k=cx_bh_4k,
        cy_bh_4k=cy_bh_4k,
        cx_ring_4k=cx_ring_4k,
        cy_ring_4k=cy_ring_4k,
        slope=slope,
        intercept_4k=intercept_4k,
        vortex_center_norm=spec["upper_vortex"]["center_norm"],
        outer_glyphs=outer_glyphs_raw,
        inner_dots=inner_dots,
        lower_rays=lower_rays,
    )
    pig_webp_path = ASSETS_DIR / "ribbon_pigment_4k.webp"
    Image.fromarray(pigment_4k, mode="RGB").save(pig_webp_path, format="WEBP", quality=94, method=6)
    pig_js_sz = write_data_url_js(pig_webp_path, ASSETS_DIR / "ribbon_pigment_4k.js", "RIBBON_PIGMENT_DATA_URL", "image/webp")

    impasto_atlas = build_impasto_brush_atlas_4k(pigment_4k)
    imp_webp_path = ASSETS_DIR / "impasto_brush_atlas.webp"
    Image.fromarray(impasto_atlas, mode="RGB").save(imp_webp_path, format="WEBP", quality=92, method=6)
    imp_js_sz = write_data_url_js(imp_webp_path, ASSETS_DIR / "impasto_brush_atlas.js", "IMPASTO_BRUSH_DATA_URL", "image/webp")

    horizon_beam_rgba = build_horizon_beam_4k(
        e4, f_085_4k, f_248_4k, p4, contour360, outer_glyphs_raw,
        cx_bh_4k, cy_bh_4k, cx_ring_4k, cy_ring_4k, slope, intercept_4k, half_h=0.022,
    )
    hb_webp_path = ASSETS_DIR / "horizon_beam_4k.webp"
    Image.fromarray(horizon_beam_rgba, mode="RGBA").save(hb_webp_path, format="WEBP", quality=94, method=6)
    hb_js_sz = write_data_url_js(hb_webp_path, ASSETS_DIR / "horizon_beam_4k.js", "HORIZON_BEAM_DATA_URL", "image/webp")

    lower_fan_rgba, lower_fan_alpha_1024 = build_lower_fan_4k(
        e4, p4, frames_early_2k, times_early, contour360, cx_bh_4k, cy_bh_4k, slope, intercept_4k,
        omega_fan_deg_s=-9.25, b_u8_2k=b_u8_2k,
    )
    fan_webp_path = ASSETS_DIR / "lower_fan_4k.webp"
    Image.fromarray(lower_fan_rgba, mode="RGBA").save(fan_webp_path, format="WEBP", quality=92, method=6)
    fan_js_sz = write_data_url_js(fan_webp_path, ASSETS_DIR / "lower_fan_4k.js", "LOWER_FAN_DATA_URL", "image/webp")

    inner_orbit_rgba = build_inner_orbit_4k(
        e4, f_085_4k, f_248_4k, p4, frames_early_2k, times_early, b_u8_2k,
        contour360, outer_glyphs_raw, lower_fan_alpha_1024,
        cx_bh_4k, cy_bh_4k, cx_ring_4k, cy_ring_4k, slope, intercept_4k, omega_inner_deg_s=-5.25,
    )
    io_webp_path = ASSETS_DIR / "inner_orbit_4k.webp"
    Image.fromarray(inner_orbit_rgba, mode="RGBA").save(io_webp_path, format="WEBP", quality=92, method=6)
    io_js_sz = write_data_url_js(io_webp_path, ASSETS_DIR / "inner_orbit_4k.js", "INNER_ORBIT_DATA_URL", "image/webp")

    log("[7/7] Updating src/data/sceneData.js & rendering analysis/v3_forensics_overlay.png...")
    outer_glyphs_clean = [{k: v for k, v in g.items() if not k.startswith("_")} for g in outer_glyphs_raw]

    # Preserve existing spec and silk_splines verbatim
    scene_data = {
        "spec": existing_scene.get("spec") or build_base_spec(spec),
        "arch_profile": arch_profile_64,
        "lensingContour360": contour360,
        "horizon_profile": horizon_profile,
        "v_max_uv_per_sec": V_MAX_UV_PER_SEC,
        "outer_glyphs": outer_glyphs_clean,
        "vortex_sprite": vortex_sprite,
        "inner_dots": inner_dots,
        "lower_rays": lower_rays,
        "silk_splines": existing_scene.get("silk_splines", []),
        "sand_density_cdf": sand_cells,
        "v3_meta": {
            "omega_outer_deg_s_measured": OMEGA_OUTER_MEASURED,
            "cycle_period_sec": CYCLE_PERIOD_SEC,
            "anchor_t_sec": ANCHOR_T_SEC,
            "flow_size_px": [W2, H2],
            "pigment_size_px": [W_4K, H_4K],
            "impasto_size_px": [1024, 1024],
            "arch_polar_size_px": [2048, 384],
            "arch_polar_row0_is_r_core": False,
            "arch_polar_includes_core": True,
            "arch_polar_outer_pad_h": 0.008,
            "horizon_beam_size_px": [2048, 128],
            "horizon_strip_half_h": 0.022,
            "lower_fan_size_px": [1024, 1024],
            "lower_fan_r_max_h": 512.0 / 2160.0,
            "omega_fan_deg_s_measured": -9.25,
            "inner_orbit_size_px": [1280, 1280],
            "inner_orbit_r_max_h": 640.0 / 2160.0,
            "omega_inner_deg_s_measured": -5.25,
            "glyph_atlas_size_px": [2048, 1024],
            "glyph_atlas_orientation": "source_t1658_screen_upright",
            "sand_grid_dims": [128, 72],
        },
    }
    scene_js = (
        "window.SilverPalace = window.SilverPalace || {};\n"
        f"window.SilverPalace.SCENE_DATA = {json.dumps(scene_data, separators=(',', ':'))};\n"
    )
    scene_js_path.write_text(scene_js, encoding="utf-8")

    overlay = render_v3_forensics_overlay(
        e4=e4,
        contour360=contour360,
        horizon_profile=horizon_profile,
        outer_glyphs=outer_glyphs_clean,
        vortex_sprite=vortex_sprite,
        inner_dots=inner_dots,
        lower_rays=lower_rays,
        rgba_flow=rgba_flow,
        vx_sm=vx_sm,
        vy_sm=vy_sm,
        pigment_4k=pigment_4k,
        glyph_atlas=glyph_atlas,
        impasto_atlas=impasto_atlas,
        arch_polar=arch_polar,
        cx_bh=cx_bh_2k,
        cy_bh=cy_bh_2k,
        cx_ring=cx_ring_2k,
        cy_ring=cy_ring_2k,
        slope=slope,
        intercept_2k=intercept_2k,
    )
    overlay_path = ANALYSIS_DIR / "v3_forensics_overlay.png"
    Image.fromarray(overlay, mode="RGB").save(overlay_path, format="PNG")

    # Summary & validations
    total_new_js = flow_js_sz + pig_js_sz + imp_js_sz + arch_js_sz + glyph_js_sz + hb_js_sz + fan_js_sz + io_js_sz
    spd_4k = np.hypot(vx_sm * 2.0, vy_sm * 2.0)
    def cluster_spd(x0: float, x1: float, y0: float, y1: float) -> float:
        sl = (slice(int(y0 * H2), int(y1 * H2)), slice(int(x0 * W2), int(x1 * W2)))
        m = b_u8_2k[sl] > 40
        return float(np.median(spd_4k[sl][m])) if np.any(m) else 0.0

    log(f"\n=== V3 Extraction Summary ({time.time() - t0:.2f}s) ===")
    log(f"lensingContour360: len={len(contour360)}, top(-90)={contour360[90][3]:.4f}H, bot(+90)={contour360[270][3]:.4f}H, right(0)={contour360[180][3]:.4f}H, left(-180)={contour360[0][3]:.4f}H")
    log(f"horizon_profile: len={len(horizon_profile)}, tip_hw_L={horizon_profile[10][0]:.4f}H, tip_hw_R={horizon_profile[115][0]:.4f}H")
    log(f"outer_glyphs={len(outer_glyphs_clean)} + vortex_sprite, inner_dots={len(inner_dots)}, lower_rays={len(lower_rays)}, sand_cells={len(sand_cells)}")
    log(f"Flow 4K speeds (px/s): UL={cluster_spd(0.10,0.34,0.28,0.48):.1f}, LL={cluster_spd(0.30,0.56,0.53,0.65):.1f}, UR={cluster_spd(0.66,0.96,0.10,0.55):.1f}, S-river={cluster_spd(0.48,0.72,0.56,0.98):.1f}")
    for p, jsz in [
        (flow_png_path, flow_js_sz),
        (pig_webp_path, pig_js_sz),
        (imp_webp_path, imp_js_sz),
        (arch_webp_path, arch_js_sz),
        (glyph_png_path, glyph_js_sz),
        (hb_webp_path, hb_js_sz),
        (fan_webp_path, fan_js_sz),
        (io_webp_path, io_js_sz),
    ]:
        log(f"  {p.name:28s}: {p.stat().st_size / 1024:7.1f} KB | .js = {jsz / 1024:7.1f} KB")
    log(f"  {'sceneData.js':28s}: {scene_js_path.stat().st_size / 1024:7.1f} KB")
    log(f"  {'v3_forensics_overlay.png':28s}: {overlay_path.stat().st_size / 1024:7.1f} KB")
    log(f"Total 5 new .js bundles: {total_new_js / (1024 * 1024):.3f} MB (limit << 12.0 MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
