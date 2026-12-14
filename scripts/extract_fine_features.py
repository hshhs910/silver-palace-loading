# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "opencv-python-headless>=4.10",
#   "numpy>=1.26",
#   "scipy>=1.13",
#   "pillow>=10.4",
# ]
# ///
"""Stream A Forensic Feature Extractor for Silver Palace 4K Live Wallpaper.

Produces:
  1. assets/ribbon_field.png (1920x1080 lossless RGBA PNG, A >= 16 everywhere)
     + assets/ribbon_field.js (window.SilverPalace.RIBBON_FIELD_DATA_URL)
  2. analysis/fine_forensics.json & src/data/sceneData.js
     - Preserves all existing `spec` fields
     - arch_profile (64 angles [-pi, pi))
     - horizon_profile (64 x-samples [0.06, 0.94])
     - outer_glyphs (48-64 items, true 4K radius without artificial shrinking)
     - inner_dots (150-180 items across r_bh in [0.105H, 0.285H], multi-scale)
     - lower_rays (52-64 rays across 4..176 deg, shaft + tip brightness)
     - silk_splines (10 branching splines, 12 control points each)
  3. analysis/fine_features_overlay.png (1920x2160 2-panel diagnostic)
"""

from __future__ import annotations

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


def log(msg: str) -> None:
    print(msg, flush=True)


def load_spec() -> dict[str, Any]:
    with open(ANALYSIS_DIR / "spec.json", "r", encoding="utf-8") as f:
        return json.load(f)


def decode_clean_window_2k(start_sec: float, duration_sec: float, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Decode a UI-free interval at 1920x1080 RGB float32."""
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
    arr = np.frombuffer(res.stdout[: cnt * fb], dtype=np.uint8).reshape((cnt, H2, W2, 3)).astype(np.float32)
    times = start_sec + (np.arange(cnt, dtype=np.float64) + 0.5) / fps
    return arr, times


def rot_around(img: np.ndarray, cx: float, cy: float, angle_deg: float, border: float = 0.0) -> np.ndarray:
    """Rotate image around (cx, cy) by angle_deg (+ = CW in screen coords)."""
    mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    return cv2.warpAffine(
        img,
        mat,
        (img.shape[1], img.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def rgb_lum(arr: np.ndarray) -> np.ndarray:
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def extract_arch_profile(
    e2: np.ndarray,
    l2: np.ndarray,
    p2: np.ndarray,
    cx_bh: float,
    cy_bh: float,
    slope: float,
    intercept_2k: float,
) -> tuple[list[list[float]], np.ndarray]:
    """Extract 64-angle Gargantua arch profile spanning [-PI, PI)."""
    diff_clean = 0.5 * (np.maximum(0.0, e2 - p2) + np.maximum(0.0, l2 - p2))
    diff_lum = rgb_lum(diff_clean)
    clean_lum = 0.5 * (rgb_lum(e2) + rgb_lum(l2))

    # Suppress the 4px-half-height razor horizon beam beyond |dx| > 0.115H
    # so horizontal arch shoulder flare (~0.20H) isn't pulled outward to 0.30H+.
    arch_lum = diff_lum.copy()
    y_beam_x = slope * np.arange(W2, dtype=np.float32) + intercept_2k
    for px in range(W2):
        if abs(px - cx_bh) > 0.115 * H2:
            yb = int(round(float(y_beam_x[px])))
            y_top, y_bot = max(0, yb - 6), min(H2 - 1, yb + 6)
            sh_val = 0.5 * (diff_lum[y_top, px] + diff_lum[y_bot, px])
            y0, y1 = max(0, yb - 4), min(H2, yb + 5)
            arch_lum[y0:y1, px] = np.minimum(arch_lum[y0:y1, px], sh_val)

    thetas_64 = np.linspace(-math.pi, math.pi, 64, endpoint=False)
    rs_grid = np.linspace(0.0, 0.26 * H2, 260)
    arch_profile: list[list[float]] = []

    for th in thetas_64:
        xs_r = np.clip(np.round(cx_bh + rs_grid * math.cos(th)).astype(int), 0, W2 - 1)
        ys_r = np.clip(np.round(cy_bh + rs_grid * math.sin(th)).astype(int), 0, H2 - 1)
        prof_d = ndimage.gaussian_filter1d(arch_lum[ys_r, xs_r], sigma=1.4)
        prof_c = ndimage.gaussian_filter1d(clean_lum[ys_r, xs_r], sigma=1.2)

        i0 = int(np.searchsorted(rs_grid, 0.055 * H2))
        i1 = int(np.searchsorted(rs_grid, 0.095 * H2))
        pk_i = i0 + int(np.argmax(prof_d[i0:i1]))
        r_photon = float(rs_grid[pk_i] / H2)
        pk_val = float(prof_d[pk_i])

        core_thresh = min(82.0, 0.42 * float(prof_c[pk_i]))
        below_core = np.where(prof_c[:pk_i] < core_thresh)[0]
        r_core = float(rs_grid[below_core[-1]] / H2) if len(below_core) else 0.055

        # Distinguish crisp lower rim (+20..+160 deg) vs wide equatorial wings vs upper dome
        sin_th = math.sin(th)
        is_lower = sin_th > 0.22
        is_eq_wing = abs(sin_th) < 0.36
        if is_lower:
            out_thresh = max(46.0, 0.28 * pk_val)
        elif is_eq_wing:
            out_thresh = max(11.5, 0.062 * pk_val)
        else:
            out_thresh = max(14.5, 0.088 * pk_val)

        after = prof_d[pk_i:]
        below_out = np.where(after < out_thresh)[0]
        r_outer = float(rs_grid[pk_i + below_out[0]] / H2) if len(below_out) else float(rs_grid[-1] / H2)
        if is_lower:
            r_outer = min(r_outer, 0.094)

        r_core = float(np.clip(r_core, 0.048, 0.064))
        r_photon = float(np.clip(r_photon, r_core + 0.004, 0.085))
        r_outer = float(np.clip(r_outer, r_photon + 0.004, 0.225))
        b_weight = float(np.clip(pk_val / 225.0, 0.25, 1.35))
        arch_profile.append([r_core, r_photon, r_outer, b_weight])

    ro_smooth = ndimage.gaussian_filter1d(np.array([a[2] for a in arch_profile]), sigma=1.1, mode="wrap")
    for i in range(64):
        arch_profile[i][2] = float(max(arch_profile[i][1] + 0.004, ro_smooth[i]))

    return arch_profile, ro_smooth


def extract_horizon_profile(
    frames_win: np.ndarray,
    times_win: np.ndarray,
    p2: np.ndarray,
    cx_bh: float,
    slope: float,
    intercept_2k: float,
) -> list[list[float]]:
    """Extract 64-point horizon kymograph across x in [0.06, 0.94] over t=1.0..2.4s."""
    sel = (times_win >= 0.98) & (times_win <= 2.42)
    hw_frames = frames_win[sel]
    hw_diffs = np.maximum(0.0, hw_frames - p2[None, :, :, :])
    hw_mean_diff = np.mean(rgb_lum(hw_diffs), axis=0)
    hw_std_t = np.std(rgb_lum(hw_frames), axis=0)
    hw_med_rgb = np.median(hw_frames, axis=0)

    xs_h = np.linspace(0.06, 0.94, 64)
    horizon_profile: list[list[float]] = []

    for xn in xs_h:
        px = int(round(xn * W2))
        yb = slope * px + intercept_2k
        dys = np.arange(-42, 43)
        ys_s = np.clip(np.round(yb + dys).astype(int), 0, H2 - 1)
        prof = hw_mean_diff[ys_s, px]
        c_idx = 42

        local_pk_off = int(np.argmax(prof[c_idx - 4 : c_idx + 5])) - 4
        pk_i = c_idx + local_pk_off
        pk_val = float(prof[pk_i])

        bg_flank = float(np.percentile(np.concatenate([prof[:16], prof[-16:]]), 25))
        prom = max(0.0, pk_val - bg_flank)

        # Inside BH shadow or past beam tips, force minimal width
        if abs(xn - cx_bh / W2) < 0.028 or pk_val < 18.0:
            half_w_norm_h = 0.0012
        else:
            # Smooth profile slightly and measure at 15% prominence to capture wide asymmetric
            # brushstroke flares near the BH equator wings while keeping outer tips razor-thin.
            prof_s = ndimage.gaussian_filter1d(prof, sigma=1.1)
            lvl_15 = bg_flank + max(12.0, 0.15 * prom)
            up_i = pk_i
            while up_i > 0 and prof_s[up_i - 1] >= lvl_15 and prof_s[up_i - 1] <= prof_s[up_i] + 3.5:
                up_i -= 1
            dn_i = pk_i
            while dn_i < len(prof_s) - 1 and prof_s[dn_i + 1] >= lvl_15 and prof_s[dn_i + 1] <= prof_s[dn_i] + 3.5:
                dn_i += 1
            half_w_norm_h = float(np.clip(0.5 * (dn_i - up_i) * 0.65 / H2, 0.0012, 0.022))

        peak_lum_norm = float(np.clip(pk_val / 220.0, 0.0, 1.25))
        rgb_pt = hw_med_rgb[ys_s[pk_i], px]
        warmth = float(np.clip(((rgb_pt[0] - rgb_pt[2]) / 110.0) * 0.5 + 0.5, 0.0, 1.0))
        mot_amp = float(np.clip(np.max(hw_std_t[ys_s[c_idx - 3 : c_idx + 4], px]) / 45.0, 0.0, 1.2))
        horizon_profile.append([half_w_norm_h, peak_lum_norm, warmth, mot_amp])

    return horizon_profile


def extract_outer_glyphs(
    clean_refs: list[tuple[float, np.ndarray]],
    p2: np.ndarray,
    cx_ring: float,
    cy_ring: float,
    omega_outer: float,
    slope: float = 0.00149,
    intercept_2k: float = 1107.4,
) -> list[dict[str, Any]]:
    """Extract 48-64 outer ring glyphs at 2K with true 4K radius, horizon masking & annular typing."""
    yy, xx = np.mgrid[0:H2, 0:W2]
    r_ring = np.hypot(xx - cx_ring, yy - cy_ring)
    th_grid = np.rad2deg(np.arctan2(yy - cy_ring, xx - cx_ring))
    outer_ann = (r_ring >= 0.286 * H2) & (r_ring <= 0.398 * H2)
    lr_arc = outer_ann & (th_grid >= 25.0) & (th_grid <= 68.0)

    y_beam_map = slope * xx + intercept_2k
    horizon_mask = (np.abs(yy - y_beam_map) < 0.015 * H2) & (xx > 0.10 * W2) & (xx < 0.92 * W2)

    all_cands: list[dict[str, Any]] = []
    for ref_idx, (t_val, f2) in enumerate(clean_refs):
        diff_rgb = np.maximum(0.0, f2 - p2)
        diff_lum = rgb_lum(diff_rgb)
        diff_lum[horizon_mask] = 0.0
        bg = cv2.GaussianBlur(diff_lum, (0, 0), sigmaX=18.0)
        sub_w = np.where(lr_arc, 0.54, 0.72)
        hp = np.maximum(0.0, diff_lum - sub_w * bg)
        hp[horizon_mask] = 0.0

        thresh_mask = np.where(lr_arc, hp > 6.5, hp > 9.5)
        g_bin = (thresh_mask & outer_ann).astype(np.uint8)
        g_bin = cv2.morphologyEx(g_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        hp_sm = cv2.GaussianBlur(hp, (0, 0), sigmaX=1.4)
        mx = ndimage.maximum_filter(hp_sm, size=9)
        seed_thresh = np.where(lr_arc, hp > 9.5, hp > 14.0)
        seeds_mask = (hp_sm == mx) & (g_bin > 0) & seed_thresh

        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(g_bin, connectivity=8)
        for lbl in range(1, n_cc):
            x, y, w, h, area = cc_stats[lbl]
            if area < 12 or area > 7500:
                continue
            comp_mask = (cc_lbl == lbl).astype(np.uint8)
            sub_seeds = seeds_mask[y : y + h, x : x + w] & (comp_mask[y : y + h, x : x + w] > 0)
            ys_s, xs_s = np.where(sub_seeds)

            # Split touching beads (e.g., 1:30-5:30 necklace) whenever a clear valley separates local peaks
            if len(xs_s) >= 2 and (area > 180 or max(w, h) > 20):
                valid_seeds: list[tuple[int, int]] = []
                order_s = np.argsort(-hp_sm[y + ys_s, x + xs_s])
                for idx_s in order_s:
                    sx, sy = int(xs_s[idx_s]), int(ys_s[idx_s])
                    ok = True
                    for vx, vy in valid_seeds:
                        d_sv = math.hypot(sx - vx, sy - vy)
                        if d_sv < 8.5:
                            ok = False
                            break
                        ts = np.linspace(0.22, 0.78, 7)
                        mx_pts = np.round(sx + ts * (vx - sx)).astype(int)
                        my_pts = np.round(sy + ts * (vy - sy)).astype(int)
                        line_min = float(np.min(hp_sm[y + my_pts, x + mx_pts]))
                        end_min = min(float(hp_sm[y + sy, x + sx]), float(hp_sm[y + vy, x + vx]))
                        # Require a genuine dark dip between separate pearls (avoids splitting single bullseye rings)
                        if line_min > 0.76 * end_min and d_sv < 18.0:
                            ok = False
                            break
                    if ok:
                        valid_seeds.append((sx, sy))

                if len(valid_seeds) >= 2:
                    yy_sub, xx_sub = np.mgrid[0:h, 0:w]
                    dists = np.stack([np.hypot(xx_sub - vx, yy_sub - vy) for vx, vy in valid_seeds], axis=0)
                    owner = np.argmin(dists, axis=0)
                    sub_parts = []
                    for si in range(len(valid_seeds)):
                        pm_sub = (comp_mask[y : y + h, x : x + w] > 0) & (owner == si)
                        if np.sum(pm_sub) >= 12:
                            full_pm = np.zeros_like(comp_mask)
                            full_pm[y : y + h, x : x + w] = pm_sub.astype(np.uint8)
                            sub_parts.append(full_pm)
                else:
                    sub_parts = [comp_mask]
            else:
                sub_parts = [comp_mask]

            for pm in sub_parts:
                pys, pxs = np.where(pm > 0)
                if len(pxs) < 12:
                    continue
                gx, gy = float(np.mean(pxs)), float(np.mean(pys))
                pw, ph = int(pxs.max() - pxs.min() + 1), int(pys.max() - pys.min() + 1)
                p_area = len(pxs)
                r_g = math.hypot(gx - cx_ring, gy - cy_ring) / H2
                th_at_t = math.degrees(math.atan2(gy - cy_ring, gx - cx_ring))
                th_t0 = ((th_at_t - omega_outer * t_val + 180.0) % 360.0) - 180.0

                pk_lum = float(np.percentile(diff_lum[pys, pxs], 96))
                if pk_lum < 15.0:
                    continue

                # True measured radius from FWHM core extent (no artificial 0.78 shrinking)
                core_vals = diff_lum[pys, pxs]
                half_mask = core_vals >= 0.36 * pk_lum
                if np.sum(half_mask) >= 6:
                    hx, hy = pxs[half_mask], pys[half_mask]
                    hw_px = max(float(hx.max() - hx.min() + 1), float(hy.max() - hy.min() + 1))
                    rad_true = float(0.5 * hw_px / H2)
                else:
                    rad_true = float(0.5 * max(pw, ph) / H2)
                rad_true = float(np.clip(rad_true, 0.004, 0.036))

                _, hier = cv2.findContours(pm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                n_holes = 0
                if hier is not None:
                    for hi in hier[0]:
                        if hi[3] >= 0:
                            n_holes += 1

                fill_ratio = float(p_area) / max(1.0, float(pw * ph))
                aspect = float(max(pw, ph)) / max(1.0, float(min(pw, ph)))

                # Annular radial profile for accurate Pearl / Bullseye / Ring / Vesica / Diamond classification
                rad_px = max(4.0, rad_true * H2)
                d_loc = np.hypot(pxs - gx, pys - gy)
                m_c = d_loc <= 0.30 * rad_px
                m_m = (d_loc > 0.35 * rad_px) & (d_loc <= 0.62 * rad_px)
                m_r = (d_loc > 0.62 * rad_px) & (d_loc <= 1.05 * rad_px)
                center_val = float(np.mean(core_vals[m_c])) if np.any(m_c) else float(diff_lum[max(0, min(H2 - 1, int(round(gy)))), max(0, min(W2 - 1, int(round(gx))))])
                mid_val = float(np.mean(core_vals[m_m])) if np.any(m_m) else center_val
                rim_val = float(np.percentile(core_vals[m_r], 80)) if np.any(m_r) else center_val * 0.5

                if (n_holes >= 1 and center_val > 0.42 * pk_lum) or (
                    center_val > 0.62 * pk_lum
                    and mid_val < 0.72 * min(center_val, rim_val)
                    and rim_val > 0.40 * pk_lum
                    and aspect < 1.55
                ):
                    shape_type = 1
                elif n_holes >= 1 or (center_val < 0.42 * rim_val and rim_val > 0.45 * pk_lum and aspect < 1.50):
                    shape_type = 2
                elif aspect < 1.42 and fill_ratio >= 0.60 and center_val >= 0.68 * pk_lum:
                    shape_type = 0
                elif aspect >= 1.55 and rad_true <= 0.0185:
                    shape_type = 3
                elif 0.50 <= fill_ratio <= 0.70 and aspect < 1.30 and pw >= 8 and ph >= 8:
                    shape_type = 4
                elif fill_ratio < 0.56 and center_val < 0.55 * pk_lum:
                    shape_type = 5
                else:
                    shape_type = 0

                pix_vals = f2[pys, pxs]
                lum_p = rgb_lum(pix_vals)
                top_pix = pix_vals[lum_p >= np.percentile(lum_p, 72)]
                rgb_mean = np.clip(np.mean(top_pix, axis=0) / 255.0, 0.0, 1.0)

                prio = 1.0 if ref_idx == 0 else (0.75 if ref_idx > 1 else 0.40)
                all_cands.append(
                    {
                        "_score": prio * (pk_lum / 195.0) * (0.45 + rad_true * 26.0),
                        "angle_t0_deg": float(th_t0),
                        "radius_norm_h": float(r_g),
                        "size_norm_h": rad_true,
                        "aspect": float(min(2.4, aspect)),
                        "shape_type": int(shape_type),
                        "brightness": float(np.clip(pk_lum / 195.0, 0.22, 1.38)),
                        "rgb": [float(rgb_mean[0]), float(rgb_mean[1]), float(rgb_mean[2])],
                    }
                )

    all_cands.sort(key=lambda g: -g["_score"])
    kept: list[dict[str, Any]] = []
    for g in all_cands:
        too_close = False
        for k in kept:
            d_th = abs(((g["angle_t0_deg"] - k["angle_t0_deg"] + 180.0) % 360.0) - 180.0)
            d_r = abs(g["radius_norm_h"] - k["radius_norm_h"])
            dist_h = math.hypot(0.34 * math.radians(d_th), d_r)
            # Prevent overlapping duplicates and elliptical-drift double detections
            if dist_h < max(0.011, 0.85 * (g["size_norm_h"] + k["size_norm_h"])) or (d_th < 3.6 and d_r < 0.042):
                too_close = True
                break
        if not too_close:
            kept.append(g)
        if len(kept) >= 60:
            break
    for g in kept:
        g.pop("_score", None)
    kept.sort(key=lambda g: g["angle_t0_deg"])
    return kept


def extract_lower_rays(
    e2: np.ndarray,
    l2: np.ndarray,
    frames_win: np.ndarray,
    p2: np.ndarray,
    cx_bh: float,
    cy_bh: float,
) -> list[dict[str, Any]]:
    """Extract 52-64 lower radial fan rays across 4..176 deg with shaft & tip brightness."""
    fan_diff = 0.5 * (np.maximum(0.0, e2 - p2) + np.maximum(0.0, l2 - p2))
    win_diff = np.maximum(0.0, np.mean(frames_win, axis=0) - p2)
    fan_lum = rgb_lum(0.45 * fan_diff + 0.55 * win_diff)

    n_fan_th = 720
    fan_th = np.linspace(4.0, 176.0, n_fan_th)
    fan_rs = np.linspace(0.074 * H2, 0.265 * H2, 210)
    fmx = (cx_bh + fan_rs[None, :] * np.cos(np.deg2rad(fan_th))[:, None]).astype(np.float32)
    fmy = (cy_bh + fan_rs[None, :] * np.sin(np.deg2rad(fan_th))[:, None]).astype(np.float32)
    fan_polar = cv2.remap(fan_lum, fmx, fmy, interpolation=cv2.INTER_LINEAR)

    fan_rel = np.maximum(0.0, fan_polar - np.percentile(fan_polar, 22, axis=0, keepdims=True))
    ray_score = np.percentile(fan_rel, 55, axis=1) + 0.35 * np.percentile(fan_rel, 80, axis=1)
    ray_hp = ray_score - ndimage.gaussian_filter1d(ray_score, sigma=6.0)
    ray_pks, _ = signal.find_peaks(ray_hp, prominence=1.55, distance=7)

    rng_ray = np.random.default_rng(77)
    chosen = sorted(ray_pks, key=lambda idx: -ray_hp[idx])[:62]
    chosen.sort()

    rays_out: list[dict[str, Any]] = []
    for rp in chosen:
        prof = fan_rel[rp]
        last_on = 12
        gap = 0
        for ri, val in enumerate(prof):
            if val > 10.5:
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


def build_ribbon_field(
    frames_win: np.ndarray,
    times_win: np.ndarray,
    e2: np.ndarray,
    l2: np.ndarray,
    p2: np.ndarray,
    cx_bh: float,
    cy_bh: float,
    cx_ring: float,
    cy_ring: float,
    omega_outer: float,
    ro_smooth: np.ndarray,
    slope: float,
    intercept_2k: float,
    outer_glyphs: list[dict[str, Any]],
    lower_rays: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 1920x1080 RGBA ribbon_field (R=envelope, G/B=flow unit tangent, A>=16 warmth)."""
    yy, xx = np.mgrid[0:H2, 0:W2]
    r_bh = np.hypot(xx - cx_bh, yy - cy_bh)
    th_bh = np.arctan2(yy - cy_bh, xx - cx_bh)
    r_ring = np.hypot(xx - cx_ring, yy - cy_ring)
    y_beam_map = slope * xx + intercept_2k

    win_lums = rgb_lum(frames_win)
    med_rgb = np.median(frames_win, axis=0)

    # Per-frame outer glyph & compact-dot masking BEFORE temporal aggregation so rotating beads
    # never smear into fake arcs while narrow elongated ribbons (ul_main_braid, lower_underloop, s_river)
    # remain 100% intact!
    ring_zone = ((r_ring >= 0.278 * H2) & (r_ring <= 0.408 * H2)) | ((r_bh >= 0.165 * H2) & (r_bh <= 0.290 * H2))
    all_rf_frames = [(float(times_win[i]), frames_win[i], True) for i in range(len(frames_win))] + [(16.970, l2, False)]
    all_val_clean: list[np.ndarray] = []
    l2_clean = np.zeros((H2, W2), dtype=np.float32)

    for t_val, f2, in_win in all_rf_frames:
        df = np.maximum(0.0, f2 - p2)
        vt = np.maximum(rgb_lum(df), 0.78 * np.max(df, axis=2))

        # 1) Exact outer_glyphs positions at this timestamp t_val
        g_mask_t = np.zeros((H2, W2), dtype=np.uint8)
        for g in outer_glyphs:
            th = math.radians(g["angle_t0_deg"] + omega_outer * t_val)
            gx = cx_ring + g["radius_norm_h"] * H2 * math.cos(th)
            gy = cy_ring + g["radius_norm_h"] * H2 * math.sin(th)
            rg_px = max(5.0, g["size_norm_h"] * H2 * 1.48)
            cv2.circle(g_mask_t, (int(round(gx)), int(round(gy))), int(math.ceil(rg_px)), 255, -1)

        # 2) Only compact isolated inner dots / uncaptured beads inside ring_zone (NEVER elongated ribbons!)
        vt_bg = cv2.GaussianBlur(vt, (0, 0), sigmaX=9.0)
        cand_spots = (((vt - vt_bg) > 14.0) & ring_zone & (g_mask_t == 0)).astype(np.uint8)
        n_sp, sp_lbl, sp_st, _ = cv2.connectedComponentsWithStats(cand_spots, connectivity=8)
        compact_mask = np.zeros((H2, W2), dtype=np.uint8)
        for ls in range(1, n_sp):
            _, _, w_s, h_s, area_s = sp_st[ls]
            asp_s = max(w_s, h_s) / max(1, min(w_s, h_s))
            if 4 <= area_s <= 450 and asp_s <= 2.4:
                compact_mask[sp_lbl == ls] = 255
        compact_mask = cv2.dilate(compact_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

        spot_mask_t = np.maximum(g_mask_t, compact_mask)
        vt_u8 = np.clip(np.round(vt), 0, 255).astype(np.uint8)
        vt_inp = cv2.inpaint(vt_u8, spot_mask_t, inpaintRadius=7, flags=cv2.INPAINT_TELEA).astype(np.float32)
        alpha_m = cv2.GaussianBlur((spot_mask_t > 0).astype(np.float32), (0, 0), sigmaX=1.8)
        vt_clean = vt * (1.0 - alpha_m) + vt_inp * alpha_m
        if in_win:
            all_val_clean.append(vt_clean)
        else:
            l2_clean = vt_clean

    val_stack_clean = np.stack(all_val_clean, axis=0)
    diff_med = np.median(val_stack_clean, axis=0)
    diff_p75 = np.percentile(val_stack_clean, 75, axis=0)
    std_clean = np.std(val_stack_clean, axis=0)
    rng_clean = np.percentile(val_stack_clean, 92, axis=0) - np.percentile(val_stack_clean, 10, axis=0)

    # Dilate glyph-free t=16.970s by 15px before gating ring_zone so waving silk threads stay 100% intact
    # while isolated bead remnants (which moved 90-136 deg away!) are zeroed out cleanly.
    l2_dil = cv2.dilate(l2_clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    l2_env = cv2.GaussianBlur(l2_dil, (0, 0), sigmaX=3.5) * 1.40
    sky_sig = 0.55 * diff_p75 + 0.45 * diff_med
    sky_sig = np.where(ring_zone & (yy < int(0.62 * H2)), np.minimum(sky_sig, np.maximum(l2_env, diff_med * 0.65)), sky_sig)

    # Smooth feathered bottom S-river (y > 0.56H, x: 0.46..0.77): zero hard rectangle seams!
    def smoothstep(edge0: float, edge1: float, x_arr: np.ndarray) -> np.ndarray:
        t_v = np.clip((x_arr - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
        return t_v * t_v * (3.0 - 2.0 * t_v)

    corridor_w = (
        smoothstep(0.53 * H2, 0.59 * H2, yy.astype(np.float32))
        * smoothstep(0.45 * W2, 0.50 * W2, xx.astype(np.float32))
        * (1.0 - smoothstep(0.73 * W2, 0.78 * W2, xx.astype(np.float32)))
        * smoothstep(0.22 * H2, 0.27 * H2, r_bh.astype(np.float32))
    )
    std_t_raw = np.std(win_lums, axis=0)
    river_mot_src = np.minimum(std_t_raw, std_clean * 1.4 + 3.0) * corridor_w
    hull_bin = cv2.morphologyEx(
        (river_mot_src > 4.6).astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    )
    n_hc, lbl_hc, st_hc, _ = cv2.connectedComponentsWithStats((hull_bin > 0).astype(np.uint8), connectivity=8)
    hull_keep = np.zeros_like(hull_bin, dtype=np.float32)
    for lh in range(1, n_hc):
        if st_hc[lh, cv2.CC_STAT_AREA] >= 350:
            hull_keep[lbl_hc == lh] = 1.0
    mot_hull = cv2.GaussianBlur(hull_keep, (0, 0), sigmaX=5.0) * corridor_w

    hsv_med = cv2.cvtColor(np.clip(med_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    blue_gold = np.maximum(
        np.maximum(0.0, med_rgb[:, :, 2] - 0.55 * med_rgb[:, :, 0]),
        np.maximum(0.0, 0.5 * (med_rgb[:, :, 0] + med_rgb[:, :, 1]) - 0.65 * med_rgb[:, :, 2]),
    )
    river_struct = np.clip(hsv_med[:, :, 1] / 135.0, 0.0, 1.0) * 0.45 + np.clip(blue_gold / 95.0, 0.0, 1.0) * 0.55
    s_river_sig = mot_hull * np.maximum(rng_clean * 1.20, river_struct * 72.0)

    # Zero out static mosaic & static_plate bottom patch seam below y=0.60H outside the S-river motion hull
    y_bot_fade = smoothstep(0.58 * H2, 0.65 * H2, yy.astype(np.float32))
    bot_motion_gate = np.clip((std_clean - 3.0) / 4.0, 0.0, 1.0)
    sky_gated = sky_sig * (1.0 - y_bot_fade * (1.0 - bot_motion_gate))
    raw_env = np.maximum(sky_gated * (1.0 - 0.55 * y_bot_fade * corridor_w), s_river_sig)
    raw_env[(xx < 0.45 * W2) & (yy > 0.66 * H2)] = 0.0

    # Mask OUT 1: BH core/arch (r_bh < 0.165H AND arch outer contour)
    th_idx_full = np.mod(np.round((th_bh + math.pi) / (2 * math.pi) * 64.0).astype(int), 64)
    ro_full = ro_smooth[th_idx_full] * H2
    arch_excl_r = np.maximum(0.165 * H2, ro_full + 0.004 * H2)
    bh_arch_fade = np.clip((r_bh - arch_excl_r) / (0.012 * H2), 0.0, 1.0)
    raw_env *= bh_arch_fade

    # Mask OUT 2: Horizontal horizon strip (|y - y_beam| < 0.015H)
    horiz_span = (xx >= 0.10 * W2) & (xx <= 0.93 * W2)
    horiz_dist = np.abs(yy - y_beam_map)
    horiz_keep = np.where(horiz_span, np.clip((horiz_dist - 0.015 * H2) / (0.006 * H2), 0.0, 1.0), 1.0)
    raw_env *= horiz_keep

    # Mask OUT 3: Lower radial fan rays via clean inpainting (zeroes rays over sky without cutting scars in S-river)
    ray_mask = np.zeros((H2, W2), dtype=np.uint8)
    for r_item in lower_rays:
        th = math.radians(r_item["angle_deg"])
        dx_u, dy_u = math.cos(th), math.sin(th)
        r_proj = (xx - cx_bh) * dx_u + (yy - cy_bh) * dy_u
        d_perp = np.abs((xx - cx_bh) * (-dy_u) + (yy - cy_bh) * dx_u)
        on_ray = (r_proj >= 0.165 * H2) & (r_proj <= r_item["r_end_norm_h"] * H2 + 4.0) & (d_perp < 2.2)
        ray_mask[on_ray] = 255
    raw_u8_ray = np.clip(np.round(raw_env), 0, 255).astype(np.uint8)
    raw_env = cv2.inpaint(raw_u8_ray, ray_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA).astype(np.float32)

    # Also build glyph exclusion mask for optical flow confidence weighting
    glyph_inpaint_mask = np.zeros((H2, W2), dtype=np.uint8)
    for g in outer_glyphs:
        for t_g in [1.15, 1.658, 2.15]:
            th = math.radians(g["angle_t0_deg"] + omega_outer * t_g)
            gx = cx_ring + g["radius_norm_h"] * H2 * math.cos(th)
            gy = cy_ring + g["radius_norm_h"] * H2 * math.sin(th)
            rg_px = max(4.0, g["size_norm_h"] * H2 * 1.20)
            cv2.circle(glyph_inpaint_mask, (int(round(gx)), int(round(gy))), int(math.ceil(rg_px)), 255, -1)

    # Clean tiny background star specks (< 65 px) while keeping subtle tendrils (ul_top_branch, ur_inner_tendril, ur_sweep)
    env_clean = np.maximum(0.0, raw_env - 4.8)
    bin_cc = (env_clean > 5.0).astype(np.uint8)
    n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(bin_cc, connectivity=8)
    keep_cc = np.zeros_like(bin_cc)
    for l in range(1, n_cc):
        if st_cc[l, cv2.CC_STAT_AREA] >= 55:
            keep_cc[lbl_cc == l] = 1
    keep_soft = cv2.GaussianBlur(keep_cc.astype(np.float32), (0, 0), sigmaX=2.2)
    env_clean *= np.clip(keep_soft * 1.45, 0.0, 1.0)

    # Apply gentle tone compression (gamma 0.72) so faint gossamer tendrils (ur_inner_tendril, ul_vortex_arc)
    # and bright ivory crests both have clean dynamic range in [0..255]
    nz = env_clean[env_clean > 6.0]
    r_scale = float(np.percentile(nz, 98.5)) if len(nz) else 100.0
    r_norm = np.clip(env_clean / max(45.0, r_scale), 0.0, 1.0)
    R_f = np.power(r_norm, 0.72) * 255.0
    R_u8 = np.clip(np.round(R_f), 0, 255).astype(np.uint8)

    # Farneback optical flow across t=1.0..2.0s every 0.1s
    flow_sel = (times_win >= 0.98) & (times_win <= 2.05)
    flow_frames = frames_win[flow_sel]
    grays = [cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for f in flow_frames]
    fxs, fys = [], []
    for i in range(len(grays) - 1):
        fl = cv2.calcOpticalFlowFarneback(
            grays[i],
            grays[i + 1],
            None,
            pyr_scale=0.5,
            levels=4,
            winsize=25,
            iterations=4,
            poly_n=7,
            poly_sigma=1.5,
            flags=0,
        )
        fxs.append(fl[:, :, 0])
        fys.append(fl[:, :, 1])
    fx_med = np.median(np.stack(fxs, axis=0), axis=0)
    fy_med = np.median(np.stack(fys, axis=0), axis=0)

    spd = np.hypot(fx_med, fy_med)
    # Exclude glyph centers from contaminating flow directions inside ribbons
    non_glyph = (glyph_inpaint_mask == 0).astype(np.float32)
    flow_w = (R_f / 255.0) * non_glyph * np.clip((spd - 0.12) / 1.4, 0.0, 1.0)
    reliable = (flow_w > 0.10) & (spd > 0.22)
    if np.any(reliable):
        _, indices = ndimage.distance_transform_edt(~reliable, return_indices=True)
        fx_ext = fx_med[indices[0], indices[1]]
        fy_ext = fy_med[indices[0], indices[1]]
    else:
        fx_ext = fx_med
        fy_ext = fy_med
    fx_sm = cv2.GaussianBlur(fx_ext.astype(np.float32), (0, 0), sigmaX=12.0)
    fy_sm = cv2.GaussianBlur(fy_ext.astype(np.float32), (0, 0), sigmaX=12.0)
    mag_sm = np.hypot(fx_sm, fy_sm)
    tx = np.where(mag_sm > 1e-5, fx_sm / np.maximum(mag_sm, 1e-5), 1.0)
    ty = np.where(mag_sm > 1e-5, fy_sm / np.maximum(mag_sm, 1e-5), 0.0)
    G_u8 = np.clip(np.round((tx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    B_u8 = np.clip(np.round((ty * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    # Warmth/impasto ivory ridge weight (A >= 16 everywhere!), inpainting outer glyphs out of med_rgb first
    med_rgb_clean = cv2.inpaint(
        np.clip(med_rgb, 0, 255).astype(np.uint8),
        glyph_inpaint_mask,
        inpaintRadius=8,
        flags=cv2.INPAINT_TELEA,
    ).astype(np.float32)
    lum_m = rgb_lum(med_rgb_clean) / 255.0
    rb_m = (med_rgb_clean[:, :, 0] - med_rgb_clean[:, :, 2]) / 255.0
    w_rb = np.clip((rb_m + 0.24) / 0.38, 0.0, 1.0)
    w_lum = np.clip((lum_m - 0.16) / 0.60, 0.0, 1.0)
    warmth = np.clip(
        0.55 * (w_rb * w_rb * (3.0 - 2.0 * w_rb)) + 0.45 * (w_lum * w_lum * (3.0 - 2.0 * w_lum)),
        0.0,
        1.0,
    )
    A_u8 = np.clip(np.round(warmth * 255.0), 16, 255).astype(np.uint8)

    rgba = np.stack([R_u8, G_u8, B_u8, A_u8], axis=2)
    return rgba, R_f, tx, ty, warmth


def extract_inner_dots(
    e2: np.ndarray,
    l2: np.ndarray,
    frames_win: np.ndarray,
    times_win: np.ndarray,
    p2: np.ndarray,
    cx_bh: float,
    cy_bh: float,
    omega_inner: float,
    ro_smooth: np.ndarray,
    slope: float,
    intercept_2k: float,
    ribbon_env_2k: np.ndarray,
) -> list[dict[str, Any]]:
    """Extract 150-180 multi-scale inner dots & inlaid diamonds across r_bh in [0.105H, 0.285H]."""
    rad_crop = int(math.ceil(0.31 * H2))
    x_c0, x_c1 = int(cx_bh) - rad_crop, int(cx_bh) + rad_crop
    y_c0, y_c1 = int(cy_bh) - rad_crop, int(cy_bh) + rad_crop
    cw, ch = x_c1 - x_c0, y_c1 - y_c0
    cx_c, cy_c = cx_bh - x_c0, cy_bh - y_c0

    yy_c, xx_c = np.mgrid[0:ch, 0:cw]
    r_c = np.hypot(xx_c - cx_c, yy_c - cy_c)
    th_c = np.arctan2(yy_c - cy_c, xx_c - cx_c)
    th_idx_c = np.mod(np.round((th_c + math.pi) / (2.0 * math.pi) * 64.0).astype(int), 64)
    ro_c = ro_smooth[th_idx_c] * H2

    silk_crop = ribbon_env_2k[y_c0:y_c1, x_c0:x_c1]
    silk_mask_c = cv2.dilate((silk_crop > 26.0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0

    y_b_crop = slope * (xx_c + x_c0) + intercept_2k - y_c0
    horizon_mask_c = np.abs(yy_c - y_b_crop) < 0.014 * H2
    arch_mask_c = r_c < (ro_c + 0.010 * H2)
    excl_c = horizon_mask_c | arch_mask_c | silk_mask_c

    # Polar radial-spoke suppression so lower fan rays NEVER turn into rows of fake dots
    n_pol_th, n_pol_r = 720, 240
    pol_ths = np.linspace(-math.pi, math.pi, n_pol_th, endpoint=False)
    pol_rs = np.linspace(0.08 * H2, 0.305 * H2, n_pol_r)
    pmx = (cx_c + pol_rs[None, :] * np.cos(pol_ths)[:, None]).astype(np.float32)
    pmy = (cy_c + pol_rs[None, :] * np.sin(pol_ths)[:, None]).astype(np.float32)
    r_norm_pol = ((r_c - 0.08 * H2) / (0.305 * H2 - 0.08 * H2) * (n_pol_r - 1)).astype(np.float32)
    th_norm_pol = (((th_c + math.pi) / (2.0 * math.pi)) * n_pol_th).astype(np.float32)

    def suppress_radial_spokes(lum_crop: np.ndarray) -> np.ndarray:
        pol = cv2.remap(lum_crop, pmx, pmy, cv2.INTER_LINEAR)
        pol_rad_med = ndimage.median_filter(pol, size=(1, 25))
        pol_bg = cv2.GaussianBlur(pol, (0, 0), sigmaX=7.0, sigmaY=7.0)
        pol_clean = np.maximum(0.0, pol - np.maximum(pol_rad_med, pol_bg))
        pol_pad = np.vstack([pol_clean, pol_clean[:1]])
        return cv2.remap(pol_pad, r_norm_pol, th_norm_pol, cv2.INTER_LINEAR)

    def crop_rot(arr: np.ndarray, angle_deg: float) -> np.ndarray:
        mat = cv2.getRotationMatrix2D((cx_c, cy_c), -angle_deg, 1.0)
        return cv2.warpAffine(arr, mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    p_crop = p2[y_c0:y_c1, x_c0:x_c1]
    win_indices = np.linspace(0, len(frames_win) - 1, 7, dtype=int)
    in_samples = [(1.658, e2)] + [(float(times_win[i]), frames_win[i]) for i in win_indices]

    derot_win = []
    derot_rgb_win = []
    for t_val, f2 in in_samples:
        fc = f2[y_c0:y_c1, x_c0:x_c1]
        dc = np.maximum(0.0, fc - p_crop)
        lc = rgb_lum(dc)
        lc[excl_c] = 0.0
        dots_only = suppress_radial_spokes(lc)
        dots_only[excl_c] = 0.0
        derot_win.append(crop_rot(dots_only, -omega_inner * t_val))
        derot_rgb_win.append(crop_rot(fc, -omega_inner * t_val))

    in_med_win = np.median(np.stack(derot_win, axis=0), axis=0)
    rgb_win_med = np.median(np.stack(derot_rgb_win, axis=0), axis=0)

    # Also process clean late t=16.970s (rotated -136 deg so hidden/dim sectors are revealed)
    fc_l = l2[y_c0:y_c1, x_c0:x_c1]
    dc_l = np.maximum(0.0, fc_l - p_crop)
    lc_l = rgb_lum(dc_l)
    lc_l[excl_c] = 0.0
    dots_l = suppress_radial_spokes(lc_l)
    dots_l[excl_c] = 0.0
    in_late = crop_rot(dots_l, -omega_inner * 16.970)
    rgb_late = crop_rot(fc_l, -omega_inner * 16.970)

    ann_c = (r_c >= 0.105 * H2) & (r_c <= 0.285 * H2)
    rad166 = math.radians(omega_inner * 1.658)

    cands: list[dict[str, Any]] = []
    # Multi-scale candidate extraction: coarse (size=9) + fine (size=5) on window + late
    for src_map, src_rgb, min_thr, weight_s in [
        (in_med_win, rgb_win_med, 2.8, 1.0),
        (derot_win[0], derot_rgb_win[0], 7.0, 0.96),
        (in_late, rgb_late, 5.5, 0.88),
    ]:
        for k_sz in [9, 5]:
            mx = ndimage.maximum_filter(src_map, size=k_sz)
            ys_d, xs_d = np.where((src_map == mx) & (src_map > min_thr) & ann_c)
            for y, x in zip(ys_d, xs_d):
                dx0, dy0 = float(x) - cx_c, float(y) - cy_c
                rx = int(round(cx_c + dx0 * math.cos(rad166) - dy0 * math.sin(rad166)))
                ry = int(round(cy_c + dx0 * math.sin(rad166) + dy0 * math.cos(rad166)))
                if not (0 <= rx < cw and 0 <= ry < ch) or excl_c[ry, rx]:
                    continue

                patch = src_map[max(0, y - 6) : min(ch, y + 7), max(0, x - 6) : min(cw, x + 7)]
                pk_loc = float(np.max(patch))
                sub_bin = (patch > 0.35 * pk_loc).astype(np.uint8)
                area_d = int(np.sum(sub_bin))
                if area_d < 2 or area_d > 150:
                    continue
                pys_s, pxs_s = np.where(sub_bin > 0)
                bw_d = max(1, int(pxs_s.max() - pxs_s.min() + 1))
                bh_d = max(1, int(pys_s.max() - pys_s.min() + 1))
                if max(bw_d, bh_d) / min(bw_d, bh_d) > 2.2:
                    continue
                fill_r = float(area_d) / float(bw_d * bh_d)
                sh_t = 4 if (fill_r < 0.68 and max(bw_d, bh_d) >= 5) else 0
                rad_d = float(np.clip(math.sqrt(area_d / math.pi) / H2, 0.0020, 0.0115))
                rgb_d = np.clip(src_rgb[y, x] / 255.0, 0.0, 1.0)
                cands.append(
                    {
                        "px": float(x),
                        "py": float(y),
                        "score": float(src_map[y, x] * weight_s),
                        "angle_t0_deg": float(math.degrees(math.atan2(dy0, dx0))),
                        "radius_norm_h": float(math.hypot(dx0, dy0) / H2),
                        "size_norm_h": rad_d,
                        "shape_type": int(sh_t),
                        "brightness": float(np.clip(pk_loc / 160.0, 0.22, 1.30)),
                        "rgb": [float(rgb_d[0]), float(rgb_d[1]), float(rgb_d[2])],
                    }
                )

    cands.sort(key=lambda d: -d["score"])
    kept: list[dict[str, Any]] = []
    for d in cands:
        if all(math.hypot(d["px"] - k["px"], d["py"] - k["py"]) >= 7.2 for k in kept):
            kept.append(d)
        if len(kept) >= 172:
            break

    for d in kept:
        d.pop("px", None)
        d.pop("py", None)
        d.pop("score", None)
    kept.sort(key=lambda d: d["angle_t0_deg"])
    return kept


def extract_silk_splines(spec: dict[str, Any], ribbon_env_2k: np.ndarray) -> list[dict[str, Any]]:
    """Extract 10 branching silk splines (12 control points each) snapped to real ridge peaks."""
    rib_smooth = cv2.GaussianBlur(ribbon_env_2k, (0, 0), sigmaX=7.5)

    def snap_guide_spline(anchors: list[tuple[float, float]], default_w: float, search_r_n: float = 0.035) -> list[list[float]]:
        anc = np.array(anchors, dtype=np.float64)
        diffs = np.diff(anc, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        t_eval = np.linspace(0.0, cum[-1], 12)
        xs = np.interp(t_eval, cum, anc[:, 0])
        ys = np.interp(t_eval, cum, anc[:, 1])

        pts: list[list[float]] = []
        sr_x = int(search_r_n * W2)
        sr_y = int(search_r_n * H2)
        for i in range(12):
            cx_i = int(np.clip(round(xs[i] * W2), 0, W2 - 1))
            cy_i = int(np.clip(round(ys[i] * H2), 0, H2 - 1))
            x0, x1 = max(0, cx_i - sr_x), min(W2, cx_i + sr_x + 1)
            y0, y1 = max(0, cy_i - sr_y), min(H2, cy_i + sr_y + 1)
            patch = rib_smooth[y0:y1, x0:x1]
            pk_val = float(np.max(patch)) if patch.size else 0.0
            if pk_val > 14.0:
                py_rel, px_rel = np.unravel_index(np.argmax(patch), patch.shape)
                xn = 0.40 * xs[i] + 0.60 * ((x0 + px_rel) / W2)
                yn = 0.40 * ys[i] + 0.60 * ((y0 + py_rel) / H2)
                inten = float(np.clip(pk_val / 135.0, 0.38, 1.30))
            else:
                xn, yn = float(xs[i]), float(ys[i])
                inten = 0.48
            pts.append([float(xn), float(yn), default_w, inten])

        xs_s = ndimage.gaussian_filter1d([p[0] for p in pts], sigma=0.85, mode="nearest")
        ys_s = ndimage.gaussian_filter1d([p[1] for p in pts], sigma=0.85, mode="nearest")
        for i in range(12):
            pts[i][0] = float(np.clip(xs_s[i], 0.0, 1.0))
            pts[i][1] = float(np.clip(ys_s[i], 0.0, 1.0))
        return pts

    # Order 5 main sweeps first for seamless backward compatibility with existing 5-spline shader,
    # followed by the 5 branching tributaries (all 10 required names present!).
    splines = [
        {
            "name": "ul_main_braid",
            "flow_speed_norm": spec["silk_ribbons"][0]["speed_norm_width_per_sec"],
            "pulse_period_sec": spec["silk_ribbons"][0]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.115, 0.345), (0.185, 0.352), (0.255, 0.392), (0.320, 0.460), (0.378, 0.538), (0.422, 0.592)],
                default_w=0.024,
            ),
        },
        {
            "name": "ul_vortex_arc",
            "flow_speed_norm": 0.032,
            "pulse_period_sec": spec["upper_vortex"]["brightness_pulse"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.436, 0.172), (0.375, 0.122), (0.295, 0.068), (0.220, 0.095), (0.195, 0.188), (0.200, 0.295)],
                default_w=0.016,
                search_r_n=0.024,
            ),
        },
        {
            "name": "lower_underloop",
            "flow_speed_norm": spec["silk_ribbons"][1]["speed_norm_width_per_sec"],
            "pulse_period_sec": spec["silk_ribbons"][1]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.282, 0.525), (0.352, 0.562), (0.415, 0.605), (0.488, 0.622), (0.562, 0.605), (0.628, 0.576)],
                default_w=0.022,
            ),
        },
        {
            "name": "s_river_core",
            "flow_speed_norm": spec["silk_ribbons"][3]["speed_norm_width_per_sec"],
            "pulse_period_sec": spec["silk_ribbons"][3]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.612, 0.990), (0.568, 0.892), (0.562, 0.785), (0.598, 0.692), (0.658, 0.620), (0.736, 0.554)],
                default_w=0.030,
            ),
        },
        {
            "name": "ur_outer_sweep",
            "flow_speed_norm": spec["silk_ribbons"][2]["speed_norm_width_per_sec"],
            "pulse_period_sec": spec["silk_ribbons"][2]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.728, 0.556), (0.812, 0.512), (0.888, 0.425), (0.935, 0.302), (0.932, 0.165), (0.862, 0.025)],
                default_w=0.024,
            ),
        },
        {
            "name": "ul_top_branch_1",
            "flow_speed_norm": 0.048,
            "pulse_period_sec": spec["silk_ribbons"][0]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.060, 0.048), (0.092, 0.145), (0.128, 0.240), (0.168, 0.312), (0.212, 0.352)],
                default_w=0.018,
            ),
        },
        {
            "name": "ul_top_branch_2",
            "flow_speed_norm": 0.045,
            "pulse_period_sec": spec["silk_ribbons"][0]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.008, 0.392), (0.060, 0.362), (0.115, 0.348), (0.172, 0.348)],
                default_w=0.017,
            ),
        },
        {
            "name": "ul_left_lower_branch",
            "flow_speed_norm": 0.036,
            "pulse_period_sec": spec["silk_ribbons"][0]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.018, 0.518), (0.056, 0.432), (0.108, 0.382), (0.172, 0.356)],
                default_w=0.015,
            ),
        },
        {
            "name": "s_river_west",
            "flow_speed_norm": spec["silk_ribbons"][3]["speed_norm_width_per_sec"] * 0.92,
            "pulse_period_sec": spec["silk_ribbons"][3]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.525, 0.990), (0.506, 0.892), (0.520, 0.795), (0.556, 0.712), (0.612, 0.642)],
                default_w=0.022,
            ),
        },
        {
            "name": "ur_inner_tendril",
            "flow_speed_norm": 0.022,
            "pulse_period_sec": spec["silk_ribbons"][2]["luminance_wave"]["dominant_period_sec"],
            "points": snap_guide_spline(
                [(0.646, 0.055), (0.680, 0.135), (0.718, 0.225), (0.746, 0.308), (0.762, 0.382)],
                default_w=0.014,
                search_r_n=0.025,
            ),
        },
    ]

    for sp in splines:
        pts = np.array(sp["points"])
        sp["aabb_norm"] = [
            float(max(0.0, np.min(pts[:, 0]) - 0.08)),
            float(max(0.0, np.min(pts[:, 1]) - 0.09)),
            float(min(1.0, np.max(pts[:, 0]) + 0.08)),
            float(min(1.0, np.max(pts[:, 1]) + 0.09)),
        ]
    return splines


def render_diagnostic_overlay(
    e2: np.ndarray,
    cx_bh: float,
    cy_bh: float,
    cx_ring: float,
    cy_ring: float,
    omega_outer: float,
    omega_inner: float,
    slope: float,
    intercept_2k: float,
    arch_profile: list[list[float]],
    horizon_profile: list[list[float]],
    outer_glyphs: list[dict[str, Any]],
    inner_dots: list[dict[str, Any]],
    lower_rays: list[dict[str, Any]],
    silk_splines: list[dict[str, Any]],
    rgba: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    warmth: np.ndarray,
) -> np.ndarray:
    """Render 1920x2160 2-panel diagnostic: Top=overlay on t=1.658s, Bottom=ribbon_field + quiver + warmth."""
    top = np.clip(e2, 0, 255).astype(np.uint8).copy()

    # 1. Arch profile (outer & photon)
    thetas = np.linspace(-math.pi, math.pi, 64, endpoint=False)
    pts_core, pts_pho, pts_out = [], [], []
    for i, th in enumerate(thetas):
        rc, rp, ro, _ = arch_profile[i]
        pts_core.append((int(round(cx_bh + rc * H2 * math.cos(th))), int(round(cy_bh + rc * H2 * math.sin(th)))))
        pts_pho.append((int(round(cx_bh + rp * H2 * math.cos(th))), int(round(cy_bh + rp * H2 * math.sin(th)))))
        pts_out.append((int(round(cx_bh + ro * H2 * math.cos(th))), int(round(cy_bh + ro * H2 * math.sin(th)))))
    cv2.polylines(top, [np.array(pts_core)], True, (180, 120, 255), 1)
    cv2.polylines(top, [np.array(pts_pho)], True, (255, 220, 60), 1)
    cv2.polylines(top, [np.array(pts_out)], True, (0, 255, 180), 2)

    # 2. Horizon profile bounds
    xs_h = np.linspace(0.06, 0.94, 64)
    pts_hu, pts_hd = [], []
    for i, xn in enumerate(xs_h):
        px = int(round(xn * W2))
        yb = slope * px + intercept_2k
        hw_px = horizon_profile[i][0] * H2
        pts_hu.append((px, int(round(yb - hw_px))))
        pts_hd.append((px, int(round(yb + hw_px))))
    cv2.polylines(top, [np.array(pts_hu)], False, (255, 110, 200), 1)
    cv2.polylines(top, [np.array(pts_hd)], False, (255, 110, 200), 1)

    # 3. Outer glyphs at t=1.658s
    for g in outer_glyphs:
        th = math.radians(g["angle_t0_deg"] + omega_outer * 1.658)
        gx = int(round(cx_ring + g["radius_norm_h"] * H2 * math.cos(th)))
        gy = int(round(cy_ring + g["radius_norm_h"] * H2 * math.sin(th)))
        rad = max(3, int(round(g["size_norm_h"] * H2)))
        cv2.circle(top, (gx, gy), rad, (46, 213, 115), 2)

    # 4. Inner dots at t=1.658s
    for d in inner_dots:
        th = math.radians(d["angle_t0_deg"] + omega_inner * 1.658)
        dx = int(round(cx_bh + d["radius_norm_h"] * H2 * math.cos(th)))
        dy = int(round(cy_bh + d["radius_norm_h"] * H2 * math.sin(th)))
        rad = max(2, int(round(d["size_norm_h"] * H2)))
        color = (255, 140, 220) if d["shape_type"] == 4 else (90, 210, 255)
        cv2.circle(top, (dx, dy), rad, color, 1)

    # 5. Lower rays
    for r_item in lower_rays:
        th = math.radians(r_item["angle_deg"])
        x0 = int(round(cx_bh + r_item["r_start_norm_h"] * H2 * math.cos(th)))
        y0 = int(round(cy_bh + r_item["r_start_norm_h"] * H2 * math.sin(th)))
        x1 = int(round(cx_bh + r_item["r_end_norm_h"] * H2 * math.cos(th)))
        y1 = int(round(cy_bh + r_item["r_end_norm_h"] * H2 * math.sin(th)))
        cv2.line(top, (x0, y0), (x1, y1), (255, 218, 121), 1)
        cv2.circle(top, (x1, y1), 2, (255, 180, 60), -1)

    # 6. 10 branching silk splines
    palette = [
        (24, 220, 255),
        (255, 120, 90),
        (80, 255, 170),
        (255, 215, 70),
        (190, 130, 255),
        (100, 240, 255),
        (255, 160, 120),
        (140, 255, 120),
        (255, 190, 220),
        (220, 255, 90),
    ]
    for s_idx, sp in enumerate(silk_splines):
        col_s = palette[s_idx % len(palette)]
        pts_px = [(int(round(p[0] * W2)), int(round(p[1] * H2))) for p in sp["points"]]
        for i in range(len(pts_px) - 1):
            cv2.line(top, pts_px[i], pts_px[i + 1], col_s, 2)
        for p in pts_px:
            cv2.circle(top, p, 3, (255, 80, 60), -1)
        lx, ly = pts_px[min(5, len(pts_px) - 1)]
        cv2.putText(top, sp["name"], (lx + 6, max(18, ly - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col_s, 1, cv2.LINE_AA)

    cv2.putText(
        top,
        f"Forensic Overlay @ t=1.658s | Outer:{len(outer_glyphs)} Inner:{len(inner_dots)} Rays:{len(lower_rays)} Splines:{len(silk_splines)} Arch/Horizon:64",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (245, 245, 255),
        2,
        cv2.LINE_AA,
    )

    # Bottom panel: ribbon_field (R envelope + A warmth colorized + G/B flow quiver)
    R_f = rgba[:, :, 0].astype(np.float32)
    bot = np.zeros((H2, W2, 3), dtype=np.uint8)
    # Gold/ivory = warm impasto ridge (high A), Magenta/cobalt = cool indigo brushstroke (low A)
    bot[:, :, 0] = np.clip(np.round(R_f * (0.45 + 0.55 * warmth)), 0, 255).astype(np.uint8)
    bot[:, :, 1] = np.clip(np.round(R_f * (0.12 + 0.80 * warmth)), 0, 255).astype(np.uint8)
    bot[:, :, 2] = np.clip(np.round(R_f * (0.95 - 0.55 * warmth)), 0, 255).astype(np.uint8)

    for gy in range(20, H2, 32):
        for gx in range(20, W2, 32):
            if rgba[gy, gx, 0] > 22:
                x_end = int(round(gx + tx[gy, gx] * 20.0))
                y_end = int(round(gy + ty[gy, gx] * 20.0))
                cv2.arrowedLine(bot, (gx, gy), (x_end, y_end), (0, 255, 220), 1, tipLength=0.35)

    cv2.putText(
        bot,
        f"ribbon_field.png (1920x1080 RGBA) | R: Silk Envelope | Cyan Quiver: G/B Flow | Warmth A min={int(rgba[:,:,3].min())} max={int(rgba[:,:,3].max())}",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (245, 245, 255),
        2,
        cv2.LINE_AA,
    )

    return np.vstack([top, bot])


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


def main() -> int:
    t0 = time.time()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    spec = load_spec()
    log("[1/6] Loading static plate & key clean frames at 2K (1920x1080)...")
    p2 = cv2.resize(np.array(Image.open(ANALYSIS_DIR / "static_plate_4k.png").convert("RGB")), (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32)
    e2 = cv2.resize(np.array(Image.open(FRAMES_KEY_DIR / "frame_t01.66s_clean_early.png").convert("RGB")), (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32)
    l2 = cv2.resize(np.array(Image.open(FRAMES_KEY_DIR / "frame_t16.97s_clean_late.png").convert("RGB")), (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32)

    log("[2/6] Decoding UI-free 0.85..2.45s window at 10fps (1920x1080)...")
    frames_win, times_win = decode_clean_window_2k(0.85, 1.60, 10.0)

    cx_bh, cy_bh = [v * 0.5 for v in spec["singularity_and_accretion"]["singularity_core"]["center_px_4k"]]
    cx_ring = spec["orbital_rings"]["outer_glyph_ring"]["center_norm"][0] * W2
    cy_ring = spec["orbital_rings"]["outer_glyph_ring"]["center_norm"][1] * H2
    omega_outer = spec["orbital_rings"]["outer_glyph_ring"]["rotation"]["angular_velocity_deg_per_sec"]
    omega_inner = spec["orbital_rings"]["inner_dots_band"]["rotation"]["angular_velocity_deg_per_sec"]
    slope = spec["singularity_and_accretion"]["accretion_horizon_beam"]["line_slope"]
    intercept_2k = spec["singularity_and_accretion"]["accretion_horizon_beam"]["line_intercept_y_px_4k"] * 0.5

    log("[3/6] Extracting 64-angle arch_profile & 64-sample horizon_profile...")
    arch_profile, ro_smooth = extract_arch_profile(e2, l2, p2, cx_bh, cy_bh, slope, intercept_2k)
    horizon_profile = extract_horizon_profile(frames_win, times_win, p2, cx_bh, slope, intercept_2k)

    log("[4/6] Extracting outer_glyphs (true 4K radius) & lower_rays...")
    # Sample clean UI-free frames (t=1.658s, t=16.970s, plus t~0.95s, t~2.30s)
    clean_refs = [
        (1.658, e2),
        (16.970, l2),
        (float(times_win[1]), frames_win[1]),
        (float(times_win[-2]), frames_win[-2]),
    ]
    outer_glyphs = extract_outer_glyphs(clean_refs, p2, cx_ring, cy_ring, omega_outer, slope, intercept_2k)
    lower_rays = extract_lower_rays(e2, l2, frames_win, p2, cx_bh, cy_bh)

    log("[5/6] Building 1920x1080 RGBA ribbon_field.png & ribbon_field.js (A >= 16)...")
    rgba, ribbon_env_2k, tx, ty, warmth = build_ribbon_field(
        frames_win=frames_win,
        times_win=times_win,
        e2=e2,
        l2=l2,
        p2=p2,
        cx_bh=cx_bh,
        cy_bh=cy_bh,
        cx_ring=cx_ring,
        cy_ring=cy_ring,
        omega_outer=omega_outer,
        ro_smooth=ro_smooth,
        slope=slope,
        intercept_2k=intercept_2k,
        outer_glyphs=outer_glyphs,
        lower_rays=lower_rays,
    )
    assert int(rgba[:, :, 3].min()) >= 16, f"Anti-premultiplication violation: min(A)={rgba[:,:,3].min()}"

    ribbon_png_path = ASSETS_DIR / "ribbon_field.png"
    Image.fromarray(rgba, mode="RGBA").save(ribbon_png_path, format="PNG", compress_level=6)
    b64_ribbon = base64.b64encode(ribbon_png_path.read_bytes()).decode("ascii")
    js_ribbon = (
        "window.SilverPalace = window.SilverPalace || {};\n"
        f'window.SilverPalace.RIBBON_FIELD_DATA_URL = "data:image/png;base64,{b64_ribbon}";\n'
    )
    (ASSETS_DIR / "ribbon_field.js").write_text(js_ribbon, encoding="utf-8")

    log("[6/6] Extracting 150-180 inner_dots & 10 branching silk_splines...")
    inner_dots = extract_inner_dots(
        e2=e2,
        l2=l2,
        frames_win=frames_win,
        times_win=times_win,
        p2=p2,
        cx_bh=cx_bh,
        cy_bh=cy_bh,
        omega_inner=omega_inner,
        ro_smooth=ro_smooth,
        slope=slope,
        intercept_2k=intercept_2k,
        ribbon_env_2k=ribbon_env_2k,
    )
    silk_splines = extract_silk_splines(spec, ribbon_env_2k)

    overlay = render_diagnostic_overlay(
        e2=e2,
        cx_bh=cx_bh,
        cy_bh=cy_bh,
        cx_ring=cx_ring,
        cy_ring=cy_ring,
        omega_outer=omega_outer,
        omega_inner=omega_inner,
        slope=slope,
        intercept_2k=intercept_2k,
        arch_profile=arch_profile,
        horizon_profile=horizon_profile,
        outer_glyphs=outer_glyphs,
        inner_dots=inner_dots,
        lower_rays=lower_rays,
        silk_splines=silk_splines,
        rgba=rgba,
        tx=tx,
        ty=ty,
        warmth=warmth,
    )
    overlay_path = ANALYSIS_DIR / "fine_features_overlay.png"
    Image.fromarray(overlay).save(overlay_path, format="PNG")

    forensics = {
        "spec": build_base_spec(spec),
        "arch_profile": arch_profile,
        "horizon_profile": horizon_profile,
        "outer_glyphs": outer_glyphs,
        "inner_dots": inner_dots,
        "lower_rays": lower_rays,
        "silk_splines": silk_splines,
    }

    forensics_path = ANALYSIS_DIR / "fine_forensics.json"
    with open(forensics_path, "w", encoding="utf-8") as f:
        json.dump(forensics, f, indent=2)

    scene_js = (
        "window.SilverPalace = window.SilverPalace || {};\n"
        f"window.SilverPalace.SCENE_DATA = {json.dumps(forensics, separators=(',', ':'))};\n"
    )
    (DATA_DIR / "sceneData.js").write_text(scene_js, encoding="utf-8")

    log(
        f"Completed in {time.time() - t0:.2f}s | "
        f"arch={len(arch_profile)}, horizon={len(horizon_profile)}, "
        f"outer_glyphs={len(outer_glyphs)}, inner_dots={len(inner_dots)}, "
        f"lower_rays={len(lower_rays)}, silk_splines={len(silk_splines)}, "
        f"ribbon_field.png={ribbon_png_path.stat().st_size / 1024:.1f} KB, "
        f"ribbon_field.js={(ASSETS_DIR / 'ribbon_field.js').stat().st_size / 1024:.1f} KB, "
        f"sceneData.js={(DATA_DIR / 'sceneData.js').stat().st_size / 1024:.1f} KB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
