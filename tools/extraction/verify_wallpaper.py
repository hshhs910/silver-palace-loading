# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "playwright>=1.48",
#   "opencv-python-headless>=4.10",
#   "numpy>=1.26",
#   "pillow>=10.4",
#   "matplotlib>=3.9",
#   "scikit-image>=0.24",
#   "scipy>=1.13",
# ]
# ///
"""Objective Round 2 & Round 3 (V3) verification & convergence judge for Silver Palace 4K Live Wallpaper.

Executes Playwright headless Chrome (hardware WebGL2 with high-performance GPU hint)
against both file:// and local HTTP, captures 4K native renders & 1:1 uninterpolated
ROI side-by-side crops, measures temporal motion energy & spatial correlation,
computes Round 2 and Round 3 (V3) masked SSIM, Laplacian HF grain ratios, ribbon
footprint IoU, horizon beam excess ratio, lensing arch shape IoU, outer ring peak
luminance ratios, CIE76/CIEDE2000 Delta-E, black hole center deviation, live
1080p/4K FPS, JS heap usage, and verifies window.livelyPropertyListener presets/freeze.
"""

from __future__ import annotations

import argparse
import base64
import functools
import http.server
import io
import json
import re
import math
import shutil
import socketserver
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from scipy import ndimage
from skimage.color import deltaE_ciede2000, deltaE_cie76, rgb2lab
from skimage.metrics import structural_similarity as ssim


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEO_PATH = PROJECT_ROOT / "Silver_Palace_07_25.mkv"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
ASSETS_DIR = PROJECT_ROOT / "assets"
VERIFY_DIR = PROJECT_ROOT / "verify"

CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
W_4K = 3840
H_4K = 2160
W_1080 = 1920
H_1080 = 1080

MOTION_PAIRS: list[tuple[float, float]] = [
    (1.00, 1.25),
    (1.50, 1.75),
    (2.00, 2.25),
    (8.00, 8.25),
]

READINESS_JS = """() => {
  const dbg = window.__SILVER_PALACE_DEBUG__;
  if (!dbg || typeof dbg.getDiagnostics !== 'function') return false;
  const d = dbg.getDiagnostics();
  if (!d || d.plateLoaded !== true) return false;
  if ('allTexturesLoaded' in d && d.allTexturesLoaded !== true) return false;
  for (const k of ['texturesLoaded', 'assetsLoaded', 'ready']) {
    if (k in d && d[k] !== true) return false;
  }
  return true;
}"""


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify Silver Palace 4K WebGL2 live wallpaper against Silver_Palace_07_25.mkv."
    )
    iter_group = parser.add_mutually_exclusive_group()
    iter_group.add_argument(
        "--iter",
        type=int,
        default=None,
        help="Optional Round 2 iteration index N. Saves outputs to verify/iter_<N>/ and mirrors to verify/.",
    )
    iter_group.add_argument(
        "--v3-iter",
        type=int,
        default=None,
        help="Optional Round 3 (V3) iteration index N. Saves outputs to verify/iter_v3_<N>/ and mirrors to verify/.",
    )
    args = parser.parse_args(argv)
    if args.iter is not None and args.iter < 0:
        parser.error("--iter must be >= 0")
    if args.v3_iter is not None and args.v3_iter < 0:
        parser.error("--v3-iter must be >= 0")
    return args


def wait_for_settled(page: Any) -> None:
    """Wait for web fonts and two compositor rAF ticks so WebGL2 output is flushed."""
    page.evaluate(
        "() => (document.fonts ? document.fonts.ready : Promise.resolve())"
        ".then(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))))"
    )


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation safely, returning 0.0 on zero-variance inputs."""
    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)
    if af.size < 2:
        return 0.0
    ac = af - float(np.mean(af))
    bc = bf - float(np.mean(bf))
    denom = math.sqrt(float(np.sum(ac * ac) * np.sum(bc * bc)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(ac * bc) / denom)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def start_local_server(root_dir: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(root_dir))
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def read_video_frame_4k(time_sec: float) -> np.ndarray:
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
        raise RuntimeError(f"ffmpeg 4K frame read error at {time_sec}s: {len(res.stdout)} != {expected}")
    return np.frombuffer(res.stdout, dtype=np.uint8).reshape((H_4K, W_4K, 3)).copy()


def measure_bh_center_4k(rgb_4k: np.ndarray) -> tuple[float, float, float]:
    """Measure black hole center & radius at 4K using enclosure inside bright photon ring."""
    lum = (0.2126 * rgb_4k[:, :, 0] + 0.7152 * rgb_4k[:, :, 1] + 0.0722 * rgb_4k[:, :, 2]).astype(np.float32)
    x0, x1 = int(0.42 * W_4K), int(0.58 * W_4K)
    y0, y1 = int(0.36 * H_4K), int(0.64 * H_4K)
    crop = lum[y0:y1, x0:x1]
    bright = (crop > 105.0).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    bright_closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, ker)
    filled = ndimage.binary_fill_holes(bright_closed > 0)
    enclosed = (filled & (bright_closed == 0)).astype(np.uint8)
    num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(enclosed, connectivity=8)
    if num_lbl > 1:
        ch, cw = crop.shape[0] * 0.5, crop.shape[1] * 0.5
        best_lbl = 1
        best_score = -1.0
        for lbl in range(1, num_lbl):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            dist_c = math.hypot(centroids[lbl][0] - cw, centroids[lbl][1] - ch)
            sc = area / (1.0 + 0.01 * dist_c)
            if sc > best_score:
                best_score = sc
                best_lbl = lbl
        comp = (labels == best_lbl).astype(np.uint8)
    else:
        comp = (crop < 45.0).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    pts = cnt[:, 0, :].astype(np.float64)
    pts[:, 0] += x0
    pts[:, 1] += y0
    A = np.column_stack([2.0 * pts[:, 0], 2.0 * pts[:, 1], np.ones(len(pts))])
    b = pts[:, 0] ** 2 + pts[:, 1] ** 2
    cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
    r = math.sqrt(max(1.0, c + cx ** 2 + cy ** 2))
    return float(cx), float(cy), float(r)


def compute_pair_metrics(ref_rgb: np.ndarray, gen_rgb: np.ndarray, mask_keep: np.ndarray | None = None) -> dict[str, float]:
    """Compute SSIM, CIE76 and CIEDE2000 Delta-E on 1080p arrays (strictly masked if provided)."""
    ref2 = cv2.resize(ref_rgb, (1920, 1080), interpolation=cv2.INTER_AREA)
    gen2 = cv2.resize(gen_rgb, (1920, 1080), interpolation=cv2.INTER_AREA)

    if mask_keep is not None:
        m2 = cv2.resize(mask_keep.astype(np.uint8), (1920, 1080), interpolation=cv2.INTER_NEAREST) > 0
        # Zero out excluded UI pixels equally in both images so SSIM maps ignore UI
        ref_cmp = np.where(m2[:, :, None], ref2, 0)
        gen_cmp = np.where(m2[:, :, None], gen2, 0)
        _, ssim_map = ssim(ref_cmp, gen_cmp, channel_axis=2, data_range=255, full=True)
        ssim_val = float(np.mean(ssim_map[m2[:, :, None].repeat(3, axis=2)]))
    else:
        m2 = np.ones((1080, 1920), dtype=bool)
        ssim_val = float(ssim(ref2, gen2, channel_axis=2, data_range=255))

    # Downsample to 960x540 for exact CIEDE2000 calculation
    ref_q = cv2.resize(ref2, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gen_q = cv2.resize(gen2, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mq = cv2.resize(m2.astype(np.uint8), (960, 540), interpolation=cv2.INTER_NEAREST) > 0

    lab_ref = rgb2lab(ref_q)
    lab_gen = rgb2lab(gen_q)
    de76 = deltaE_cie76(lab_ref, lab_gen)[mq]
    de2000 = deltaE_ciede2000(lab_ref, lab_gen)[mq]

    return {
        "ssim": round(ssim_val, 5),
        "delta_e76_mean": round(float(np.mean(de76)), 3),
        "delta_e76_median": round(float(np.median(de76)), 3),
        "delta_e2000_mean": round(float(np.mean(de2000)), 3),
        "delta_e2000_median": round(float(np.median(de2000)), 3),
    }


def make_side_by_side(ref_rgb: np.ndarray, gen_rgb: np.ndarray, title: str, out_path: Path) -> None:
    """Create 1920x600 labeled Side-by-Side comparison PNG (Left: Source MKV, Right: WebGL2)."""
    ref_s = cv2.resize(ref_rgb, (960, 540), interpolation=cv2.INTER_AREA)
    gen_s = cv2.resize(gen_rgb, (960, 540), interpolation=cv2.INTER_AREA)

    fig, axes = plt.subplots(1, 2, figsize=(19.2, 6.2), dpi=100, facecolor="#0b0e18")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.02)
    axes[0].imshow(ref_s)
    axes[0].set_title("Source Video (Silver_Palace_07_25.mkv)", color="white", fontsize=12)
    axes[0].set_axis_off()
    axes[1].imshow(gen_s)
    axes[1].set_title("WebGL2 4K Live Wallpaper", color="#48e5ff", fontsize=12)
    axes[1].set_axis_off()
    fig.suptitle(title, color="white", fontsize=14, fontweight="bold")
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=100)
    plt.close(fig)


def render_crops_1to1(render_4k_rgb: np.ndarray, out_path: Path) -> None:
    """Extract 4 uninterpolated 1:1 pixel (960x540) crops from the 3840x2160 render."""
    specs = [
        ("Crop 1 (1:1 px) - Singularity & Accretion Disk", 1479, 837),
        ("Crop 2 (1:1 px) - Celestial Orbital Ring", 2180, 960),
        ("Crop 3 (1:1 px) - Upper-Left Silk & Vortex", 960, 180),
        ("Crop 4 (1:1 px) - Mosaic Cityscape (Bottom)", 120, 1560),
    ]
    cw, ch = 960, 540
    fig, axes = plt.subplots(2, 2, figsize=(19.2, 11.4), dpi=100, facecolor="#0b0e18")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.02, wspace=0.03, hspace=0.10)
    for ax, (lbl, x0, y0) in zip(axes.flat, specs):
        crop = render_4k_rgb[y0 : y0 + ch, x0 : x0 + cw]
        ax.imshow(crop, interpolation="nearest")
        ax.set_title(f"{lbl} [{x0}:{x0+cw}, {y0}:{y0+ch}]", color="white", fontsize=11)
        ax.set_axis_off()
    fig.suptitle("Native 4K (3840x2160) Uninterpolated 1:1 Pixel Crops", color="white", fontsize=15, fontweight="bold")
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=100)
    plt.close(fig)


def render_diff_heatmap(ref_clean: np.ndarray, gen_clean: np.ndarray, out_path: Path) -> None:
    """Render absolute RGB difference heatmap between clean t=1.658s source and WebGL2 render."""
    r2 = cv2.resize(ref_clean, (1920, 1080), interpolation=cv2.INTER_AREA).astype(np.float32)
    g2 = cv2.resize(gen_clean, (1920, 1080), interpolation=cv2.INTER_AREA).astype(np.float32)
    diff = np.mean(np.abs(r2 - g2), axis=2)

    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100, facecolor="#0b0e18")
    fig.subplots_adjust(left=0.02, right=0.94, top=0.91, bottom=0.04)
    im = ax.imshow(diff, cmap="inferno", vmin=0.0, vmax=65.0)
    ax.set_title(
        f"Absolute RGB Difference Heatmap at Clean t=1.658s (Mean |diff| = {np.mean(diff):.2f} / 255, p95 = {np.percentile(diff, 95):.2f})",
        color="white",
        fontsize=14,
        fontweight="bold",
        pad=10,
    )
    ax.set_axis_off()
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=10)
    cbar.set_label("Mean |R,G,B| difference (0-255)", color="white", fontsize=11)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=100)
    plt.close(fig)


def render_roi_crops_side_by_side(ref_4k_rgb: np.ndarray, gen_4k_rgb: np.ndarray, out_path: Path) -> None:
    """Render 4x2 side-by-side uninterpolated 1:1 4K ROI comparison at clean t=1.658s."""
    roi_specs = [
        ("Row 1: Black Hole + Lensing Arch + Accretion Horizon Beam", 1160, 2760, 780, 1420),
        ("Row 2: Central Orbital Ring + Right-Arc Bead Chain (1h30-5h30)", 1640, 3240, 740, 1380),
        ("Row 3: Upper-Left Branching Oil Ribbons + 11h20 Vortex + Fine Sand", 160, 1760, 120, 760),
        ("Row 4: Bottom S-Curve Oil River + Lower Radial Fan", 1480, 3080, 1260, 1900),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(33.0, 29.0), dpi=100, facecolor="#0b0e18")
    fig.subplots_adjust(
        left=0.3 / 33.0,
        right=1.0 - 0.3 / 33.0,
        bottom=0.3 / 29.0,
        top=1.0 - 1.15 / 29.0,
        wspace=0.4 / 16.0,
        hspace=0.65 / 6.4,
    )
    for row_idx, (label, x0, x1, y0, y1) in enumerate(roi_specs):
        crop_src = ref_4k_rgb[y0:y1, x0:x1]
        crop_gen = gen_4k_rgb[y0:y1, x0:x1]
        ax_l = axes[row_idx, 0]
        ax_r = axes[row_idx, 1]
        ax_l.imshow(crop_src, interpolation="nearest")
        ax_l.set_title(
            f"Source Video 4K 1:1 — {label} [x:{x0}..{x1}, y:{y0}..{y1}]",
            color="white",
            fontsize=13,
            pad=6,
        )
        ax_l.set_axis_off()
        ax_r.imshow(crop_gen, interpolation="nearest")
        ax_r.set_title(
            f"WebGL2 4K 1:1 — {label} [x:{x0}..{x1}, y:{y0}..{y1}]",
            color="#48e5ff",
            fontsize=13,
            pad=6,
        )
        ax_r.set_axis_off()

    fig.suptitle(
        "Native 4K (3840x2160) Uninterpolated 1:1 ROI Side-by-Side Comparison at Clean t = 1.658s",
        color="white",
        fontsize=20,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=100)
    plt.close(fig)


def render_motion_diff_side_by_side(
    md_src: np.ndarray,
    md_gen: np.ndarray,
    horizon_motion_ratio: float,
    roi_motion_corr: float,
    out_path: Path,
    ribbon_footprint_iou: float | None = None,
) -> None:
    """Render 1080p temporal motion energy comparison (inferno, vmin=0, vmax=45)."""
    fig, axes = plt.subplots(1, 2, figsize=(19.2, 6.6), dpi=100, facecolor="#0b0e18")
    fig.subplots_adjust(left=0.015, right=0.91, top=0.84, bottom=0.04, wspace=0.03)

    im = axes[0].imshow(md_src, cmap="inferno", vmin=0.0, vmax=45.0)
    axes[0].set_title("Source Video Motion Energy md_src (dt = 0.25s mean |diff|)", color="white", fontsize=12)
    axes[0].set_axis_off()

    axes[1].imshow(md_gen, cmap="inferno", vmin=0.0, vmax=45.0)
    axes[1].set_title("WebGL2 Motion Energy md_gen (dt = 0.25s mean |diff|)", color="#48e5ff", fontsize=12)
    axes[1].set_axis_off()

    cax = fig.add_axes([0.925, 0.08, 0.015, 0.72])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=10)
    cbar.set_label("Mean |frame(t+0.25) - frame(t)| (0-255)", color="white", fontsize=10.5)

    iou_part = f" | ribbon_footprint_iou = {ribbon_footprint_iou:.4f}" if ribbon_footprint_iou is not None else ""
    fig.suptitle(
        f"Temporal Motion Energy (1080p, 4 pairs, dt=0.25s) | "
        f"horizon_motion_ratio = {horizon_motion_ratio:.4f} | roi_motion_corr = {roi_motion_corr:.4f}{iou_part}",
        color="white",
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=100)
    plt.close(fig)


def build_1080p_masks(spec: dict[str, Any], bottom_mask_1080: np.ndarray) -> tuple[dict[str, np.ndarray], str]:
    """Construct exact 1080p ROI and V3 anti-overshoot masks from analysis/spec.json and ribbon assets."""
    yy, xx = np.mgrid[0:H_1080, 0:W_1080].astype(np.float32)
    cx_bh_n, cy_bh_n = spec["singularity_and_accretion"]["singularity_core"]["center_norm"]
    cx_ring_n, cy_ring_n = spec["orbital_rings"]["outer_glyph_ring"]["center_norm"]
    beam_slope = float(spec["singularity_and_accretion"]["accretion_horizon_beam"]["line_slope"])

    cx_bh = float(cx_bh_n) * W_1080
    cy_bh = float(cy_bh_n) * H_1080
    cx_ring = float(cx_ring_n) * W_1080
    cy_ring = float(cy_ring_n) * H_1080

    r_bh = np.hypot(xx - cx_bh, yy - cy_bh)
    r_ring = np.hypot(xx - cx_ring, yy - cy_ring)
    th_ring = np.degrees(np.arctan2(yy - cy_ring, xx - cx_ring))
    y_beam = cy_bh + 0.00366 * H_1080 + beam_slope * (xx - cx_bh)

    # Motion analysis masks (Requirement 5)
    horizon_mask = (
        (np.abs(yy - (cy_bh + 0.00366 * H_1080)) < 0.018 * H_1080)
        & (xx > 0.12 * W_1080)
        & (xx < 0.91 * W_1080)
        & (r_bh > 0.085 * H_1080)
    )
    arch_mask = (r_bh >= 0.055 * H_1080) & (r_bh <= 0.175 * H_1080)
    ring_mask = (r_ring >= 0.27 * H_1080) & (r_ring <= 0.40 * H_1080) & (~arch_mask) & (~horizon_mask)
    ul_rib_mask = (xx < 0.42 * W_1080) & (yy < 0.55 * H_1080)
    ur_rib_mask = (xx > 0.65 * W_1080) & (yy < 0.62 * H_1080)
    s_rib_mask = (xx > 0.45 * W_1080) & (xx < 0.72 * W_1080) & (yy > 0.56 * H_1080) & (yy < 0.96 * H_1080)
    union_dynamic_mask = (
        horizon_mask | arch_mask | ring_mask | ul_rib_mask | ur_rib_mask | s_rib_mask
    ) & (~bottom_mask_1080)

    # Round 2 structural / HF / luminance masks (Requirement 6)
    mosaic_mask = yy >= 0.66 * H_1080
    mosaic_wings_mask = mosaic_mask.copy()
    mosaic_wings_mask[:, int(0.32 * W_1080) : int(0.70 * W_1080)] = False

    bh_arch_mask = r_bh <= 0.18 * H_1080
    bh_and_horizon_mask = bh_arch_mask | (
        (np.abs(yy - y_beam) < 0.035 * H_1080) & (xx > 0.10 * W_1080) & (xx < 0.92 * W_1080)
    )
    orbital_ring_mask = (
        (r_ring >= 0.11 * H_1080)
        & (r_ring <= 0.41 * H_1080)
        & (r_bh >= 0.16 * H_1080)
        & (np.abs(yy - y_beam) >= 0.025 * H_1080)
    )
    outer_ring_only_mask = (
        (r_ring >= 0.28 * H_1080)
        & (r_ring <= 0.39 * H_1080)
        & (np.abs(yy - y_beam) >= 0.025 * H_1080)
    )

    # V3 geometric & anti-overshoot masks
    ll_underloop = (xx >= 0.24 * W_1080) & (xx <= 0.52 * W_1080) & (yy >= 0.48 * H_1080) & (yy <= 0.68 * H_1080)
    horizon_strip_narrow = (np.abs(yy - y_beam) < 0.015 * H_1080) & (xx > 0.10 * W_1080) & (xx < 0.92 * W_1080)
    outer_ring_glyph_strip = (r_ring >= 0.305 * H_1080) & (r_ring <= 0.375 * H_1080) & (yy < 0.56 * H_1080)
    ribbon_motion_domain = (
        (ul_rib_mask | ur_rib_mask | s_rib_mask | ll_underloop)
        & (~(r_bh <= 0.175 * H_1080))
        & (~horizon_strip_narrow)
        & (~outer_ring_glyph_strip)
        & (~bottom_mask_1080)
    )
    outer_beam_mask = (
        (np.abs(yy - y_beam) < 0.014 * H_1080)
        & (xx > 0.12 * W_1080)
        & (xx < 0.91 * W_1080)
        & (np.abs(xx - cx_bh) > 0.14 * W_1080)
    )

    roi_row1_bh = np.zeros((H_1080, W_1080), dtype=bool)
    roi_row1_bh[390:710, 580:1380] = True
    roi_row2_ring = np.zeros((H_1080, W_1080), dtype=bool)
    roi_row2_ring[370:690, 820:1620] = True
    roi_row3_ul = np.zeros((H_1080, W_1080), dtype=bool)
    roi_row3_ul[60:380, 80:880] = True
    roi_row4_s = np.zeros((H_1080, W_1080), dtype=bool)
    roi_row4_s[630:950, 740:1540] = True

    right_arc_130_530 = outer_ring_only_mask & (th_ring >= -45.0) & (th_ring <= 105.0)
    lensing_arch_domain = (
        roi_row1_bh
        & (~(r_bh <= 0.056 * H_1080))
        & (~((np.abs(xx - cx_bh) > 0.24 * H_1080) & (np.abs(yy - y_beam) < 0.014 * H_1080)))
    )

    ribbons_mask: np.ndarray | None = None
    ribbons_mask_source = "fallback_zones"
    ribbon_candidates = (
        (ASSETS_DIR / "ribbon_flow_4k.png", 2),
        (ASSETS_DIR / "ribbon_field.png", 0),
        (ASSETS_DIR / "ribbon_field.webp", 0),
    )
    for cand, ch_idx in ribbon_candidates:
        if cand.exists():
            rf_rgb = np.array(Image.open(cand).convert("RGB"))
            interp = cv2.INTER_AREA if rf_rgb.shape[1] >= W_1080 else cv2.INTER_LINEAR
            rf_1080 = cv2.resize(rf_rgb, (W_1080, H_1080), interpolation=interp)
            cand_mask = rf_1080[:, :, ch_idx] > 25
            if int(np.sum(cand_mask)) >= 100:
                ribbons_mask = cand_mask
                ribbons_mask_source = f"assets/{cand.name}"
                break

    if ribbons_mask is None:
        rf_js = ASSETS_DIR / "ribbon_flow_4k.js"
        if rf_js.exists():
            m = re.search(r"data:image/[a-zA-Z0-9+]+;base64,([A-Za-z0-9+/=]+)", rf_js.read_text(encoding="utf-8"))
            if m:
                rf_rgb = np.array(Image.open(io.BytesIO(base64.b64decode(m.group(1)))).convert("RGB"))
                interp = cv2.INTER_AREA if rf_rgb.shape[1] >= W_1080 else cv2.INTER_LINEAR
                rf_1080 = cv2.resize(rf_rgb, (W_1080, H_1080), interpolation=interp)
                cand_mask = rf_1080[:, :, 2] > 25
                if int(np.sum(cand_mask)) >= 100:
                    ribbons_mask = cand_mask
                    ribbons_mask_source = "assets/ribbon_flow_4k.js"

    if ribbons_mask is None:
        horizon_excl = (np.abs(yy - y_beam) < 0.025 * H_1080) & (xx > 0.10 * W_1080) & (xx < 0.92 * W_1080)
        ribbons_mask = (ul_rib_mask | ur_rib_mask | s_rib_mask) & (r_bh >= 0.165 * H_1080) & (~horizon_excl)

    masks = {
        "horizon": horizon_mask,
        "arch": arch_mask,
        "ring": ring_mask,
        "ul_rib": ul_rib_mask,
        "ur_rib": ur_rib_mask,
        "s_rib": s_rib_mask,
        "union_dynamic": union_dynamic_mask,
        "mosaic": mosaic_mask,
        "mosaic_wings": mosaic_wings_mask,
        "bh_arch": bh_arch_mask,
        "bh_and_horizon": bh_and_horizon_mask,
        "orbital_ring": orbital_ring_mask,
        "outer_ring_only": outer_ring_only_mask,
        "ribbons": ribbons_mask,
        "ll_underloop": ll_underloop,
        "horizon_strip_narrow": horizon_strip_narrow,
        "outer_ring_glyph_strip": outer_ring_glyph_strip,
        "ribbon_motion_domain": ribbon_motion_domain,
        "outer_beam_mask": outer_beam_mask,
        "roi_row1_bh": roi_row1_bh,
        "roi_row2_ring": roi_row2_ring,
        "roi_row3_ul": roi_row3_ul,
        "roi_row4_s": roi_row4_s,
        "right_arc_130_530": right_arc_130_530,
        "lensing_arch_domain": lensing_arch_domain,
    }
    return masks, ribbons_mask_source


def compute_motion_analysis(
    src_frames_1080: dict[float, np.ndarray],
    gen_frames_1080: dict[float, np.ndarray],
    bottom_mask_1080: np.ndarray,
    masks: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute 4-pair dt=0.25s motion energy maps, horizon ratio, and binned Pearson correlation."""
    md_src = np.zeros((H_1080, W_1080), dtype=np.float32)
    md_gen = np.zeros((H_1080, W_1080), dtype=np.float32)
    n_pairs = float(len(MOTION_PAIRS))

    for t0, t1 in MOTION_PAIRS:
        d_src = np.mean(
            np.abs(src_frames_1080[t1].astype(np.float32) - src_frames_1080[t0].astype(np.float32)),
            axis=2,
        )
        d_gen = np.mean(
            np.abs(gen_frames_1080[t1].astype(np.float32) - gen_frames_1080[t0].astype(np.float32)),
            axis=2,
        )
        # Exclude bottom loading text motion in (8.00, 8.25) identically on source & render
        if abs(t0 - 8.00) < 1e-4 and abs(t1 - 8.25) < 1e-4:
            d_src[bottom_mask_1080] = 0.0
            d_gen[bottom_mask_1080] = 0.0
        md_src += d_src / n_pairs
        md_gen += d_gen / n_pairs

    horizon_m = masks["horizon"]
    horizon_src_mean = float(np.mean(md_src[horizon_m]))
    horizon_gen_mean = float(np.mean(md_gen[horizon_m]))
    horizon_motion_ratio = horizon_gen_mean / max(1e-6, horizon_src_mean)

    union_dyn = masks["union_dynamic"]
    # Bin 1920x1080 into 4x4 px spatial cells -> 480x270 grid over union_dynamic_mask
    cell_cnt = union_dyn.reshape(270, 4, 480, 4).sum(axis=(1, 3))
    keep_cells = cell_cnt >= 8
    src_cells = (md_src * union_dyn).reshape(270, 4, 480, 4).sum(axis=(1, 3))[keep_cells] / cell_cnt[keep_cells]
    gen_cells = (md_gen * union_dyn).reshape(270, 4, 480, 4).sum(axis=(1, 3))[keep_cells] / cell_cnt[keep_cells]
    roi_motion_corr = safe_pearson(src_cells, gen_cells)
    roi_motion_corr_raw = safe_pearson(md_src[union_dyn], md_gen[union_dyn])

    roi_defs = [
        ("horizon", masks["horizon"] & (~bottom_mask_1080)),
        ("arch", masks["arch"] & (~bottom_mask_1080)),
        ("outer_ring", masks["ring"] & (~bottom_mask_1080)),
        ("ul_ribbon", masks["ul_rib"] & (~bottom_mask_1080)),
        ("ur_ribbon", masks["ur_rib"] & (~bottom_mask_1080)),
        ("s_ribbon", masks["s_rib"] & (~bottom_mask_1080)),
    ]
    per_roi_ratios: dict[str, float] = {}
    per_roi_means: dict[str, dict[str, float]] = {}
    for roi_name, roi_mask in roi_defs:
        s_m = float(np.mean(md_src[roi_mask]))
        g_m = float(np.mean(md_gen[roi_mask]))
        per_roi_ratios[roi_name] = round(g_m / max(1e-6, s_m), 5)
        per_roi_means[roi_name] = {"src_mean": round(s_m, 4), "gen_mean": round(g_m, 4)}

    motion_res = {
        "pairs_sec": [[t0, t1] for t0, t1 in MOTION_PAIRS],
        "resolution": [W_1080, H_1080],
        "bottom_mask_zeroed_on_pair": [8.00, 8.25],
        "spatial_bin_grid": [480, 270],
        "spatial_bin_cell_px": [4, 4],
        "mean_motion_diff_union_src": round(float(np.mean(md_src[union_dyn])), 4),
        "mean_motion_diff_union_gen": round(float(np.mean(md_gen[union_dyn])), 4),
        "horizon_motion_ratio": round(horizon_motion_ratio, 5),
        "roi_motion_corr": round(roi_motion_corr, 5),
        "roi_motion_corr_raw": round(roi_motion_corr_raw, 5),
        "per_roi_motion_ratios": per_roi_ratios,
        "per_roi_motion_means": per_roi_means,
    }
    return md_src, md_gen, motion_res


def _extract_clean_1080_maps(ref_4k: np.ndarray, gen_4k: np.ndarray) -> dict[str, np.ndarray]:
    """Downsample clean 4K frames to 1080p and precompute SSIM, grayscale, and Laplacian maps."""
    ref_1080 = cv2.resize(ref_4k, (W_1080, H_1080), interpolation=cv2.INTER_AREA)
    gen_1080 = cv2.resize(gen_4k, (W_1080, H_1080), interpolation=cv2.INTER_AREA)
    _, ssim_map = ssim(ref_1080, gen_1080, channel_axis=2, data_range=255, full=True)
    gray_src = cv2.cvtColor(ref_1080, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_gen = cv2.cvtColor(gen_1080, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap_src = np.abs(cv2.Laplacian(gray_src, cv2.CV_32F, ksize=3))
    lap_gen = np.abs(cv2.Laplacian(gray_gen, cv2.CV_32F, ksize=3))
    return {
        "ref_1080": ref_1080,
        "gen_1080": gen_1080,
        "ssim_map": ssim_map,
        "gray_src": gray_src,
        "gray_gen": gray_gen,
        "lap_src": lap_src,
        "lap_gen": lap_gen,
    }


def load_static_plate_1080_gray(plate_path: Path = ANALYSIS_DIR / "static_plate_4k.png") -> np.ndarray:
    """Load analysis/static_plate_4k.png once and convert to 1920x1080 float32 grayscale."""
    if not plate_path.exists():
        raise FileNotFoundError(f"Required static plate missing: {plate_path}")
    plate_rgb = np.array(Image.open(plate_path).convert("RGB"))
    plate_1080 = cv2.resize(plate_rgb, (W_1080, H_1080), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(plate_1080, cv2.COLOR_RGB2GRAY).astype(np.float32)


def compute_round2_gates(
    ref_4k: np.ndarray,
    gen_4k: np.ndarray,
    motion_res: dict[str, Any],
    masks: dict[str, np.ndarray],
    ribbons_mask_source: str,
    clean_maps: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Round 2 clean-frame masked SSIM, Laplacian HF ratios, outer-ring luminance & judge gates."""
    maps = clean_maps if clean_maps is not None else _extract_clean_1080_maps(ref_4k, gen_4k)
    ssim_map = maps["ssim_map"]
    gray_src = maps["gray_src"]
    gray_gen = maps["gray_gen"]
    lap_src = maps["lap_src"]
    lap_gen = maps["lap_gen"]

    ssim_full = float(np.mean(ssim_map))
    ssim_mosaic = float(np.mean(ssim_map[masks["mosaic"]]))
    ssim_mosaic_wings = float(np.mean(ssim_map[masks["mosaic_wings"]]))
    ssim_bh_horizon = float(np.mean(ssim_map[masks["bh_and_horizon"]]))
    ssim_orbital_ring = float(np.mean(ssim_map[masks["orbital_ring"]]))
    ssim_oil_ribbons = float(np.mean(ssim_map[masks["ribbons"]]))

    def lap_ratio(m: np.ndarray) -> tuple[float, float, float]:
        s_val = float(np.mean(lap_src[m]))
        g_val = float(np.mean(lap_gen[m]))
        return g_val / max(1e-6, s_val), s_val, g_val

    hf_ribbons_ratio, hf_rib_src, hf_rib_gen = lap_ratio(masks["ribbons"])
    hf_ring_ratio, hf_ring_src, hf_ring_gen = lap_ratio(masks["orbital_ring"])
    hf_bh_arch_ratio, hf_bh_src, hf_bh_gen = lap_ratio(masks["bh_arch"])

    ring_only_m = masks["outer_ring_only"]
    src_p95 = float(np.percentile(gray_src[ring_only_m], 95))
    gen_p95 = float(np.percentile(gray_gen[ring_only_m], 95))
    src_p99 = float(np.percentile(gray_src[ring_only_m], 99))
    gen_p99 = float(np.percentile(gray_gen[ring_only_m], 99))
    ring_peak_p95_ratio = gen_p95 / max(1e-6, src_p95)
    ring_peak_p99_ratio = gen_p99 / max(1e-6, src_p99)

    round2_diag = {
        "ssim_full_frame": round(ssim_full, 5),
        "ssim_mosaic": round(ssim_mosaic, 5),
        "ssim_mosaic_wings_only": round(ssim_mosaic_wings, 5),
        "ssim_bh_and_horizon": round(ssim_bh_horizon, 5),
        "ssim_orbital_ring": round(ssim_orbital_ring, 5),
        "ssim_oil_ribbons": round(ssim_oil_ribbons, 5),
        "ribbons_mask_source": ribbons_mask_source,
        "hf_ribbons_ratio": round(hf_ribbons_ratio, 5),
        "hf_ring_ratio": round(hf_ring_ratio, 5),
        "hf_bh_arch_ratio": round(hf_bh_arch_ratio, 5),
        "hf_laplacian_means": {
            "ribbons_src": round(hf_rib_src, 4),
            "ribbons_gen": round(hf_rib_gen, 4),
            "ring_src": round(hf_ring_src, 4),
            "ring_gen": round(hf_ring_gen, 4),
            "bh_arch_src": round(hf_bh_src, 4),
            "bh_arch_gen": round(hf_bh_gen, 4),
        },
        "ring_peak_luminance_ratio": round(ring_peak_p95_ratio, 5),
        "ring_p99_luminance_ratio": round(ring_peak_p99_ratio, 5),
        "ring_luminance_percentiles": {
            "src_p95": round(src_p95, 3),
            "gen_p95": round(gen_p95, 3),
            "src_p99": round(src_p99, 3),
            "gen_p99": round(gen_p99, 3),
        },
    }

    horizon_ratio = float(motion_res["horizon_motion_ratio"])
    roi_corr = float(motion_res["roi_motion_corr"])

    gates: dict[str, dict[str, Any]] = {
        "horizon_motion_ratio": {
            "measured": round(horizon_ratio, 5),
            "target": "0.75 <= val <= 1.30",
            "passed": bool(0.75 <= horizon_ratio <= 1.30),
        },
        "roi_motion_corr": {
            "measured": round(roi_corr, 5),
            "target": ">= 0.72",
            "passed": bool(roi_corr >= 0.72),
        },
        "ssim_full_frame": {
            "measured": round(ssim_full, 5),
            "target": ">= 0.87",
            "passed": bool(ssim_full >= 0.87),
        },
        "ssim_mosaic": {
            "measured": round(ssim_mosaic, 5),
            "target": ">= 0.94",
            "passed": bool(ssim_mosaic >= 0.94),
        },
        "ssim_bh_and_horizon": {
            "measured": round(ssim_bh_horizon, 5),
            "target": ">= 0.84",
            "passed": bool(ssim_bh_horizon >= 0.84),
        },
        "ssim_orbital_ring": {
            "measured": round(ssim_orbital_ring, 5),
            "target": ">= 0.83",
            "passed": bool(ssim_orbital_ring >= 0.83),
        },
        "ssim_oil_ribbons": {
            "measured": round(ssim_oil_ribbons, 5),
            "target": ">= 0.80",
            "passed": bool(ssim_oil_ribbons >= 0.80),
        },
        "hf_ribbons_ratio": {
            "measured": round(hf_ribbons_ratio, 5),
            "target": "0.85 <= val <= 1.20",
            "passed": bool(0.85 <= hf_ribbons_ratio <= 1.20),
        },
        "hf_ring_ratio": {
            "measured": round(hf_ring_ratio, 5),
            "target": "0.85 <= val <= 1.20",
            "passed": bool(0.85 <= hf_ring_ratio <= 1.20),
        },
        "ring_peak_luminance_ratio": {
            "measured": round(ring_peak_p95_ratio, 5),
            "target": "0.90 <= val <= 1.15",
            "passed": bool(0.90 <= ring_peak_p95_ratio <= 1.15),
        },
    }

    passed_count = sum(1 for g in gates.values() if g["passed"])
    total_count = len(gates)
    convergence_gates: dict[str, Any] = {
        **gates,
        "passed_count": int(passed_count),
        "total_count": int(total_count),
        "all_passed": bool(passed_count == total_count),
    }
    return round2_diag, convergence_gates


def _make_gate(measured: float, target: str, passed: bool) -> dict[str, Any]:
    return {
        "measured": round(float(measured), 5),
        "target": target,
        "passed": bool(passed),
    }


def compute_v3_gates(
    ref_4k: np.ndarray,
    gen_4k: np.ndarray,
    md_src: np.ndarray,
    md_gen: np.ndarray,
    motion_res: dict[str, Any],
    masks: dict[str, np.ndarray],
    ribbons_mask_source: str,
    spec: dict[str, Any],
    gray_plate_1080: np.ndarray | None = None,
    clean_maps: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Round 3 (V3) anti-overshoot diagnostics and 11 strict convergence gates."""
    maps = clean_maps if clean_maps is not None else _extract_clean_1080_maps(ref_4k, gen_4k)
    ssim_map = maps["ssim_map"]
    gray_src = maps["gray_src"]
    gray_gen = maps["gray_gen"]
    lap_src = maps["lap_src"]
    lap_gen = maps["lap_gen"]
    plate_gray = gray_plate_1080 if gray_plate_1080 is not None else load_static_plate_1080_gray()

    # 1. Ribbon motion footprint IoU (symmetric Gaussian blur + symmetric > 5.5 threshold)
    md_src_blur = cv2.GaussianBlur(md_src, (11, 11), sigmaX=3.0)
    md_gen_blur = cv2.GaussianBlur(md_gen, (11, 11), sigmaX=3.0)
    rib_dom = masks["ribbon_motion_domain"]
    src_rib_b = (md_src_blur > 5.5) & rib_dom
    gen_rib_b = (md_gen_blur > 5.5) & rib_dom
    rib_src_px = int(np.sum(src_rib_b))
    rib_gen_px = int(np.sum(gen_rib_b))
    rib_inter = int(np.sum(src_rib_b & gen_rib_b))
    rib_union = int(np.sum(src_rib_b | gen_rib_b))
    ribbon_footprint_iou = float(rib_inter) / float(max(1, rib_union))

    # 2. Outer horizon beam excess ratio (anti-overshoot across luminance p98 and motion mean)
    outer_beam_m = masks["outer_beam_mask"]
    beam_lum_p98_src = float(np.percentile(gray_src[outer_beam_m], 98))
    beam_lum_p98_gen = float(np.percentile(gray_gen[outer_beam_m], 98))
    beam_peak_lum_ratio = beam_lum_p98_gen / max(1e-6, beam_lum_p98_src)
    beam_outer_motion_src = float(np.mean(md_src[outer_beam_m]))
    beam_outer_motion_gen = float(np.mean(md_gen[outer_beam_m]))
    beam_outer_motion_ratio = beam_outer_motion_gen / max(1e-6, beam_outer_motion_src)
    horizon_beam_excess_ratio = max(beam_peak_lum_ratio, beam_outer_motion_ratio)

    # 3. Lensing arch shape IoU & top extent ratio vs static_plate_4k
    lensing_dom = masks["lensing_arch_domain"]
    arch_src_b = ((gray_src - plate_gray) > 26.0) & lensing_dom
    arch_gen_b = ((gray_gen - plate_gray) > 26.0) & lensing_dom
    arch_inter = int(np.sum(arch_src_b & arch_gen_b))
    arch_union = int(np.sum(arch_src_b | arch_gen_b))
    lensing_shape_iou = float(arch_inter) / float(max(1, arch_union))

    cy_bh = float(spec["singularity_and_accretion"]["singularity_core"]["center_norm"][1]) * H_1080
    src_rows = np.flatnonzero(np.any(arch_src_b, axis=1))
    gen_rows = np.flatnonzero(np.any(arch_gen_b, axis=1))
    src_top_extent_px = max(0.0, cy_bh - float(src_rows[0])) if src_rows.size > 0 else 0.0
    gen_top_extent_px = max(0.0, cy_bh - float(gen_rows[0])) if gen_rows.size > 0 else 0.0
    arch_top_height_ratio = (
        gen_top_extent_px / max(1e-6, src_top_extent_px) if src_top_extent_px > 0.0 else 0.0
    )

    # 4. Region SSIMs at clean t=1.658s
    ssim_full = float(np.mean(ssim_map))
    ssim_black_hole_lensing = float(np.mean(ssim_map[390:710, 580:1380]))
    ssim_orbital_ring_right_arc = float(np.mean(ssim_map[370:690, 820:1620]))
    right_arc_glyph_ssim = float(np.mean(ssim_map[masks["right_arc_130_530"]]))
    ssim_upper_left_ribbons_vortex = float(np.mean(ssim_map[60:380, 80:880]))
    ssim_bottom_s_river_fan = float(np.mean(ssim_map[630:950, 740:1540]))

    # 5. Combined HF grain energy ratio across ribbons | orbital_ring
    hf_domain = masks["ribbons"] | masks["orbital_ring"]
    hf_grain_src = float(np.mean(lap_src[hf_domain]))
    hf_grain_gen = float(np.mean(lap_gen[hf_domain]))
    hf_grain_energy_ratio = hf_grain_gen / max(1e-6, hf_grain_src)

    v3_diag: dict[str, Any] = {
        "ribbon_footprint_iou": round(ribbon_footprint_iou, 5),
        "ribbon_footprint_src_px": rib_src_px,
        "ribbon_footprint_gen_px": rib_gen_px,
        "ribbon_footprint_area_ratio": round(float(rib_gen_px) / max(1, rib_src_px), 5),
        "horizon_beam_excess_ratio": round(horizon_beam_excess_ratio, 5),
        "beam_peak_lum_ratio": round(beam_peak_lum_ratio, 5),
        "beam_outer_motion_ratio": round(beam_outer_motion_ratio, 5),
        "beam_lum_p98_src": round(beam_lum_p98_src, 3),
        "beam_lum_p98_gen": round(beam_lum_p98_gen, 3),
        "beam_outer_motion_src": round(beam_outer_motion_src, 4),
        "beam_outer_motion_gen": round(beam_outer_motion_gen, 4),
        "lensing_shape_iou": round(lensing_shape_iou, 5),
        "lensing_arch_src_px": int(np.sum(arch_src_b)),
        "lensing_arch_gen_px": int(np.sum(arch_gen_b)),
        "arch_top_height_ratio": round(arch_top_height_ratio, 5),
        "arch_top_extent_src_px": round(src_top_extent_px, 2),
        "arch_top_extent_gen_px": round(gen_top_extent_px, 2),
        "ssim_full": round(ssim_full, 5),
        "ssim_black_hole_lensing": round(ssim_black_hole_lensing, 5),
        "ssim_orbital_ring_right_arc": round(ssim_orbital_ring_right_arc, 5),
        "right_arc_glyph_ssim": round(right_arc_glyph_ssim, 5),
        "ssim_upper_left_ribbons_vortex": round(ssim_upper_left_ribbons_vortex, 5),
        "ssim_bottom_s_river_fan": round(ssim_bottom_s_river_fan, 5),
        "hf_grain_energy_ratio": round(hf_grain_energy_ratio, 5),
        "hf_grain_energy_src": round(hf_grain_src, 4),
        "hf_grain_energy_gen": round(hf_grain_gen, 4),
        "ribbons_mask_source": ribbons_mask_source,
    }

    horizon_ratio = float(motion_res["horizon_motion_ratio"])
    roi_corr = float(motion_res["roi_motion_corr"])

    v3_gates: dict[str, dict[str, Any]] = {
        "roi_motion_corr": _make_gate(roi_corr, ">= 0.80", roi_corr >= 0.80),
        "ribbon_footprint_iou": _make_gate(ribbon_footprint_iou, ">= 0.72", ribbon_footprint_iou >= 0.72),
        "horizon_motion_ratio": _make_gate(horizon_ratio, "0.80 <= val <= 1.20", 0.80 <= horizon_ratio <= 1.20),
        "horizon_beam_excess_ratio": _make_gate(
            horizon_beam_excess_ratio, "<= 1.25", horizon_beam_excess_ratio <= 1.25
        ),
        "lensing_shape_iou": _make_gate(lensing_shape_iou, ">= 0.80", lensing_shape_iou >= 0.80),
        "ssim_full": _make_gate(ssim_full, ">= 0.90", ssim_full >= 0.90),
        "ssim_black_hole_lensing": _make_gate(
            ssim_black_hole_lensing, ">= 0.86", ssim_black_hole_lensing >= 0.86
        ),
        "ssim_orbital_ring_right_arc": _make_gate(
            ssim_orbital_ring_right_arc, ">= 0.86", ssim_orbital_ring_right_arc >= 0.86
        ),
        "ssim_upper_left_ribbons_vortex": _make_gate(
            ssim_upper_left_ribbons_vortex, ">= 0.84", ssim_upper_left_ribbons_vortex >= 0.84
        ),
        "ssim_bottom_s_river_fan": _make_gate(
            ssim_bottom_s_river_fan, ">= 0.86", ssim_bottom_s_river_fan >= 0.86
        ),
        "hf_grain_energy_ratio": _make_gate(
            hf_grain_energy_ratio, "0.90 <= val <= 1.15", 0.90 <= hf_grain_energy_ratio <= 1.15
        ),
    }

    v3_passed_count = sum(1 for g in v3_gates.values() if g["passed"])
    v3_total_count = len(v3_gates)
    v3_convergence_gates: dict[str, Any] = {
        **v3_gates,
        "passed_count": int(v3_passed_count),
        "total_count": int(v3_total_count),
        "all_passed": bool(v3_passed_count == v3_total_count),
    }
    return v3_diag, v3_convergence_gates


def _log_gates(label: str, gate_dict: dict[str, Any]) -> None:
    log(
        f"{label}: {gate_dict['passed_count']}/{gate_dict['total_count']} passed "
        f"(all_passed={gate_dict['all_passed']})"
    )
    for g_name, g_val in gate_dict.items():
        if isinstance(g_val, dict):
            status = "PASS" if g_val["passed"] else "FAIL"
            log(f"  [{status}] {g_name}: {g_val['measured']} (target {g_val['target']})")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    if args.v3_iter is not None:
        out_dir = VERIFY_DIR / f"iter_v3_{args.v3_iter}"
        out_dir.mkdir(parents=True, exist_ok=True)
    elif args.iter is not None:
        out_dir = VERIFY_DIR / f"iter_{args.iter}"
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = VERIFY_DIR

    should_mirror = (args.iter is not None) or (args.v3_iter is not None)

    def mirror_artifact(path: Path) -> None:
        if should_mirror:
            shutil.copy2(path, VERIFY_DIR / path.name)

    with open(ANALYSIS_DIR / "spec.json", "r", encoding="utf-8") as f:
        spec = json.load(f)
    gray_plate_1080 = load_static_plate_1080_gray()

    server, port = start_local_server(PROJECT_ROOT)
    base_url = f"http://127.0.0.1:{port}/index.html"
    file_url = (PROJECT_ROOT / "index.html").as_uri()
    log(f"[1/6] Local server running at {base_url} (output: {out_dir})")

    ui_mask_4k = np.array(Image.open(ANALYSIS_DIR / "ui_mask.png").convert("L")) > 0
    right_mask_4k = np.zeros_like(ui_mask_4k)
    right_mask_4k[:, int(0.88 * W_4K) :] = ui_mask_4k[:, int(0.88 * W_4K) :]
    bottom_mask_4k = np.zeros_like(ui_mask_4k)
    bottom_mask_4k[int(0.70 * H_4K) :, : int(0.88 * W_4K)] = ui_mask_4k[int(0.70 * H_4K) :, : int(0.88 * W_4K)]
    bottom_mask_1080 = cv2.resize(bottom_mask_4k.astype(np.uint8), (W_1080, H_1080), interpolation=cv2.INTER_NEAREST) > 0

    launch_args = [
        "--use-gl=angle",
        "--use-angle=d3d11",
        "--force_high_performance_gpu",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--autoplay-policy=no-user-gesture-required",
    ]

    metrics: dict[str, Any] = {}
    if args.iter is not None:
        metrics["iteration"] = int(args.iter)
    if args.v3_iter is not None:
        metrics["v3_iteration"] = int(args.v3_iter)

    gen_motion_1080: dict[float, np.ndarray] = {}

    try:
        with sync_playwright() as p:
            executable = str(CHROME_EXE) if CHROME_EXE.exists() else None
            browser = p.chromium.launch(headless=True, executable_path=executable, args=launch_args)

            # --- Test 1: file:// zero-CORS & console check ---
            log("[2/6] Testing file:// direct open (zero CORS / console errors)...")
            ctx_file = browser.new_context(viewport={"width": 1280, "height": 720})
            page_file = ctx_file.new_page()
            file_errors: list[str] = []
            page_file.on("console", lambda msg: file_errors.append(msg.text) if msg.type == "error" else None)
            page_file.on("pageerror", lambda err: file_errors.append(str(err)))
            page_file.goto(file_url, wait_until="load")
            page_file.wait_for_function(READINESS_JS, timeout=15000)
            wait_for_settled(page_file)
            page_file.wait_for_timeout(250)
            file_diag = page_file.evaluate("() => window.__SILVER_PALACE_DEBUG__.getDiagnostics()")
            file_shot = np.array(Image.open(io.BytesIO(page_file.screenshot(type="png"))).convert("RGB"))
            metrics["file_protocol_check"] = {
                "url": file_url,
                "console_error_count": len(file_errors),
                "console_errors": file_errors,
                "plate_loaded": file_diag["plateLoaded"],
                "all_textures_loaded": bool(file_diag.get("allTexturesLoaded", file_diag.get("plateLoaded", False))),
                "pixel_std": round(float(np.std(file_shot)), 3),
                "gpu_renderer": file_diag["gpuRenderer"],
            }
            ctx_file.close()

            # --- Test 2 & 3: Native 4K Render, Crops, Side-by-Side & FPS ---
            log("[3/6] Rendering 4K (3840x2160) deterministic frames & measuring FPS...")
            ctx4k = browser.new_context(viewport={"width": 3840, "height": 2160}, device_scale_factor=1)
            page4k = ctx4k.new_page()
            http_errors: list[str] = []
            page4k.on("console", lambda msg: http_errors.append(msg.text) if msg.type == "error" else None)
            page4k.on("pageerror", lambda err: http_errors.append(str(err)))
            page4k.goto(base_url, wait_until="load")
            page4k.wait_for_function(READINESS_JS, timeout=15000)
            page4k.evaluate(
                "() => { window.livelyPropertyListener('resolutionPreset', '4K (3840x2160)'); "
                "window.livelyPropertyListener('colorPreset', 'Original Silver Palace'); }"
            )
            wait_for_settled(page4k)
            page4k.wait_for_timeout(150)

            def capture_4k_at(t_sec: float) -> np.ndarray:
                page4k.evaluate(f"() => {{ window.__SILVER_PALACE_DEBUG__.setDeterministicTime({t_sec}); }}")
                wait_for_settled(page4k)
                raw = page4k.screenshot(type="png")
                return np.array(Image.open(io.BytesIO(raw)).convert("RGB"))

            gen_t166 = capture_4k_at(1.658)
            p_render4k = out_dir / "render_4k.png"
            Image.fromarray(gen_t166).save(p_render4k)
            mirror_artifact(p_render4k)

            p_crops4k = out_dir / "crops_4k_1to1.png"
            render_crops_1to1(gen_t166, p_crops4k)
            mirror_artifact(p_crops4k)

            gen_t0 = capture_4k_at(0.0)
            gen_t4 = capture_4k_at(4.0)
            gen_t8 = capture_4k_at(8.0)

            # Measure live 4K FPS (60-limited & Unlimited) and JS Heap
            page4k.evaluate(
                "() => { window.__SILVER_PALACE_DEBUG__.clearDeterministicTime(); "
                "window.livelyPropertyListener('fpsLimit', '60'); }"
            )
            page4k.wait_for_timeout(2400)
            fps_4k_60 = page4k.evaluate("() => window.__SILVER_PALACE_DEBUG__.getDiagnostics().fps")

            page4k.evaluate("() => { window.livelyPropertyListener('fpsLimit', 'Unlimited'); }")
            page4k.wait_for_timeout(2400)
            diag_4k_unlim = page4k.evaluate("() => window.__SILVER_PALACE_DEBUG__.getDiagnostics()")
            heap_4k = page4k.evaluate(
                "() => performance.memory ? { usedJSHeapSizeMB: performance.memory.usedJSHeapSize / 1048576, "
                "totalJSHeapSizeMB: performance.memory.totalJSHeapSize / 1048576 } : null"
            )
            ctx4k.close()

            # --- Test 4: 1080p Motion Pairs, Live FPS, Presets & Freeze Verification ---
            log("[4/6] Capturing 1080p temporal motion pairs, live FPS & presets/freeze...")
            ctx1080 = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
            page1080 = ctx1080.new_page()
            page1080.goto(base_url, wait_until="load")
            page1080.wait_for_function(READINESS_JS, timeout=15000)
            page1080.evaluate(
                "() => { window.livelyPropertyListener('resolutionPreset', '1080p'); "
                "window.livelyPropertyListener('colorPreset', 'Original Silver Palace'); }"
            )
            wait_for_settled(page1080)

            def grab_1080() -> np.ndarray:
                wait_for_settled(page1080)
                return np.array(Image.open(io.BytesIO(page1080.screenshot(type="png"))).convert("RGB"))

            for t_a, t_b in MOTION_PAIRS:
                for t_val in (t_a, t_b):
                    if t_val not in gen_motion_1080:
                        page1080.evaluate(f"() => {{ window.__SILVER_PALACE_DEBUG__.setDeterministicTime({t_val}); }}")
                        gen_motion_1080[t_val] = grab_1080()

            page1080.evaluate(
                "() => { window.__SILVER_PALACE_DEBUG__.clearDeterministicTime(); "
                "window.livelyPropertyListener('fpsLimit', '60'); }"
            )
            page1080.wait_for_timeout(2200)
            fps_1080_60 = page1080.evaluate("() => window.__SILVER_PALACE_DEBUG__.getDiagnostics().fps")

            page1080.evaluate("() => { window.livelyPropertyListener('fpsLimit', 'Unlimited'); }")
            page1080.wait_for_timeout(2200)
            fps_1080_unlim = page1080.evaluate("() => window.__SILVER_PALACE_DEBUG__.getDiagnostics().fps")

            # Presets visual captures at deterministic t=1.658s
            page1080.evaluate(
                "() => { window.__SILVER_PALACE_DEBUG__.setDeterministicTime(1.658); "
                "window.livelyPropertyListener('colorPreset', 'Original Silver Palace'); }"
            )
            p_orig = grab_1080()

            page1080.evaluate("() => { window.livelyPropertyListener('colorPreset', 'High-Contrast Royal Gold'); }")
            p_gold = grab_1080()

            page1080.evaluate(
                "() => { window.livelyPropertyListener('colorPreset', 'Original Silver Palace'); "
                "window.livelyPropertyListener('hueShift', 60); }"
            )
            p_hue60 = grab_1080()

            # Reset hueShift, switch back to live loop, and test globalSpeed = 0 freeze
            page1080.evaluate(
                "() => { window.livelyPropertyListener('hueShift', 0); "
                "window.__SILVER_PALACE_DEBUG__.clearDeterministicTime(); "
                "window.livelyPropertyListener('globalSpeed', 0); }"
            )
            page1080.wait_for_timeout(120)
            freeze_a = grab_1080()
            page1080.wait_for_timeout(600)
            freeze_b = grab_1080()
            freeze_max_diff = float(np.max(np.abs(freeze_a.astype(np.float32) - freeze_b.astype(np.float32))))
            freeze_mean_diff = float(np.mean(np.abs(freeze_a.astype(np.float32) - freeze_b.astype(np.float32))))
            ctx1080.close()
            browser.close()
    finally:
        server.shutdown()

    # Render 2x2 presets_test.png
    fig, axes = plt.subplots(2, 2, figsize=(19.2, 11.4), dpi=100, facecolor="#0b0e18")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.02, wspace=0.03, hspace=0.10)
    panels = [
        ("1. Original Silver Palace (Default)", p_orig),
        ("2. High-Contrast Royal Gold", p_gold),
        ("3. hueShift = +60 deg", p_hue60),
        (f"4. globalSpeed = 0 (Freeze 600ms max diff = {freeze_max_diff:.1f})", freeze_b),
    ]
    for ax, (title_p, img_p) in zip(axes.flat, panels):
        ax.imshow(cv2.resize(img_p, (960, 540), interpolation=cv2.INTER_AREA))
        ax.set_title(title_p, color="white", fontsize=11)
        ax.set_axis_off()
    fig.suptitle("window.livelyPropertyListener Customization & Freeze Verification", color="white", fontsize=15, fontweight="bold")
    p_presets = out_dir / "presets_test.png"
    fig.savefig(p_presets, facecolor=fig.get_facecolor(), dpi=100)
    plt.close(fig)
    mirror_artifact(p_presets)

    # --- Quantitative Video Comparison & 4K ROI Crops ---
    log("[5/6] Computing SSIM, Delta-E, 4K ROI side-by-side crops & BH center deviation...")
    ref_t0 = read_video_frame_4k(0.0)
    ref_t166 = read_video_frame_4k(1.658)
    ref_t4 = read_video_frame_4k(4.0)
    ref_t8 = read_video_frame_4k(8.0)

    sbs_jobs = [
        (ref_t0, gen_t0, "Side-by-Side Comparison at t = 0.00s (Source right-side UI excluded in metrics)", "side_by_side_t0.png"),
        (ref_t4, gen_t4, "Side-by-Side Comparison at t = 4.00s (Source bottom loading UI excluded in metrics)", "side_by_side_t4.png"),
        (ref_t8, gen_t8, "Side-by-Side Comparison at t = 8.00s (Source bottom loading UI excluded in metrics)", "side_by_side_t8.png"),
    ]
    for r_img, g_img, ttl, fname in sbs_jobs:
        p_sbs = out_dir / fname
        make_side_by_side(r_img, g_img, ttl, p_sbs)
        mirror_artifact(p_sbs)

    p_heatmap = out_dir / "diff_heatmap.png"
    render_diff_heatmap(ref_t166, gen_t166, p_heatmap)
    mirror_artifact(p_heatmap)

    p_roi_crops = out_dir / "roi_crops_side_by_side.png"
    render_roi_crops_side_by_side(ref_t166, gen_t166, p_roi_crops)
    mirror_artifact(p_roi_crops)

    # --- Round 2 & V3 Motion Energy & Convergence Judge ---
    log("[6/6] Computing Round 2 & V3 motion energy, HF grain, anti-overshoot & convergence gates...")
    src_motion_1080: dict[float, np.ndarray] = {}
    for t_a, t_b in MOTION_PAIRS:
        for t_val in (t_a, t_b):
            if t_val not in src_motion_1080:
                src_4k = read_video_frame_4k(t_val)
                src_motion_1080[t_val] = cv2.resize(src_4k, (W_1080, H_1080), interpolation=cv2.INTER_AREA)

    masks_1080, ribbons_mask_source = build_1080p_masks(spec, bottom_mask_1080)
    md_src, md_gen, motion_res = compute_motion_analysis(src_motion_1080, gen_motion_1080, bottom_mask_1080, masks_1080)

    clean_maps = _extract_clean_1080_maps(ref_t166, gen_t166)
    round2_diag, convergence_gates = compute_round2_gates(
        ref_t166,
        gen_t166,
        motion_res,
        masks_1080,
        ribbons_mask_source,
        clean_maps=clean_maps,
    )
    v3_diag, v3_convergence_gates = compute_v3_gates(
        ref_t166,
        gen_t166,
        md_src,
        md_gen,
        motion_res,
        masks_1080,
        ribbons_mask_source,
        spec,
        gray_plate_1080=gray_plate_1080,
        clean_maps=clean_maps,
    )

    p_motion = out_dir / "motion_diff_side_by_side.png"
    render_motion_diff_side_by_side(
        md_src,
        md_gen,
        float(motion_res["horizon_motion_ratio"]),
        float(motion_res["roi_motion_corr"]),
        p_motion,
        ribbon_footprint_iou=float(v3_diag["ribbon_footprint_iou"]),
    )
    mirror_artifact(p_motion)

    # Regional masks at 4K for clean t=1.658s (legacy compatibility section)
    mosaic_mask_4k = np.zeros((H_4K, W_4K), dtype=bool)
    mosaic_mask_4k[int(0.66 * H_4K) :, :] = True
    sky_mask_4k = np.zeros((H_4K, W_4K), dtype=bool)
    sky_mask_4k[: int(0.35 * H_4K), :] = True
    bh_ring_mask_4k = np.zeros((H_4K, W_4K), dtype=bool)
    bh_ring_mask_4k[int(0.15 * H_4K) : int(0.85 * H_4K), int(0.28 * W_4K) : int(0.74 * W_4K)] = True

    bh_ref = measure_bh_center_4k(ref_t166)
    bh_gen = measure_bh_center_4k(gen_t166)
    bh_dx = bh_gen[0] - bh_ref[0]
    bh_dy = bh_gen[1] - bh_ref[1]
    bh_dist = math.hypot(bh_dx, bh_dy)

    metrics["http_4k_console_errors"] = http_errors
    metrics["canvas_4k_resolution"] = [diag_4k_unlim["width"], diag_4k_unlim["height"]]
    metrics["use_float_fbo"] = diag_4k_unlim["useFloatFbo"]
    metrics["gpu_renderer"] = diag_4k_unlim["gpuRenderer"]
    metrics["fps_1080p_limit_60"] = fps_1080_60
    metrics["fps_1080p_unlimited"] = fps_1080_unlim
    metrics["fps_4k_limit_60"] = fps_4k_60
    metrics["fps_4k_unlimited"] = diag_4k_unlim["fps"]
    metrics["js_heap_4k"] = heap_4k
    metrics["global_speed_zero_freeze_600ms"] = {
        "max_pixel_diff_0_255": freeze_max_diff,
        "mean_pixel_diff_0_255": freeze_mean_diff,
    }
    metrics["black_hole_center_4k_px"] = {
        "source_cx_cy_r": [round(v, 2) for v in bh_ref],
        "render_cx_cy_r": [round(v, 2) for v in bh_gen],
        "dx_px": round(bh_dx, 2),
        "dy_px": round(bh_dy, 2),
        "euclidean_error_px": round(bh_dist, 2),
    }
    metrics["image_similarity"] = {
        "clean_t1_66_full_frame": compute_pair_metrics(ref_t166, gen_t166, None),
        "clean_t1_66_mosaic_y_ge_066": compute_pair_metrics(ref_t166, gen_t166, mosaic_mask_4k),
        "clean_t1_66_central_bh_and_rings": compute_pair_metrics(ref_t166, gen_t166, bh_ring_mask_4k),
        "clean_t1_66_upper_sky_y_lt_035": compute_pair_metrics(ref_t166, gen_t166, sky_mask_4k),
        "t0_00_ui_masked": compute_pair_metrics(ref_t0, gen_t0, ~right_mask_4k),
        "t4_00_ui_masked": compute_pair_metrics(ref_t4, gen_t4, ~bottom_mask_4k),
        "t8_00_ui_masked": compute_pair_metrics(ref_t8, gen_t8, ~bottom_mask_4k),
    }
    metrics["motion_analysis"] = motion_res
    metrics["round2_diagnostics"] = round2_diag
    metrics["convergence_gates"] = convergence_gates
    metrics["v3_diagnostics"] = v3_diag
    metrics["v3_convergence_gates"] = v3_convergence_gates

    p_metrics = out_dir / "metrics.json"
    with open(p_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    mirror_artifact(p_metrics)

    _log_gates("Round 2 Convergence Gates", convergence_gates)
    _log_gates("Round 3 (V3) Convergence Gates", v3_convergence_gates)

    log(f"Verification complete. Saved metrics.json and all visual comparison PNGs in {out_dir}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
