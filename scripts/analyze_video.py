# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "opencv-python-headless>=4.10",
#   "numpy>=1.26",
#   "scipy>=1.13",
#   "pillow>=10.4",
#   "matplotlib>=3.9",
#   "scikit-image>=0.24",
# ]
# ///
"""Quantitative Phase 1 analyzer for Silver_Palace_07_25.mkv.

Extracts video metadata, UI occlusion masks/timings, black hole & accretion
geometry, CIE LAB/RGB/HEX color palettes, optical-flow motion fields,
orbital ring kymographs (rotation + brightness wave), loop periodicity, and
visual diagnostic plots into ./analysis/.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Wedge
import numpy as np
from PIL import Image
from scipy import ndimage, signal
from skimage.color import rgb2lab


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH = PROJECT_ROOT / "Silver_Palace_07_25.mkv"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
FRAMES_KEY_DIR = ANALYSIS_DIR / "frames_key"

W_4K = 3840
H_4K = 2160
W_AN = 1280
H_AN = 720
FPS_AN = 30.0


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_clean_number(val: Any) -> Any:
    """Recursively convert numpy types and verify finite JSON numbers."""
    if isinstance(val, dict):
        return {str(k): ensure_clean_number(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [ensure_clean_number(v) for v in val]
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered: {f}")
        return round(f, 6)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Probe container, stream metadata, and exact frame PTS spacing."""
    if not video_path.exists():
        raise FileNotFoundError(f"Source video not found: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    probe = json.loads(res.stdout)

    vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    astreams = [s for s in probe["streams"] if s["codec_type"] == "audio"]

    pts_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    pts_res = subprocess.run(pts_cmd, capture_output=True, text=True, check=True)
    pts_vals = [float(line.strip()) for line in pts_res.stdout.splitlines() if line.strip()]
    pts_arr = np.array(sorted(pts_vals), dtype=np.float64)
    dts = np.diff(pts_arr) if len(pts_arr) > 1 else np.array([0.0])

    num, den = vstream["r_frame_rate"].split("/")
    fps_nominal = float(num) / float(den)
    expected_dt = 1.0 / fps_nominal
    max_dt_dev = float(np.max(np.abs(dts - expected_dt))) if len(dts) else 0.0
    is_cfr = max_dt_dev < 0.002

    pix_fmt = vstream.get("pix_fmt", "")
    bit_depth = 10 if "10" in pix_fmt else (12 if "12" in pix_fmt else 8)

    return {
        "file_path": str(video_path),
        "file_size_bytes": int(probe["format"]["size"]),
        "container_format": probe["format"].get("format_name"),
        "duration_container_sec": float(probe["format"]["duration"]),
        "duration_video_sec": float(pts_arr[-1] + expected_dt) if len(pts_arr) else float(probe["format"]["duration"]),
        "width": int(vstream["width"]),
        "height": int(vstream["height"]),
        "aspect_ratio": vstream.get("display_aspect_ratio", "16:9"),
        "fps_nominal": fps_nominal,
        "frame_count_exact": int(len(pts_arr)),
        "is_cfr": is_cfr,
        "max_pts_jitter_sec": max_dt_dev,
        "codec_name": vstream.get("codec_name"),
        "profile": vstream.get("profile"),
        "pix_fmt": pix_fmt,
        "bit_depth": bit_depth,
        "color_space": vstream.get("color_space"),
        "color_transfer": vstream.get("color_transfer"),
        "color_primaries": vstream.get("color_primaries"),
        "color_range": vstream.get("color_range"),
        "bitrate_bps": int(probe["format"].get("bit_rate", 0)),
        "has_audio": len(astreams) > 0,
        "audio_codec": astreams[0].get("codec_name") if astreams else None,
        "audio_sample_rate": int(astreams[0].get("sample_rate", 0)) if astreams else None,
    }


def decode_analysis_stream(video_path: Path) -> np.ndarray:
    """Decode video at 30 fps / 1280x720 gray uint8 (~470 MB)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={int(FPS_AN)},scale={W_AN}:{H_AN}:flags=lanczos,format=gray",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    frame_bytes = W_AN * H_AN
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    gray_list: list[np.ndarray] = []
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        gray_list.append(np.frombuffer(buf, dtype=np.uint8).reshape((H_AN, W_AN)).copy())

    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg decode failed ({ret}): {stderr_out}")

    return np.stack(gray_list, axis=0)


def read_4k_frame(video_path: Path, time_sec: float) -> np.ndarray:
    """Extract a single native 3840x2160 BGR frame using ffmpeg accurate seek."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{time_sec:.4f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    expected = W_4K * H_4K * 3
    if len(res.stdout) != expected:
        raise RuntimeError(f"Unexpected 4K frame byte size at t={time_sec}: {len(res.stdout)} != {expected}")
    return np.frombuffer(res.stdout, dtype=np.uint8).reshape((H_4K, W_4K, 3)).copy()


def contiguous_true_ranges(mask: np.ndarray, fps: float) -> list[dict[str, Any]]:
    """Convert a 1D boolean array into contiguous frame/time intervals."""
    ranges: list[dict[str, Any]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        ranges.append(
            {
                "start_frame": int(i),
                "end_frame": int(j),
                "start_sec": float(i / fps),
                "end_sec": float((j + 1) / fps),
                "duration_sec": float((j - i + 1) / fps),
            }
        )
        i = j + 1
    return ranges


def chunked_percentiles(arr_u8: np.ndarray, qs: list[float], n_chunks: int = 8) -> list[np.ndarray]:
    """Compute exact temporal percentiles across axis=0 in row chunks to keep peak RAM tiny."""
    _, h, w = arr_u8.shape
    outs = [np.empty((h, w), dtype=np.float32) for _ in qs]
    rows = np.array_split(np.arange(h), n_chunks)
    for r_idx in rows:
        y0, y1 = int(r_idx[0]), int(r_idx[-1]) + 1
        res = np.percentile(arr_u8[:, y0:y1, :], qs, axis=0)
        for qi in range(len(qs)):
            outs[qi][y0:y1, :] = res[qi]
    return outs


def detect_ui_overlays(
    video_path: Path,
    frames_gray: np.ndarray,
    metadata: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, list[float]]:
    """Automatically detect UI overlays, exact 60fps timings, and 4K pixel masks."""
    n_frames = frames_gray.shape[0]
    w_s, h_s = 640, 360

    f360 = np.empty((n_frames, h_s, w_s), dtype=np.uint8)
    hp360 = np.empty((n_frames, h_s, w_s), dtype=np.uint8)
    for idx in range(n_frames):
        small = cv2.resize(frames_gray[idx], (w_s, h_s), interpolation=cv2.INTER_AREA)
        f360[idx] = small
        blur = cv2.GaussianBlur(small, (0, 0), sigmaX=1.0)
        hp360[idx] = cv2.absdiff(small, blur)

    def extract_boxes(seed_mask: np.ndarray, dilate_wh: tuple[int, int], min_area: int) -> list[tuple[int, int, int, int]]:
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, dilate_wh)
        dil = cv2.dilate((seed_mask.astype(np.uint8) * 255), ker)
        num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
        boxes: list[tuple[int, int, int, int]] = []
        for lbl in range(1, num_lbl):
            x, y, w, h, area = stats[lbl]
            if area >= min_area:
                boxes.append((int(x), int(y), int(x + w), int(y + h)))
        return boxes

    # 1) Right-side transient HUD (present near start, absent across 90%+ of t >= 1.2s)
    early_n = min(8, n_frames)
    late_start = min(n_frames - 1, int(1.2 * FPS_AN))
    early_med_img = np.median(f360[:early_n], axis=0).astype(np.float32)
    early_med_hp = np.median(hp360[:early_n], axis=0).astype(np.float32)
    early_std = np.std(f360[:early_n].astype(np.float32), axis=0)
    late_p90_img = np.percentile(f360[late_start:], 90, axis=0).astype(np.float32)
    late_med_hp = np.median(hp360[late_start:], axis=0).astype(np.float32)

    early_ui_seed = ((early_med_img - late_p90_img) > 22.0) & ((early_med_hp - late_med_hp) > 4.5) & (early_std < 6.0)
    early_boxes = extract_boxes(early_ui_seed, (10, 8), min_area=30)
    verified_right_boxes: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in early_boxes:
        patch0 = float(hp360[0, y1:y2, x1:x2].mean())
        patch_late = float(late_med_hp[y1:y2, x1:x2].mean())
        if patch0 > patch_late * 1.35 and x1 > int(0.85 * w_s):
            verified_right_boxes.append((x1, y1, x2, y2))
    verified_right_boxes.sort(key=lambda b: b[1])

    # 2) Bottom-center loading overlay: present in middle ~[4s..16.3s], absent in clean frames
    mid_lo = min(n_frames - 2, int(4.0 * FPS_AN))
    mid_hi = min(n_frames - 1, int(14.5 * FPS_AN))
    mid_med_img = np.median(f360[mid_lo:mid_hi], axis=0).astype(np.float32)
    mid_med_hp = np.median(hp360[mid_lo:mid_hi], axis=0).astype(np.float32)

    late_load_lo = min(n_frames - 2, int(14.0 * FPS_AN))
    late_load_hi = min(n_frames - 1, int(16.3 * FPS_AN))
    late_load_img = np.median(f360[late_load_lo:late_load_hi], axis=0).astype(np.float32)
    late_load_hp = np.median(hp360[late_load_lo:late_load_hi], axis=0).astype(np.float32)

    # Identify frames where the static middle overlay is OFF by measuring sharp-text intensity drop
    y_bot_scan = int(0.68 * h_s)
    mid_sub = mid_med_img[y_bot_scan:, :]
    mid_hp_sub = mid_med_hp[y_bot_scan:, :]
    drop_scores = np.empty(n_frames, dtype=np.float32)
    for idx in range(n_frames):
        sub_i = f360[idx, y_bot_scan:, :].astype(np.float32)
        sub_hp = hp360[idx, y_bot_scan:, :].astype(np.float32)
        drop_map = np.maximum(0.0, mid_sub - sub_i) * ((mid_hp_sub - sub_hp) > 3.5)
        drop_scores[idx] = float(np.percentile(drop_map, 99.6))

    max_drop = float(np.max(drop_scores))
    clean_bottom_indices = np.where(drop_scores > max(12.0, 0.45 * max_drop))[0]
    if len(clean_bottom_indices) == 0:
        clean_bottom_indices = np.array([int(np.argmax(drop_scores))])

    clean_bot_img = np.median(f360[clean_bottom_indices], axis=0).astype(np.float32)
    clean_bot_hp = np.median(hp360[clean_bottom_indices], axis=0).astype(np.float32)

    # Detect stationary loading text & progress bar across mid & late loading stages (without mid_p95 orbital beads)
    bottom_ui_seed = (
        ((mid_med_img - clean_bot_img) > 16.0) & ((mid_med_hp - clean_bot_hp) > 3.0)
    ) | (
        ((late_load_img - clean_bot_img) > 16.0) & ((late_load_hp - clean_bot_hp) > 3.0)
    )
    bottom_ui_seed[: int(0.80 * h_s), :] = False
    bottom_ui_seed[:, : int(0.22 * w_s)] = False
    bottom_ui_seed[:, int(0.78 * w_s) :] = False

    bottom_boxes_raw = extract_boxes(bottom_ui_seed, (26, 14), min_area=50)
    verified_bottom_boxes = [
        (x1, y1, x2, y2)
        for (x1, y1, x2, y2) in bottom_boxes_raw
        if 0.5 * (y1 + y2) > 0.80 * h_s and x2 > int(0.22 * w_s) and x1 < int(0.78 * w_s)
    ]

    if verified_bottom_boxes:
        bx1 = max(0, min(b[0] for b in verified_bottom_boxes) - 16)
        by1 = max(0, min(b[1] for b in verified_bottom_boxes) - 4)
        bx2 = min(w_s, max(b[2] for b in verified_bottom_boxes) + 16)
        by2 = min(h_s, max(b[3] for b in verified_bottom_boxes) + 8)
        bottom_bbox_360 = (bx1, by1, bx2, by2)
    else:
        bottom_bbox_360 = None

    # Scan remaining outer border for any stationary cursor/watermark
    excl_mask = np.zeros((h_s, w_s), dtype=bool)
    for x1, y1, x2, y2 in verified_right_boxes:
        excl_mask[max(0, y1 - 12) : min(h_s, y2 + 12), max(0, x1 - 12) : min(w_s, x2 + 12)] = True
    if bottom_bbox_360 is not None:
        x1, y1, x2, y2 = bottom_bbox_360
        excl_mask[max(0, y1 - 12) : min(h_s, y2 + 12), max(0, x1 - 12) : min(w_s, x2 + 12)] = True

    border_mask = np.zeros((h_s, w_s), dtype=bool)
    border_mask[: int(0.10 * h_s), :] = True
    border_mask[int(0.90 * h_s) :, :] = True
    border_mask[:, : int(0.10 * w_s)] = True
    border_mask[:, int(0.90 * w_s) :] = True
    border_mask &= ~excl_mask
    border_hp_med = np.median(hp360, axis=0) * border_mask
    other_ui_blobs = extract_boxes(border_hp_med > 16.0, (6, 6), min_area=40)
    other_ui_detected = False
    for ox1, oy1, ox2, oy2 in other_ui_blobs:
        patch_std = float(np.std(f360[:, oy1:oy2, ox1:ox2].astype(np.float32), axis=0).mean())
        patch_hp = float(border_hp_med[oy1:oy2, ox1:ox2].mean())
        if patch_hp > 16.0 and patch_std < 3.0:
            other_ui_detected = True

    def scale_360_to_4k(b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        sx, sy = W_4K / w_s, H_4K / h_s
        return (
            max(0, int(round(b[0] * sx))),
            max(0, int(round(b[1] * sy))),
            min(W_4K, int(round(b[2] * sx))),
            min(H_4K, int(round(b[3] * sy))),
        )

    right_union_4k = None
    if verified_right_boxes:
        rx1 = max(0, min(b[0] for b in verified_right_boxes) - 6)
        ry1 = max(0, min(b[1] for b in verified_right_boxes) - 6)
        rx2 = min(w_s, max(b[2] for b in verified_right_boxes) + 6)
        ry2 = min(h_s, max(b[3] for b in verified_right_boxes) + 6)
        right_union_4k = scale_360_to_4k((rx1, ry1, rx2, ry2))

    bottom_union_4k = scale_360_to_4k(bottom_bbox_360) if bottom_bbox_360 is not None else None

    fps_native = float(metadata["fps_nominal"])
    n_native = int(metadata["frame_count_exact"])
    right_active_60 = np.zeros(n_native, dtype=bool)
    bottom_active_60 = np.zeros(n_native, dtype=bool)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        right_raw = tmp_path / "right_60.raw"
        bottom_raw = tmp_path / "bottom_60.raw"

        if right_union_4k is not None and bottom_union_4k is not None:
            rx1, ry1, rx2, ry2 = right_union_4k
            rw, rh = rx2 - rx1, ry2 - ry1
            right_w, right_h = max(32, rw // 2), max(64, rh // 2)
            bx1, by1, bx2, by2 = bottom_union_4k
            bw, bh = bx2 - bx1, by2 - by1
            bottom_w, bottom_h = max(128, bw // 2), max(64, bh // 2)
            fc = (
                f"[0:v]split=2[vr][vb];"
                f"[vr]crop={rw}:{rh}:{rx1}:{ry1},scale={right_w}:{right_h},format=gray[outr];"
                f"[vb]crop={bw}:{bh}:{bx1}:{by1},scale={bottom_w}:{bottom_h},format=gray[outb]"
            )
            cmd60 = [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-filter_complex",
                fc,
                "-map",
                "[outr]",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                str(right_raw),
                "-map",
                "[outb]",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                str(bottom_raw),
            ]
            subprocess.run(cmd60, check=True)
        elif right_union_4k is not None:
            rx1, ry1, rx2, ry2 = right_union_4k
            rw, rh = rx2 - rx1, ry2 - ry1
            right_w, right_h = max(32, rw // 2), max(64, rh // 2)
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-i", str(video_path),
                    "-vf", f"crop={rw}:{rh}:{rx1}:{ry1},scale={right_w}:{right_h},format=gray",
                    "-f", "rawvideo", "-pix_fmt", "gray", str(right_raw),
                ],
                check=True,
            )
        elif bottom_union_4k is not None:
            bx1, by1, bx2, by2 = bottom_union_4k
            bw, bh = bx2 - bx1, by2 - by1
            bottom_w, bottom_h = max(128, bw // 2), max(64, bh // 2)
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-i", str(video_path),
                    "-vf", f"crop={bw}:{bh}:{bx1}:{by1},scale={bottom_w}:{bottom_h},format=gray",
                    "-f", "rawvideo", "-pix_fmt", "gray", str(bottom_raw),
                ],
                check=True,
            )

        if right_union_4k is not None and right_raw.exists():
            r_bytes = np.fromfile(right_raw, dtype=np.uint8)
            r_cnt = len(r_bytes) // (right_w * right_h)
            r_frames = r_bytes[: r_cnt * right_w * right_h].reshape(-1, right_h, right_w).astype(np.float32)
            r_clean = np.median(r_frames[min(100, len(r_frames) - 1) :], axis=0)
            r_hp = np.empty_like(r_frames)
            for idx in range(len(r_frames)):
                r_hp[idx] = np.abs(r_frames[idx] - cv2.GaussianBlur(r_frames[idx], (0, 0), sigmaX=2.2))
            r_hp_clean = np.median(r_hp[min(100, len(r_hp) - 1) :], axis=0)
            r_btn_mask = ((r_frames[0] - r_clean) > 25.0) & ((r_hp[0] - r_hp_clean) > 8.0)
            if np.sum(r_btn_mask) < 20:
                r_btn_mask = (r_frames[0] - r_clean) > 18.0
            r_curve = (r_hp[:, r_btn_mask] - r_hp_clean[r_btn_mask][None, :]).mean(axis=1)
            r_floor = float(np.median(r_curve[min(120, len(r_curve) - 1) :]))
            r_peak = float(np.max(r_curve[: min(60, len(r_curve))]))
            r_thresh = r_floor + 0.14 * max(1.0, r_peak - r_floor)
            r_flag = ndimage.binary_closing(r_curve > max(r_thresh, 3.5), structure=np.ones(5, dtype=bool))
            right_active_60[: len(r_flag)] = r_flag

        if bottom_union_4k is not None and bottom_raw.exists():
            b_bytes = np.fromfile(bottom_raw, dtype=np.uint8)
            b_cnt = len(b_bytes) // (bottom_w * bottom_h)
            b_frames = b_bytes[: b_cnt * bottom_w * bottom_h].reshape(-1, bottom_h, bottom_w).astype(np.float32)
            b_clean_idx60 = [int(i * (fps_native / FPS_AN)) for i in clean_bottom_indices if int(i * (fps_native / FPS_AN)) < len(b_frames)]
            b_clean_img = np.median(b_frames[b_clean_idx60], axis=0)
            b_mid = np.median(b_frames[len(b_frames) // 3 : 2 * len(b_frames) // 3], axis=0)
            b_mid_hp = np.abs(b_mid - cv2.GaussianBlur(b_mid, (0, 0), sigmaX=2.2))
            b_clean_hp = np.abs(b_clean_img - cv2.GaussianBlur(b_clean_img, (0, 0), sigmaX=2.2))
            b_static_text_mask = ((b_mid - b_clean_img) > 22.0) & ((b_mid_hp - b_clean_hp) > 4.0)
            if np.sum(b_static_text_mask) < 30:
                b_static_text_mask = (b_mid - b_clean_img) > 18.0
            b_curve = (b_frames[:, b_static_text_mask] - b_clean_img[b_static_text_mask][None, :]).mean(axis=1)
            b_floor = float(np.percentile(b_curve, 3))
            b_peak = float(np.percentile(b_curve, 90))
            b_thresh = b_floor + 0.10 * max(1.0, b_peak - b_floor)
            b_flag = ndimage.binary_closing(b_curve > max(b_thresh, 5.0), structure=np.ones(5, dtype=bool))
            bottom_active_60[: len(b_flag)] = b_flag

    any_ui_60 = right_active_60 | bottom_active_60
    clean_60 = ~any_ui_60
    clean_intervals = contiguous_true_ranges(clean_60, fps_native)
    right_intervals = contiguous_true_ranges(right_active_60, fps_native)
    bottom_intervals = contiguous_true_ranges(bottom_active_60, fps_native)

    clean_sample_times: list[float] = []
    for iv in clean_intervals:
        if iv["duration_sec"] >= 0.35:
            mid = 0.5 * (iv["start_sec"] + iv["end_sec"])
            clean_sample_times.append(round(mid, 3))
            if iv["duration_sec"] >= 1.0:
                clean_sample_times.append(round(iv["start_sec"] + 0.30 * iv["duration_sec"], 3))
                clean_sample_times.append(round(iv["start_sec"] + 0.70 * iv["duration_sec"], 3))
        elif iv["duration_sec"] >= 0.08:
            clean_sample_times.append(round(iv["end_sec"] - 0.03, 3))
    clean_sample_times = sorted(set(clean_sample_times))
    if not clean_sample_times:
        clean_sample_times = [round(float(clean_bottom_indices[0]) / FPS_AN, 3)]

    t_clean_ref = clean_sample_times[0]
    frame_clean_4k = read_4k_frame(video_path, t_clean_ref)
    clean_gray_4k = cv2.cvtColor(frame_clean_4k, cv2.COLOR_BGR2GRAY).astype(np.float32)
    clean_ref_stack = [clean_gray_4k]
    for extra_t in clean_sample_times[1:3]:
        clean_ref_stack.append(cv2.cvtColor(read_4k_frame(video_path, extra_t), cv2.COLOR_BGR2GRAY).astype(np.float32))
    clean_gray_4k_med = np.median(np.stack(clean_ref_stack, axis=0), axis=0)

    ui_mask_4k = np.zeros((H_4K, W_4K), dtype=np.uint8)
    regions_out: list[dict[str, Any]] = []

    if verified_right_boxes:
        t_right_active = right_intervals[0]["start_sec"] + 0.02 if right_intervals else 0.0
        frame_right_4k = read_4k_frame(video_path, t_right_active)
        right_gray_4k = cv2.cvtColor(frame_right_4k, cv2.COLOR_BGR2GRAY).astype(np.float32)

        button_names = ["settings_button", "login_button", "exit_button"]
        for idx, box_360 in enumerate(verified_right_boxes):
            x1, y1, x2, y2 = scale_360_to_4k(box_360)
            px1, py1 = max(0, x1 - 24), max(0, y1 - 24)
            px2, py2 = min(W_4K, x2 + 24), min(H_4K, y2 + 24)
            r_patch = right_gray_4k[py1:py2, px1:px2]
            c_patch = clean_gray_4k_med[py1:py2, px1:px2]
            r_hp = np.abs(r_patch - cv2.GaussianBlur(r_patch, (0, 0), sigmaX=3.0))
            roi_mask = (((r_patch - c_patch) > 20.0) & (r_hp > 5.0)).astype(np.uint8) * 255
            ker4k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            roi_mask = cv2.dilate(roi_mask, ker4k)
            ys, xs = np.where(roi_mask > 0)
            if len(xs) > 0:
                tx1, ty1 = int(px1 + xs.min()), int(py1 + ys.min())
                tx2, ty2 = int(px1 + xs.max() + 1), int(py1 + ys.max() + 1)
                ui_mask_4k[py1:py2, px1:px2] = np.maximum(ui_mask_4k[py1:py2, px1:px2], roi_mask)
            else:
                tx1, ty1, tx2, ty2 = px1, py1, px2, py2
                ui_mask_4k[ty1:ty2, tx1:tx2] = 255

            name = button_names[idx] if idx < len(button_names) else f"right_ui_{idx}"
            regions_out.append(
                {
                    "name": name,
                    "bbox_4k_px": [tx1, ty1, tx2, ty2],
                    "bbox_norm": [tx1 / W_4K, ty1 / H_4K, tx2 / W_4K, ty2 / H_4K],
                    "active_intervals_sec": right_intervals,
                    "area_percent": 100.0 * float(np.sum(ui_mask_4k[ty1:ty2, tx1:tx2] > 0)) / (W_4K * H_4K),
                }
            )

    if bottom_union_4k is not None:
        bx1, by1, bx2, by2 = bottom_union_4k
        sample_ts = [t for t in [4.2, 6.5, 9.0, 11.5, 14.2, 16.2] if t < metadata["duration_video_sec"] - 0.35]
        if not sample_ts and bottom_intervals:
            biv = bottom_intervals[0]
            sample_ts = [biv["start_sec"] + 0.5 * biv["duration_sec"]]
        b_crops = []
        for ts in sample_ts:
            f4k = read_4k_frame(video_path, ts)
            g4k = cv2.cvtColor(f4k, cv2.COLOR_BGR2GRAY).astype(np.float32)
            b_crops.append(g4k[by1:by2, bx1:bx2])
        b_stack = np.stack(b_crops, axis=0)
        b_med4k = np.median(b_stack, axis=0)
        b_last4k = b_stack[-1]
        b_clean4k = clean_gray_4k_med[by1:by2, bx1:bx2]
        b_hp4k = np.abs(b_med4k - cv2.GaussianBlur(b_med4k, (0, 0), sigmaX=4.0))
        b_last_hp4k = np.abs(b_last4k - cv2.GaussianBlur(b_last4k, (0, 0), sigmaX=4.0))
        b_ui_mask = ((b_med4k - b_clean4k > 18.0) & (b_hp4k > 4.5)) | ((b_last4k - b_clean4k > 24.0) & (b_last_hp4k > 6.5))
        roi_mask = (b_ui_mask.astype(np.uint8)) * 255
        ker4k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 17))
        roi_mask = cv2.dilate(roi_mask, ker4k)
        ys, xs = np.where(roi_mask > 0)
        if len(xs) > 0:
            tx1, ty1 = int(bx1 + xs.min()), int(by1 + ys.min())
            tx2, ty2 = int(bx1 + xs.max() + 1), int(by1 + ys.max() + 1)
            ui_mask_4k[by1:by2, bx1:bx2] = np.maximum(ui_mask_4k[by1:by2, bx1:bx2], roi_mask)
        else:
            tx1, ty1, tx2, ty2 = bx1, by1, bx2, by2
            ui_mask_4k[ty1:ty2, tx1:tx2] = 255

        regions_out.append(
            {
                "name": "bottom_loading_overlay",
                "bbox_4k_px": [tx1, ty1, tx2, ty2],
                "bbox_norm": [tx1 / W_4K, ty1 / H_4K, tx2 / W_4K, ty2 / H_4K],
                "active_intervals_sec": bottom_intervals,
                "area_percent": 100.0 * float(np.sum(ui_mask_4k[ty1:ty2, tx1:tx2] > 0)) / (W_4K * H_4K),
            }
        )

    ui_mask_an = ui_mask_4k.reshape(H_AN, H_4K // H_AN, W_AN, W_4K // W_AN).max(axis=(1, 3))
    ui_mask_an = np.where(ui_mask_an > 0, 255, 0).astype(np.uint8)

    all_ui_covered_by_clean = any(iv["duration_sec"] >= 0.1 for iv in clean_intervals)
    permanent_occlusion = not all_ui_covered_by_clean

    ui_detection = {
        "ui_detected": len(regions_out) > 0,
        "other_ui_or_cursor_detected": other_ui_detected,
        "regions": regions_out,
        "clean_ui_free_intervals_sec": clean_intervals,
        "clean_reference_timestamps_sec": clean_sample_times,
        "permanent_occlusion_exists": permanent_occlusion,
        "inpainted_region": [
            {
                "name": r["name"],
                "bbox_4k_px": r["bbox_4k_px"],
                "source_strategy": "Clean unoccluded pixels available at clean_ui_free_intervals_sec (no permanent pixel loss)",
            }
            for r in regions_out
        ],
        "right_active_mask_60fps_summary": {
            "active_frame_count": int(np.sum(right_active_60)),
            "total_frames": int(n_native),
        },
        "bottom_active_mask_60fps_summary": {
            "active_frame_count": int(np.sum(bottom_active_60)),
            "total_frames": int(n_native),
        },
    }

    return ui_detection, ui_mask_4k, ui_mask_an, clean_sample_times


def extract_keyframes_4k(
    video_path: Path,
    clean_sample_times: list[float],
    out_dir: Path,
) -> list[str]:
    """Save lossless 4K representative frames into analysis/frames_key/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.png"):
        stale.unlink()
    saved: list[str] = []

    targets: list[tuple[float, str]] = [(0.0, "frame_t00.00s_right_ui.png")]
    clean_early = [t for t in clean_sample_times if t < 5.0]
    clean_late = [t for t in clean_sample_times if t > 14.0]
    if clean_early:
        t_ce = clean_early[len(clean_early) // 2]
        targets.append((t_ce, f"frame_t{t_ce:05.2f}s_clean_early.png"))
    if clean_late:
        t_cl = clean_late[-1]
        targets.append((t_cl, f"frame_t{t_cl:05.2f}s_clean_late.png"))

    for t in [4.0, 6.0, 8.0, 10.0, 12.0, 14.0]:
        targets.append((t, f"frame_t{t:05.2f}s_cycle.png"))

    for ts, fname in targets:
        bgr = read_4k_frame(video_path, ts)
        out_path = out_dir / fname
        Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(out_path, optimize=False)
        saved.append(str(out_path))
    return saved


def fit_circle_least_squares(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle fit returning (cx, cy, r)."""
    A = np.column_stack([2.0 * xs, 2.0 * ys, np.ones_like(xs)])
    b = xs**2 + ys**2
    params, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = params
    r = math.sqrt(max(1e-6, c + cx**2 + cy**2))
    return float(cx), float(cy), float(r)


def measure_black_hole_and_accretion_4k(clean_frames_4k: list[np.ndarray]) -> dict[str, Any]:
    """Measure black hole core, photon ring, lensing arch, and horizontal horizon at 4K."""
    lum = np.mean([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in clean_frames_4k], axis=0)

    x0, x1 = int(0.42 * W_4K), int(0.58 * W_4K)
    y0, y1 = int(0.36 * H_4K), int(0.64 * H_4K)
    crop = lum[y0:y1, x0:x1]

    # Isolate the event horizon interior via topological enclosure inside the bright photon ring:
    # outer dark sky touches the crop border, so binary_fill_holes ONLY fills the enclosed singularity disk!
    bright_ring = (crop > 105.0).astype(np.uint8)
    ker_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    bright_closed = cv2.morphologyEx(bright_ring, cv2.MORPH_CLOSE, ker_bridge)
    filled = ndimage.binary_fill_holes(bright_closed > 0)
    enclosed_dark = (filled & (bright_closed == 0)).astype(np.uint8)

    num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(enclosed_dark, connectivity=8)
    if num_lbl > 1:
        ch, cw = crop.shape[0] * 0.5, crop.shape[1] * 0.5
        best_lbl = 1
        best_score = -1.0
        for lbl in range(1, num_lbl):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            dist_c = math.hypot(centroids[lbl][0] - cw, centroids[lbl][1] - ch)
            score = area / (1.0 + 0.01 * dist_c)
            if score > best_score:
                best_score = score
                best_lbl = lbl
        core_comp = (labels == best_lbl).astype(np.uint8)
    else:
        core_comp = (crop < 45.0).astype(np.uint8)

    contours, _ = cv2.findContours(core_comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    pts = cnt[:, 0, :].astype(np.float64)
    pts[:, 0] += x0
    pts[:, 1] += y0

    cx, cy, r_core_contour = fit_circle_least_squares(pts[:, 0], pts[:, 1])
    ellipse = cv2.fitEllipse(cnt.astype(np.float32))
    _, (ew, eh), _ = ellipse
    rx_e, ry_e = min(ew, eh) / 2.0, max(ew, eh) / 2.0

    thetas_deg = np.arange(-180, 180, 1, dtype=np.float64)
    thetas_rad = np.deg2rad(thetas_deg)
    radii = np.arange(0, 1100, 1, dtype=np.float64)

    map_x = (cx + radii[None, :] * np.cos(thetas_rad)[:, None]).astype(np.float32)
    map_y = (cy + radii[None, :] * np.sin(thetas_rad)[:, None]).astype(np.float32)
    polar_lum = cv2.remap(lum, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    r_int_lim = int(max(10, round(0.85 * r_core_contour)))
    yy_i, xx_i = np.ogrid[y0:y1, x0:x1]
    dist_core = np.sqrt((xx_i - cx) ** 2 + (yy_i - cy) ** 2)
    interior_vals = crop[dist_core <= r_int_lim]

    def measure_sector_profile(angle_mask: np.ndarray) -> dict[str, float]:
        prof = np.median(polar_lum[angle_mask], axis=0)
        prof_s = ndimage.gaussian_filter1d(prof, sigma=2.0)
        i_in_end = max(12, int(0.65 * r_core_contour))
        i_out_start = min(len(prof_s) - 20, max(int(r_core_contour * 3.5), int(r_core_contour + 120)))
        base_in = float(np.median(prof_s[:i_in_end]))
        base_out = float(np.median(prof_s[i_out_start:]))
        search_start = max(10, int(0.85 * r_core_contour))
        search_end = min(len(prof_s) - 1, int(r_core_contour * 2.5))
        peak_rel = int(np.argmax(prof_s[search_start:search_end]))
        r_peak = float(search_start + peak_rel)
        peak_val = float(prof_s[int(r_peak)])

        half_in = base_in + 0.5 * (peak_val - base_in)
        r_inner = float(r_core_contour)
        for r in range(int(r_peak), max(1, int(0.5 * r_core_contour)), -1):
            if prof_s[r] <= half_in:
                r_inner = float(r)
                break

        half_out = base_out + 0.5 * (peak_val - base_out)
        low_out = base_out + 0.15 * (peak_val - base_out)
        r_outer_50 = r_peak
        r_outer_15 = r_peak
        found_50 = False
        for r in range(int(r_peak), len(prof_s) - 1):
            if not found_50 and prof_s[r] <= half_out:
                r_outer_50 = float(r)
                found_50 = True
            if prof_s[r] <= low_out:
                r_outer_15 = float(r)
                break
        return {
            "r_inner_px": r_inner,
            "r_peak_px": r_peak,
            "r_outer_50pct_px": r_outer_50,
            "r_outer_15pct_px": r_outer_15,
            "thickness_fwhm_px": max(1.0, r_outer_50 - r_inner),
            "peak_luminance_0_255": peak_val,
        }

    mask_upper_arch = (thetas_deg >= -135) & (thetas_deg <= -45)
    mask_lower_rim = (thetas_deg >= 45) & (thetas_deg <= 135)
    mask_non_horiz = mask_upper_arch | mask_lower_rim

    prof_upper = np.median(polar_lum[mask_upper_arch], axis=0)
    prof_upper_s = ndimage.gaussian_filter1d(prof_upper, sigma=2.5)
    bg_idx_start = min(len(prof_upper_s) - 40, int(4.0 * r_core_contour))
    arch_bg = float(np.median(prof_upper_s[bg_idx_start:]))
    arch_outer_thresh = arch_bg + 22.0
    r_arch_outer = float(r_core_contour * 1.5)
    for r in range(int(r_core_contour * 1.2), min(len(prof_upper_s), int(3.8 * r_core_contour))):
        if prof_upper_s[r] > arch_outer_thresh:
            r_arch_outer = float(r)

    ring_overall = measure_sector_profile(mask_non_horiz)
    ring_upper = measure_sector_profile(mask_upper_arch)
    ring_lower = measure_sector_profile(mask_lower_rim)

    band_half = 100
    y_beam_min = int(max(0, round(cy - band_half)))
    y_beam_max = int(min(H_4K, round(cy + band_half)))
    beam_strip = lum[y_beam_min:y_beam_max, :]

    xs_valid, ys_peak, fwhms = [], [], []
    excl_r = max(ring_upper["r_outer_15pct_px"], r_arch_outer) * 1.15
    for x in range(0, W_4K, 4):
        if abs(x - cx) < excl_r:
            continue
        col = beam_strip[:, x]
        bg = float(np.median(np.concatenate([col[:30], col[-30:]])))
        mid_off = int(round(cy - y_beam_min))
        win_lo = max(10, mid_off - 30)
        win_hi = min(len(col) - 10, mid_off + 30)
        sub = col[win_lo:win_hi]
        idx_rel = int(np.argmax(sub))
        pk = float(sub[idx_rel])
        amp = pk - bg
        if amp < 10.0:
            continue
        y_idx = win_lo + idx_rel
        if 0 < y_idx < len(col) - 1:
            denom = 2.0 * (col[y_idx - 1] - 2.0 * col[y_idx] + col[y_idx + 1])
            delta = (col[y_idx - 1] - col[y_idx + 1]) / denom if abs(denom) > 1e-5 else 0.0
            delta = max(-0.5, min(0.5, float(delta)))
        else:
            delta = 0.0
        y_abs = y_beam_min + y_idx + delta
        half_lvl = bg + 0.5 * amp
        above = np.where(col[win_lo:win_hi] >= half_lvl)[0]
        fwhm = float(above[-1] - above[0] + 1) if len(above) > 0 else 1.0
        xs_valid.append(float(x))
        ys_peak.append(float(y_abs))
        fwhms.append(fwhm)

    xs_arr = np.array(xs_valid)
    ys_arr = np.array(ys_peak)
    fwhm_arr = np.array(fwhms)

    if len(xs_arr) >= 10:
        y_med = float(np.median(ys_arr))
        inliers = np.abs(ys_arr - y_med) < 12.0
        if np.sum(inliers) >= 10:
            slope, intercept = np.polyfit(xs_arr[inliers], ys_arr[inliers], 1)
            residuals = np.abs(ys_arr - (slope * xs_arr + intercept))
            inliers = residuals < 6.0
            if np.sum(inliers) >= 10:
                slope, intercept = np.polyfit(xs_arr[inliers], ys_arr[inliers], 1)
                rms_err = float(np.sqrt(np.mean((ys_arr[inliers] - (slope * xs_arr[inliers] + intercept)) ** 2)))
            else:
                rms_err = float(np.std(ys_arr))
        else:
            slope, intercept, rms_err = 0.0, cy, 0.0
    else:
        slope, intercept, rms_err = 0.0, cy, 0.0
        inliers = np.ones_like(xs_arr, dtype=bool)

    tilt_deg = float(math.degrees(math.atan(slope)))
    inlier_xs = xs_arr[inliers]
    left_inliers = inlier_xs[inlier_xs < cx]
    right_inliers = inlier_xs[inlier_xs > cx]

    def find_contiguous_tip(vals: np.ndarray, from_center: str) -> float:
        if len(vals) == 0:
            return float(cx)
        s = np.sort(vals)
        if from_center == "left":
            s = s[::-1]
            tip = s[0]
            for v in s[1:]:
                if abs(tip - v) <= 80.0:
                    tip = v
                else:
                    break
            return float(tip)
        tip = s[0]
        for v in s[1:]:
            if abs(v - tip) <= 80.0:
                tip = v
            else:
                break
        return float(tip)

    x_left_tip = find_contiguous_tip(left_inliers, "left")
    x_right_tip = find_contiguous_tip(right_inliers, "right")
    total_beam_len = x_right_tip - x_left_tip

    thickness_profile: dict[str, float] = {}
    for frac in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
        d_px = frac * W_4K
        near = inliers & (np.abs(np.abs(xs_arr - cx) - d_px) < 40.0)
        if np.any(near):
            thickness_profile[f"fwhm_px_at_dist_{frac:.2f}W"] = float(np.median(fwhm_arr[near]))

    return {
        "singularity_core": {
            "center_px_4k": [cx, cy],
            "center_norm": [cx / W_4K, cy / H_4K],
            "radius_contour_px_4k": r_core_contour,
            "radius_norm_height": r_core_contour / H_4K,
            "radius_norm_width": r_core_contour / W_4K,
            "ellipse_semi_axes_px_4k": [rx_e, ry_e],
            "ellipticity_ratio_min_over_max": min(rx_e, ry_e) / max(1e-6, max(rx_e, ry_e)),
            "interior_luminance_0_255": {
                "p10": float(np.percentile(interior_vals, 10)),
                "median": float(np.median(interior_vals)),
                "mean": float(np.mean(interior_vals)),
                "p90": float(np.percentile(interior_vals, 90)),
            },
        },
        "photon_ring": {
            "non_horizontal_overall": {
                **ring_overall,
                "r_peak_norm_height": ring_overall["r_peak_px"] / H_4K,
            },
            "upper_lensing_arch": {
                **ring_upper,
                "r_arch_outer_envelope_px_4k": r_arch_outer,
                "r_arch_outer_norm_height": r_arch_outer / H_4K,
                "arch_ratio_to_core": r_arch_outer / max(1.0, r_core_contour),
            },
            "lower_lensing_rim": ring_lower,
        },
        "accretion_horizon_beam": {
            "x_left_tip_px_4k": x_left_tip,
            "x_right_tip_px_4k": x_right_tip,
            "x_left_tip_norm": x_left_tip / W_4K,
            "x_right_tip_norm": x_right_tip / W_4K,
            "left_arm_length_px_4k": cx - x_left_tip,
            "right_arm_length_px_4k": x_right_tip - cx,
            "total_length_px_4k": total_beam_len,
            "total_length_norm_width": total_beam_len / W_4K,
            "tilt_deg": tilt_deg,
            "line_slope": float(slope),
            "line_intercept_y_px_4k": float(intercept),
            "y_at_bh_center_px_4k": float(slope * cx + intercept),
            "fit_rms_px_4k": rms_err,
            "thickness_profile": thickness_profile,
        },
    }


def kmeans_palette(rgb_float: np.ndarray, mask: np.ndarray, k: int = 5, max_samples: int = 25000) -> dict[str, Any]:
    """Run deterministic OpenCV K-Means on masked RGB pixels and return RGB/HEX/LAB swatches."""
    pts = rgb_float[mask]
    if len(pts) < k * 10:
        pts = rgb_float.reshape(-1, 3)
    rng = np.random.default_rng(42)
    if len(pts) > max_samples:
        idx = rng.choice(len(pts), size=max_samples, replace=False)
        pts_sample = pts[idx]
    else:
        pts_sample = pts

    data = pts_sample.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k).astype(np.float64)
    order = np.argsort(-counts)

    swatches = []
    for c_idx in order:
        rgb_01 = np.clip(centers[c_idx], 0.0, 1.0)
        rgb_255 = [int(round(v * 255.0)) for v in rgb_01]
        hex_code = "#{:02X}{:02X}{:02X}".format(*rgb_255)
        lab_val = rgb2lab(rgb_01.reshape(1, 1, 3))[0, 0]
        swatches.append(
            {
                "hex": hex_code,
                "rgb": rgb_255,
                "lab": [float(lab_val[0]), float(lab_val[1]), float(lab_val[2])],
                "weight_pct": float(100.0 * counts[c_idx] / len(labels)),
            }
        )

    mean_rgb = np.mean(pts_sample, axis=0)
    mean_lab = rgb2lab(np.clip(mean_rgb, 0.0, 1.0).reshape(1, 1, 3))[0, 0]
    return {
        "pixel_count": int(np.sum(mask)),
        "mean_hex": "#{:02X}{:02X}{:02X}".format(*[int(round(v * 255)) for v in np.clip(mean_rgb, 0, 1)]),
        "mean_lab": [float(mean_lab[0]), float(mean_lab[1]), float(mean_lab[2])],
        "swatches": swatches,
    }


def measure_color_palettes_4k(
    clean_frame_4k: np.ndarray,
    bh_geom: dict[str, Any],
    ui_mask_4k: np.ndarray,
    motion_std_an: np.ndarray,
) -> dict[str, Any]:
    """Measure CIE LAB/RGB/HEX color palettes for each anatomical region at 4K."""
    scale = 0.5
    w2, h2 = int(W_4K * scale), int(H_4K * scale)
    bgr2 = cv2.resize(clean_frame_4k, (w2, h2), interpolation=cv2.INTER_AREA)
    rgb2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lum2 = 0.2126 * rgb2[:, :, 0] + 0.7152 * rgb2[:, :, 1] + 0.0722 * rgb2[:, :, 2]

    mot2 = cv2.resize(motion_std_an, (w2, h2), interpolation=cv2.INTER_LINEAR)
    cln2 = cv2.resize((ui_mask_4k == 0).astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0

    cx, cy = bh_geom["singularity_core"]["center_px_4k"]
    r_core = bh_geom["singularity_core"]["radius_contour_px_4k"]
    r_arch = bh_geom["photon_ring"]["upper_lensing_arch"]["r_arch_outer_envelope_px_4k"]
    slope = bh_geom["accretion_horizon_beam"]["line_slope"]
    intercept = bh_geom["accretion_horizon_beam"]["line_intercept_y_px_4k"]
    x_lt = bh_geom["accretion_horizon_beam"]["x_left_tip_px_4k"]
    x_rt = bh_geom["accretion_horizon_beam"]["x_right_tip_px_4k"]

    yy, xx = np.mgrid[0:h2, 0:w2]
    cx2, cy2 = cx * scale, cy * scale
    r_core2, r_arch2 = r_core * scale, r_arch * scale
    dist = np.sqrt((xx - cx2) ** 2 + (yy - cy2) ** 2)
    theta = np.rad2deg(np.arctan2(yy - cy2, xx - cx2))
    beam_dist = np.abs(yy - (slope * (xx / scale) + intercept) * scale)

    static_pix = mot2 < 5.0

    masks = {
        "painted_sky_upper": cln2 & (yy < 0.28 * h2) & (lum2 < 0.16) & static_pix,
        "painted_sky_mid": cln2 & (yy >= 0.28 * h2) & (yy < 0.62 * h2) & (dist > 0.36 * h2) & (lum2 < 0.32) & static_pix,
        "mosaic_cityscape_static": cln2 & (yy >= 0.66 * h2) & static_pix,
        "singularity_core": cln2 & (dist < 0.85 * r_core2),
        "photon_ring_and_lensing_arch": cln2 & (dist >= 0.92 * r_core2) & (dist <= r_arch2 * 1.05) & (lum2 > 0.32),
        "accretion_horizon_beam": cln2 & (beam_dist <= 8.0) & (np.abs(xx - cx2) > r_arch2 * 1.1) & (xx >= x_lt * scale) & (xx <= x_rt * scale) & (lum2 > 0.25),
        "lower_radial_fan": cln2 & (theta >= 15.0) & (theta <= 165.0) & (dist > r_core2 * 1.25) & (dist <= 0.36 * h2) & (lum2 > 0.45),
        "orbital_ring_glyphs_lit": cln2 & (dist >= 0.25 * h2) & (dist <= 0.42 * h2) & (lum2 > 0.55),
        "silk_ribbons": cln2 & (mot2 > 7.5) & (dist > r_arch2 * 1.1) & (lum2 > 0.22) & ((yy < 0.65 * h2) | (xx > 0.46 * w2)),
    }

    palettes: dict[str, Any] = {}
    for name, m in masks.items():
        k_val = 4 if name == "singularity_core" else 5
        palettes[name] = kmeans_palette(rgb2, m, k=k_val)
    return palettes


def circular_corr_shift(a: np.ndarray, b: np.ndarray, max_shift_bins: int = 80) -> tuple[float, float]:
    """Find circular angular shift s where roll(a, s) best matches b (returns shift_bins, peak_corr)."""
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = np.linalg.norm(a0) * np.linalg.norm(b0)
    if denom < 1e-8:
        return 0.0, 0.0
    fa = np.fft.rfft(a0)
    fb = np.fft.rfft(b0)
    cc = np.fft.irfft(fb * np.conj(fa), n=len(a0)) / denom
    n = len(a0)
    shifts = np.arange(-max_shift_bins, max_shift_bins + 1)
    vals = cc[shifts % n]
    best_idx = int(np.argmax(vals))
    best_s = int(shifts[best_idx])
    if 0 < best_idx < len(vals) - 1:
        y_m, y_0, y_p = float(vals[best_idx - 1]), float(vals[best_idx]), float(vals[best_idx + 1])
        denom_p = 2.0 * (y_m - 2.0 * y_0 + y_p)
        sub = (y_m - y_p) / denom_p if abs(denom_p) > 1e-7 else 0.0
        sub = max(-0.5, min(0.5, sub))
    else:
        sub = 0.0
    return best_s + sub, float(vals[best_idx])


def fft_dominant_period(signal_1d: np.ndarray, fps: float, min_period_sec: float = 0.25) -> dict[str, float]:
    """Compute dominant temporal frequency/period and SNR via Hann-windowed FFT."""
    n = len(signal_1d)
    if n < 16:
        return {"dominant_freq_hz": 0.0, "dominant_period_sec": 0.0, "spectral_snr": 0.0, "modulation_amp_pct": 0.0}
    mean_v = float(np.mean(signal_1d))
    x = signal_1d - mean_v
    mod_amp = float(100.0 * (np.percentile(signal_1d, 95) - np.percentile(signal_1d, 5)) / max(1e-5, abs(mean_v)))
    win = np.hanning(n)
    xw = x * win
    nfft = max(2048, 1 << (n - 1).bit_length())
    spec = np.abs(np.fft.rfft(xw, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fps)

    max_freq = 1.0 / min_period_sec
    min_freq = 1.5 / (n / fps)
    valid = (freqs >= min_freq) & (freqs <= max_freq)
    if not np.any(valid):
        return {"dominant_freq_hz": 0.0, "dominant_period_sec": 0.0, "spectral_snr": 0.0, "modulation_amp_pct": mod_amp}

    sub_spec = spec[valid]
    sub_freqs = freqs[valid]
    pk_idx = int(np.argmax(sub_spec))
    pk_freq = float(sub_freqs[pk_idx])
    pk_power = float(sub_spec[pk_idx])
    med_power = float(np.median(sub_spec)) + 1e-8
    return {
        "dominant_freq_hz": pk_freq,
        "dominant_period_sec": 1.0 / pk_freq if pk_freq > 0 else 0.0,
        "spectral_snr": pk_power / med_power,
        "modulation_amp_pct": mod_amp,
    }


def analyze_motion_and_loops(
    frames_gray: np.ndarray,
    ui_detection: dict[str, Any],
    bh_geom: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Analyze UI-masked static/dynamic regions, loops, optical flow, orbital rings, vortex, fan, and silk."""
    n_frames = frames_gray.shape[0]

    # 1. Per-frame validity mask valid(t, y, x) with +/-0.25s margin around UI intervals
    valid = np.ones((n_frames, H_AN, W_AN), dtype=bool)
    margin_sec = 0.25
    sx = W_AN / W_4K
    sy = H_AN / H_4K

    for reg in ui_detection["regions"]:
        x1, y1, x2, y2 = reg["bbox_4k_px"]
        ax1 = max(0, int(math.floor(x1 * sx)) - 4)
        ay1 = max(0, int(math.floor(y1 * sy)) - 4)
        ax2 = min(W_AN, int(math.ceil(x2 * sx)) + 4)
        ay2 = min(H_AN, int(math.ceil(y2 * sy)) + 4)
        for iv in reg["active_intervals_sec"]:
            f0 = max(0, int(math.floor((iv["start_sec"] - margin_sec) * FPS_AN)))
            f1 = min(n_frames, int(math.ceil((iv["end_sec"] + margin_sec) * FPS_AN)))
            valid[f0:f1, ay1:ay2, ax1:ax2] = False

    # 2. Memory-lean chunked temporal stats (std_t, p05, p20, p95, p98, mean_img)
    never_ui = np.all(valid, axis=0)
    std_t = np.zeros((H_AN, W_AN), dtype=np.float32)
    mean_img = np.zeros((H_AN, W_AN), dtype=np.float32)
    p05_img, p20_img, p95_img, p98_img = chunked_percentiles(frames_gray, [5, 20, 95, 98], n_chunks=8)

    rows_split = np.array_split(np.arange(H_AN), 8)
    for r_idx in rows_split:
        y0, y1 = int(r_idx[0]), int(r_idx[-1]) + 1
        chunk = frames_gray[:, y0:y1, :].astype(np.float32)
        std_t[y0:y1, :] = np.std(chunk, axis=0)
        mean_img[y0:y1, :] = np.mean(chunk, axis=0)

    # Override pixels ever touched by UI using ONLY their valid frames
    ui_ys, ui_xs = np.where(~never_ui)
    for y, x in zip(ui_ys, ui_xs):
        v_idx = valid[:, y, x]
        if np.sum(v_idx) >= 5:
            vals = frames_gray[v_idx, y, x].astype(np.float32)
            std_t[y, x] = float(np.std(vals))
            mean_img[y, x] = float(np.mean(vals))
            p20_img[y, x] = float(np.percentile(vals, 20))
            p95_img[y, x] = float(np.percentile(vals, 95))
            p98_img[y, x] = float(np.percentile(vals, 98))

    corner_noise_std = float(np.percentile(std_t[: int(0.15 * H_AN), : int(0.15 * W_AN)], 25))
    static_thresh = max(3.5, corner_noise_std * 4.0)

    total_pix = W_AN * H_AN
    static_mask = std_t < static_thresh
    mosaic_mask = np.zeros((H_AN, W_AN), dtype=bool)
    mosaic_mask[int(0.66 * H_AN) :, :] = True
    sky_mask = np.zeros((H_AN, W_AN), dtype=bool)
    sky_mask[: int(0.62 * H_AN), :] = True

    mosaic_clean_wings = mosaic_mask.copy()
    mosaic_clean_wings[:, int(0.32 * W_AN) : int(0.70 * W_AN)] = False

    static_vs_dynamic = {
        "noise_floor_upper_corner_std_p25": corner_noise_std,
        "static_threshold_std_levels": static_thresh,
        "full_frame_static_pct": 100.0 * float(np.sum(static_mask)) / total_pix,
        "full_frame_dynamic_pct": 100.0 * float(np.sum(~static_mask)) / total_pix,
        "painted_sky_y_lt_062_static_pct": 100.0 * float(np.sum(static_mask & sky_mask)) / max(1, int(np.sum(sky_mask))),
        "mosaic_y_ge_066_all_static_pct": 100.0 * float(np.sum(static_mask & mosaic_mask)) / max(1, int(np.sum(mosaic_mask))),
        "mosaic_y_ge_066_outside_ribbon_ring_static_pct": 100.0 * float(np.sum(static_mask & mosaic_clean_wings)) / max(1, int(np.sum(mosaic_clean_wings))),
        "mosaic_wings_std_median": float(np.median(std_t[mosaic_clean_wings])),
        "mosaic_wings_std_p90": float(np.percentile(std_t[mosaic_clean_wings], 90)),
    }

    # 3. Optical Flow (DIS MEDIUM) at dt=5 frames (1/6s), step=3 frames, UI-masked
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dt_flow = 5
    step_flow = 3
    sum_vx = np.zeros((H_AN, W_AN), dtype=np.float64)
    sum_vy = np.zeros((H_AN, W_AN), dtype=np.float64)
    sum_mag = np.zeros((H_AN, W_AN), dtype=np.float64)
    flow_cnt = np.zeros((H_AN, W_AN), dtype=np.float64)

    scale_4k_x = (W_4K / W_AN) * (FPS_AN / dt_flow)
    scale_4k_y = (H_4K / H_AN) * (FPS_AN / dt_flow)

    for t in range(0, n_frames - dt_flow, step_flow):
        flow = dis.calc(frames_gray[t], frames_gray[t + dt_flow], None)
        vx = flow[:, :, 0].astype(np.float64) * scale_4k_x
        vy = flow[:, :, 1].astype(np.float64) * scale_4k_y
        mag = np.hypot(vx, vy)
        pair_valid = valid[t] & valid[t + dt_flow]
        sum_vx[pair_valid] += vx[pair_valid]
        sum_vy[pair_valid] += vy[pair_valid]
        sum_mag[pair_valid] += mag[pair_valid]
        flow_cnt[pair_valid] += 1.0

    safe_cnt = np.maximum(1.0, flow_cnt)
    mean_vx_4k = sum_vx / safe_cnt
    mean_vy_4k = sum_vy / safe_cnt
    mean_mag_4k = sum_mag / safe_cnt
    flow_coherence = np.hypot(mean_vx_4k, mean_vy_4k) / np.maximum(1e-4, mean_mag_4k)

    # 4. Seamless Loop & Self-Similarity Analysis (subsampled 2x spatially for speed & tiny RAM)
    anchor_t = ui_detection["clean_reference_timestamps_sec"][0]
    anchor_idx = int(min(n_frames - 1, max(0, round(anchor_t * FPS_AN))))
    anchor2_idx = int(min(n_frames - 1, round(4.0 * FPS_AN)))

    cx_4k, cy_4k = bh_geom["singularity_core"]["center_px_4k"]
    cx_an, cy_an = cx_4k * (W_AN / W_4K), cy_4k * (H_AN / H_4K)
    yy_an, xx_an = np.mgrid[0:H_AN, 0:W_AN]
    r_an = np.hypot(xx_an - cx_an, yy_an - cy_an)

    sub_step = 2
    never_sub = never_ui[::sub_step, ::sub_step]
    r_sub = r_an[::sub_step, ::sub_step]
    std_sub = std_t[::sub_step, ::sub_step]
    ring_roi_sub = never_sub & (r_sub >= 0.25 * H_AN) & (r_sub <= 0.43 * H_AN)
    dyn_roi_sub = never_sub & (std_sub > static_thresh)
    frames_sub = frames_gray[:, ::sub_step, ::sub_step]

    def similarity_curve(anchor: int, mask_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ref = frames_sub[anchor, mask_sub].astype(np.float32)
        ref_z = ref - np.mean(ref)
        ref_norm = float(np.linalg.norm(ref_z)) + 1e-6
        l1s = np.empty(n_frames, dtype=np.float64)
        corrs = np.empty(n_frames, dtype=np.float64)
        for i in range(n_frames):
            cur = frames_sub[i, mask_sub].astype(np.float32)
            l1s[i] = float(np.mean(np.abs(cur - ref)))
            cz = cur - np.mean(cur)
            corrs[i] = float(np.dot(cz, ref_z) / (float(np.linalg.norm(cz)) * ref_norm + 1e-6))
        return l1s, corrs

    l1_clean1, corr_clean1 = similarity_curve(anchor_idx, dyn_roi_sub)

    max_lag = int(14.0 * FPS_AN)
    lags_frames = np.arange(0, max_lag + 1, 3)
    lag_corr_ring = np.empty(len(lags_frames), dtype=np.float64)
    lag_l1_ring = np.empty(len(lags_frames), dtype=np.float64)
    ring_vecs = frames_sub[:, ring_roi_sub].astype(np.float32)
    ring_vecs_z = ring_vecs - ring_vecs.mean(axis=1, keepdims=True)
    ring_norms = np.linalg.norm(ring_vecs_z, axis=1) + 1e-6
    for li, lag in enumerate(lags_frames):
        if lag == 0:
            lag_corr_ring[li] = 1.0
            lag_l1_ring[li] = 0.0
        else:
            a = ring_vecs_z[:-lag]
            b = ring_vecs_z[lag:]
            dots = np.sum(a * b, axis=1)
            denom = ring_norms[:-lag] * ring_norms[lag:]
            lag_corr_ring[li] = float(np.mean(dots / denom))
            lag_l1_ring[li] = float(np.mean(np.abs(ring_vecs[:-lag] - ring_vecs[lag:])))

    lags_sec = lags_frames / FPS_AN
    search_mask = lags_sec > 2.0
    pks, _ = signal.find_peaks(lag_corr_ring * search_mask, distance=int(2.0 / 0.1), prominence=0.04)
    loop_peaks = [
        {
            "period_sec": float(lags_sec[p]),
            "mean_pearson_corr": float(lag_corr_ring[p]),
            "mean_l1_diff": float(lag_l1_ring[p]),
        }
        for p in pks
    ]
    loop_peaks.sort(key=lambda d: -d["mean_pearson_corr"])

    loop_analysis = {
        "anchor_clean_sec": float(anchor_idx / FPS_AN),
        "anchor_cycle_sec": float(anchor2_idx / FPS_AN),
        "ring_lag_peaks": loop_peaks,
        "primary_orbital_period_sec": loop_peaks[0]["period_sec"] if loop_peaks else None,
        "end_to_start_similarity": {
            "t0_vs_end_dyn_corr": float(corr_clean1[-1]),
            "t0_vs_end_dyn_l1": float(l1_clean1[-1]),
        },
    }

    # 5. Radial scan & Outer Orbital Ring Fit
    r_bins = np.arange(0, int(0.54 * H_AN), 2)
    radial_energy = np.zeros(len(r_bins), dtype=np.float64)
    for ri, rb in enumerate(r_bins):
        ann = never_ui & (r_an >= rb) & (r_an < rb + 3)
        if np.sum(ann) >= 10:
            radial_energy[ri] = float(np.mean(std_t[ann]))

    ring_activity_img = np.where(never_ui, np.maximum(0.0, p98_img - p20_img), 0.0)
    outer_band = (r_an >= 0.27 * H_AN) & (r_an <= 0.42 * H_AN) & (ring_activity_img > 28.0) & never_ui
    ys_o, xs_o = np.where(outer_band)
    if len(xs_o) > 100:
        cx_ring, cy_ring, r_ring_fit = fit_circle_least_squares(xs_o.astype(np.float64), ys_o.astype(np.float64))
        pts_o = np.column_stack([xs_o, ys_o]).astype(np.float32)
        _, (ew_r, eh_r), e_ang_r = cv2.fitEllipse(pts_o)
    else:
        cx_ring, cy_ring, r_ring_fit = cx_an, cy_an, 0.34 * H_AN
        ew_r, eh_r, e_ang_r = 0.68 * H_AN, 0.68 * H_AN, 0.0

    def analyze_ring_kymograph(
        rcx: float,
        rcy: float,
        r_min_px: float,
        r_max_px: float,
        n_theta: int = 720,
    ) -> dict[str, Any]:
        th_deg = np.linspace(-180.0, 180.0, n_theta, endpoint=False)
        th_rad = np.deg2rad(th_deg)
        rs = np.linspace(r_min_px, r_max_px, max(8, int(r_max_px - r_min_px)))
        mx = (rcx + rs[None, :] * np.cos(th_rad)[:, None]).astype(np.float32)
        my = (rcy + rs[None, :] * np.sin(th_rad)[:, None]).astype(np.float32)

        kymo = np.zeros((n_frames, n_theta), dtype=np.float32)
        kymo_valid = np.zeros((n_frames, n_theta), dtype=bool)

        v_grid = cv2.remap(never_ui.astype(np.float32), mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.5
        theta_never_ui = np.mean(v_grid, axis=1) > 0.85

        for t in range(n_frames):
            f_2d = frames_gray[t].astype(np.float32)
            sampled = cv2.remap(f_2d, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            vt = cv2.remap(valid[t].astype(np.float32), mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.5
            kymo_valid[t] = np.mean(vt, axis=1) > 0.8
            kymo[t] = np.percentile(sampled, 85, axis=1)

        deg_per_bin = 360.0 / n_theta
        sigma_hp_bins = 5.5 / deg_per_bin
        sigma_rms_bins = 12.0 / deg_per_bin
        sigma_lp_bins = 18.0 / deg_per_bin

        kymo_hp = np.zeros_like(kymo)
        kymo_lp = np.zeros_like(kymo)

        for t in range(n_frames):
            row = kymo[t].copy()
            if not np.all(kymo_valid[t]) and np.any(kymo_valid[t]):
                good = np.where(kymo_valid[t])[0]
                bad = np.where(~kymo_valid[t])[0]
                row[bad] = np.interp(bad, good, row[good], period=n_theta)
            hp_base = ndimage.gaussian_filter1d(row, sigma=sigma_hp_bins, mode="wrap")
            diff_hp = row - hp_base
            local_rms = np.sqrt(ndimage.gaussian_filter1d(diff_hp**2, sigma=sigma_rms_bins, mode="wrap")) + 2.0
            kymo_hp[t] = diff_hp / local_rms
            kymo_lp[t] = ndimage.gaussian_filter1d(row, sigma=sigma_lp_bins, mode="wrap")

        mask_th = theta_never_ui
        omegas_by_dt = {}
        for dt_f in [3, 6, 10, 15]:
            shifts_deg = []
            corrs = []
            for t in range(0, n_frames - dt_f, 2):
                a = kymo_hp[t].copy()
                b = kymo_hp[t + dt_f].copy()
                a[~mask_th] = 0.0
                b[~mask_th] = 0.0
                sh_bins, pk_c = circular_corr_shift(a, b, max_shift_bins=int(45.0 / deg_per_bin))
                if pk_c > 0.35:
                    shifts_deg.append(sh_bins * deg_per_bin)
                    corrs.append(pk_c)
            if shifts_deg:
                dt_s = dt_f / FPS_AN
                vels = np.array(shifts_deg) / dt_s
                omegas_by_dt[f"dt_{dt_f}f"] = {
                    "median_deg_per_sec": float(np.median(vels)),
                    "mean_deg_per_sec": float(np.mean(vels)),
                    "std_deg_per_sec": float(np.std(vels)),
                    "median_corr": float(np.median(corrs)),
                    "valid_pairs": int(len(vels)),
                }

        all_medians = [v["median_deg_per_sec"] for v in omegas_by_dt.values()]
        omega_rot = float(np.median(all_medians)) if all_medians else 0.0
        omega_std = float(np.mean([v["std_deg_per_sec"] for v in omegas_by_dt.values()])) if omegas_by_dt else 0.0
        dt15_med = omegas_by_dt.get("dt_15f", {}).get("median_deg_per_sec", omega_rot)
        if abs(omega_rot) < 0.5 or (omega_std > 2.0 * abs(omega_rot) and abs(dt15_med) < 0.35):
            rot_dir = "stationary_or_shimmering"
            full_rev = None
        else:
            rot_dir = "CW" if omega_rot > 0 else "CCW"
            full_rev = abs(360.0 / omega_rot)

        clean_lp_mean = np.mean(kymo_lp[:, mask_th], axis=1)
        wave_fft = fft_dominant_period(clean_lp_mean, FPS_AN, min_period_sec=1.0)

        wave_shifts = []
        dt_w = 10
        for t in range(0, n_frames - dt_w, 3):
            a = kymo_lp[t].copy()
            b = kymo_lp[t + dt_w].copy()
            a[~mask_th] = np.mean(a[mask_th])
            b[~mask_th] = np.mean(b[mask_th])
            sh_bins, pk_c = circular_corr_shift(a, b, max_shift_bins=int(90.0 / deg_per_bin))
            if pk_c > 0.5:
                wave_shifts.append((sh_bins * deg_per_bin) / (dt_w / FPS_AN))

        omega_wave = float(np.median(wave_shifts)) if wave_shifts else 0.0
        wave_dir = "CW" if omega_wave > 1.0 else ("CCW" if omega_wave < -1.0 else "standing_or_global_pulse")

        peak_t = int(np.argmax(clean_lp_mean))
        prof_pk_s = ndimage.gaussian_filter1d(kymo[peak_t], sigma=1.2 / deg_per_bin, mode="wrap")
        glyph_pks, _ = signal.find_peaks(prof_pk_s, prominence=8.0, distance=int(5.0 / deg_per_bin))

        return {
            "center_an_px": [rcx, rcy],
            "center_norm": [rcx / W_AN, rcy / H_AN],
            "r_min_norm_height": r_min_px / H_AN,
            "r_max_norm_height": r_max_px / H_AN,
            "r_min_px_4k": r_min_px * (H_4K / H_AN),
            "r_max_px_4k": r_max_px * (H_4K / H_AN),
            "rotation": {
                "angular_velocity_deg_per_sec": omega_rot,
                "angular_velocity_std_deg_per_sec": omega_std,
                "direction": rot_dir,
                "full_revolution_period_sec": full_rev,
                "by_stride": omegas_by_dt,
            },
            "brightness_wave": {
                **wave_fft,
                "wave_drift_deg_per_sec": omega_wave,
                "wave_mode": wave_dir,
                "peak_brightness_time_sec": float(peak_t / FPS_AN),
            },
            "estimated_visible_glyph_peaks": int(len(glyph_pks)),
            "_kymo_raw": kymo,
            "_kymo_hp": kymo_hp,
            "_kymo_lp": kymo_lp,
            "_clean_lp_mean": clean_lp_mean,
            "_th_deg": th_deg,
        }

    outer_ring_res = analyze_ring_kymograph(
        cx_ring,
        cy_ring,
        max(0.25 * H_AN, r_ring_fit - 0.06 * H_AN),
        min(0.45 * H_AN, r_ring_fit + 0.06 * H_AN),
    )
    outer_ring_res["fitted_circle_radius_norm_height"] = r_ring_fit / H_AN
    outer_ring_res["fitted_circle_radius_px_4k"] = r_ring_fit * (H_4K / H_AN)
    outer_ring_res["fitted_ellipse_axes_px_4k"] = [ew_r * 0.5 * (H_4K / H_AN), eh_r * 0.5 * (H_4K / H_AN)]
    outer_ring_res["fitted_ellipse_angle_deg"] = float(e_ang_r)

    inner_ring_res = analyze_ring_kymograph(cx_an, cy_an, 0.14 * H_AN, 0.24 * H_AN)
    outermost_band_res = analyze_ring_kymograph(cx_an, cy_an, 0.42 * H_AN, 0.51 * H_AN)

    # 6. Upper-Left Small Spiral Vortex (search above the outer orbital ring)
    vx0, vx1 = int(0.39 * W_AN), int(0.47 * W_AN)
    vy0, vy1 = int(0.12 * H_AN), int(0.205 * H_AN)
    vortex_score = cv2.GaussianBlur(mean_img[vy0:vy1, vx0:vx1], (0, 0), sigmaX=5.0)
    vy_rel, vx_rel = np.unravel_index(np.argmax(vortex_score), vortex_score.shape)
    vx_an, vy_an = float(vx0 + vx_rel), float(vy0 + vy_rel)
    vortex_kymo = analyze_ring_kymograph(vx_an, vy_an, 6.0, 26.0, n_theta=180)
    vortex_patch_mean = frames_gray[:, int(vy_an - 24) : int(vy_an + 24), int(vx_an - 24) : int(vx_an + 24)].mean(axis=(1, 2))
    vortex_pulse = fft_dominant_period(vortex_patch_mean, FPS_AN, min_period_sec=0.3)

    upper_vortex = {
        "center_norm": [vx_an / W_AN, vy_an / H_AN],
        "center_px_4k": [vx_an * (W_4K / W_AN), vy_an * (H_4K / H_AN)],
        "outer_radius_norm_height": 26.0 / H_AN,
        "outer_radius_px_4k": 26.0 * (H_4K / H_AN),
        "rotation": vortex_kymo["rotation"],
        "brightness_pulse": vortex_pulse,
    }

    # 7. Lower Radial Fan (strictly inside outer ring, using lower radial percentile to exclude dots)
    r_fan_in = bh_geom["photon_ring"]["lower_lensing_rim"]["r_outer_50pct_px"] * (H_AN / H_4K) * 1.15
    r_fan_out = 0.255 * H_AN
    n_fan_th = 360
    fan_th = np.linspace(5.0, 175.0, n_fan_th)
    fan_rs = np.linspace(r_fan_in, r_fan_out, max(16, int(r_fan_out - r_fan_in)))
    fmx = (cx_an + fan_rs[None, :] * np.cos(np.deg2rad(fan_th))[:, None]).astype(np.float32)
    fmy = (cy_an + fan_rs[None, :] * np.sin(np.deg2rad(fan_th))[:, None]).astype(np.float32)

    fan_polar = cv2.remap(p95_img, fmx, fmy, interpolation=cv2.INTER_LINEAR)
    fan_polar_rel = fan_polar - np.percentile(fan_polar, 25, axis=0, keepdims=True)
    fan_ray_energy = np.percentile(fan_polar_rel, 45, axis=1)
    fan_ray_hp = fan_ray_energy - ndimage.gaussian_filter1d(fan_ray_energy, sigma=8.0)
    ray_peaks, _ = signal.find_peaks(fan_ray_hp, prominence=2.0, distance=4)

    fan_kymo = np.zeros((n_frames, n_fan_th), dtype=np.float32)
    fan_r_com = np.zeros(n_frames, dtype=np.float32)
    for t in range(n_frames):
        fp = cv2.remap(frames_gray[t].astype(np.float32), fmx, fmy, interpolation=cv2.INTER_LINEAR)
        fp_rel = fp - np.percentile(fp, 25, axis=0, keepdims=True)
        fan_kymo[t] = np.percentile(fp_rel, 40, axis=1)
        prof_r = np.mean(fp[ray_peaks], axis=0) if len(ray_peaks) > 0 else np.mean(fp, axis=0)
        fan_r_com[t] = float(np.sum(fan_rs * np.maximum(0.0, prof_r)) / max(1e-5, np.sum(np.maximum(0.0, prof_r))))

    fan_shifts = []
    for t in range(0, n_frames - 12, 3):
        a = fan_kymo[t] - ndimage.gaussian_filter1d(fan_kymo[t], sigma=8.0)
        b = fan_kymo[t + 12] - ndimage.gaussian_filter1d(fan_kymo[t + 12], sigma=8.0)
        cc = signal.correlate(b, a, mode="full")
        mid = len(cc) // 2
        win = cc[mid - 20 : mid + 21]
        sh = int(np.argmax(win)) - 20
        fan_shifts.append((sh * (170.0 / n_fan_th)) / (12.0 / FPS_AN))

    ray_periods, ray_freqs, ray_amps = [], [], []
    for rp in ray_peaks:
        fft_r = fft_dominant_period(fan_kymo[:, rp], FPS_AN, min_period_sec=0.25)
        if fft_r["spectral_snr"] > 2.5:
            ray_freqs.append(fft_r["dominant_freq_hz"])
            ray_periods.append(fft_r["dominant_period_sec"])
            ray_amps.append(fft_r["modulation_amp_pct"])

    fan_agg_fft = fft_dominant_period(
        np.mean(fan_kymo[:, ray_peaks], axis=1) if len(ray_peaks) else np.mean(fan_kymo, axis=1),
        FPS_AN,
        min_period_sec=0.25,
    )

    ray_lengths_px_4k = []
    for rp in ray_peaks:
        prof = fan_polar[rp]
        bg_r = float(np.percentile(prof, 15))
        last_on = 0
        gap = 0
        for ri, val in enumerate(prof):
            if val > bg_r + 8.0:
                last_on = ri
                gap = 0
            else:
                gap += 1
                if gap >= 5 and ri > 5:
                    break
        ray_lengths_px_4k.append(float(fan_rs[last_on] * (H_4K / H_AN)))

    lower_radial_fan = {
        "detected_ray_count": int(len(ray_peaks)),
        "angular_span_deg": [float(fan_th[ray_peaks[0]]) if len(ray_peaks) else 15.0, float(fan_th[ray_peaks[-1]]) if len(ray_peaks) else 165.0],
        "ray_outer_radius_px_4k_min_max_median": [
            float(min(ray_lengths_px_4k)) if ray_lengths_px_4k else 0.0,
            float(max(ray_lengths_px_4k)) if ray_lengths_px_4k else 0.0,
            float(np.median(ray_lengths_px_4k)) if ray_lengths_px_4k else 0.0,
        ],
        "angular_rotation_deg_per_sec": float(np.median(fan_shifts)) if fan_shifts else 0.0,
        "radial_breathing_std_px_4k": float(np.std(fan_r_com) * (H_4K / H_AN)),
        "aggregate_twinkle": fan_agg_fft,
        "per_ray_median_freq_hz": float(np.median(ray_freqs)) if ray_freqs else fan_agg_fft["dominant_freq_hz"],
        "per_ray_median_period_sec": float(np.median(ray_periods)) if ray_periods else fan_agg_fft["dominant_period_sec"],
        "per_ray_median_mod_amp_pct": float(np.median(ray_amps)) if ray_amps else fan_agg_fft["modulation_amp_pct"],
    }

    # 8. Singularity / Photon Ring / Horizontal Horizon Dynamics
    photon_r_in = bh_geom["photon_ring"]["non_horizontal_overall"]["r_inner_px"] * (H_AN / H_4K)
    photon_r_out = bh_geom["photon_ring"]["upper_lensing_arch"]["r_arch_outer_envelope_px_4k"] * (H_AN / H_4K)
    photon_kymo = analyze_ring_kymograph(cx_an, cy_an, max(4.0, photon_r_in), min(0.22 * H_AN, photon_r_out), n_theta=360)
    photon_mean_t = np.mean(photon_kymo["_kymo_raw"], axis=1)
    photon_flicker = fft_dominant_period(photon_mean_t, FPS_AN, min_period_sec=0.25)

    y_beam_an = int(round(bh_geom["accretion_horizon_beam"]["y_at_bh_center_px_4k"] * (H_AN / H_4K)))
    x_lt_an = int(round(bh_geom["accretion_horizon_beam"]["x_left_tip_px_4k"] * (H_AN / H_4K)))
    x_rt_an = int(round(bh_geom["accretion_horizon_beam"]["x_right_tip_px_4k"] * (H_AN / H_4K)))
    r_arch_an = int(round(photon_r_out * 1.15))

    beam_left_mask = np.zeros((H_AN, W_AN), dtype=bool)
    beam_left_mask[max(0, y_beam_an - 5) : min(H_AN, y_beam_an + 6), max(0, x_lt_an) : max(0, int(cx_an - r_arch_an))] = True
    beam_right_mask = np.zeros((H_AN, W_AN), dtype=bool)
    beam_right_mask[max(0, y_beam_an - 5) : min(H_AN, y_beam_an + 6), min(W_AN, int(cx_an + r_arch_an)) : min(W_AN, x_rt_an)] = True

    accretion_dynamics = {
        "photon_ring_and_arch": {
            "azimuthal_flow": photon_kymo["rotation"],
            "luminance_flicker": photon_flicker,
        },
        "horizontal_beam": {
            "left_arm_mean_vx_px_s_4k": float(np.median(mean_vx_4k[beam_left_mask])) if np.any(beam_left_mask) else 0.0,
            "right_arm_mean_vx_px_s_4k": float(np.median(mean_vx_4k[beam_right_mask])) if np.any(beam_right_mask) else 0.0,
            "left_arm_luminance_flicker": fft_dominant_period(frames_gray[:, beam_left_mask].mean(axis=1), FPS_AN) if np.any(beam_left_mask) else {},
            "right_arm_luminance_flicker": fft_dominant_period(frames_gray[:, beam_right_mask].mean(axis=1), FPS_AN) if np.any(beam_right_mask) else {},
        },
    }

    # 9. Silk Ribbons Optical Flow & Temporal Pulsing
    non_ring_dynamic = never_ui & (std_t > 5.0) & (r_an > photon_r_out * 1.15) & (mean_img > 35.0)
    outside_main_ring = (r_an < 0.27 * H_AN) | (r_an > 0.41 * H_AN)

    def summarize_ribbon_zone(zone_mask: np.ndarray, name: str) -> dict[str, Any]:
        m = zone_mask & non_ring_dynamic & outside_main_ring
        if np.sum(m) < 40:
            m = zone_mask & never_ui & (std_t > 4.0)
        if np.sum(m) < 20:
            return {"name": name, "pixel_count_an": 0}
        vxs = mean_vx_4k[m]
        vys = mean_vy_4k[m]
        mags = mean_mag_4k[m]
        cohs = flow_coherence[m]
        vx_mean = float(np.mean(vxs))
        vy_mean = float(np.mean(vys))
        speed_vec = math.hypot(vx_mean, vy_mean)
        speed_med_mag = float(np.median(mags))
        ang_deg = math.degrees(math.atan2(vy_mean, vx_mean))
        dirs = []
        if abs(vy_mean) > 0.35 * speed_vec:
            dirs.append("down" if vy_mean > 0 else "up")
        if abs(vx_mean) > 0.35 * speed_vec:
            dirs.append("right" if vx_mean > 0 else "left")
        cardinal = "-".join(dirs) if dirs else "stationary"

        ry, rx = np.where(m)
        cent_norm = [float(np.mean(rx) / W_AN), float(np.mean(ry) / H_AN)]
        lum_t = frames_gray[:, m].mean(axis=1)
        pulse = fft_dominant_period(lum_t, FPS_AN, min_period_sec=0.5)

        return {
            "name": name,
            "pixel_count_an": int(np.sum(m)),
            "centroid_norm": cent_norm,
            "mean_velocity_px_s_4k": [vx_mean, vy_mean],
            "mean_vector_speed_px_s_4k": speed_vec,
            "median_pointwise_speed_px_s_4k": speed_med_mag,
            "speed_norm_width_per_sec": speed_vec / W_4K,
            "direction_deg_image_coords": ang_deg,
            "direction_cardinal": cardinal,
            "directional_coherence": float(np.median(cohs)),
            "luminance_wave": pulse,
        }

    ribbon_zones = {
        "upper_left_ribbon": (xx_an < 0.42 * W_AN) & (yy_an < 0.48 * H_AN),
        "lower_left_underloop": (xx_an < 0.46 * W_AN) & (yy_an >= 0.48 * H_AN) & (yy_an < 0.78 * H_AN),
        "right_sweeping_ribbon": (xx_an > 0.62 * W_AN) & (yy_an < 0.65 * H_AN),
        "bottom_right_ascending_ribbon": (xx_an >= 0.46 * W_AN) & (xx_an <= 0.72 * W_AN) & (yy_an >= 0.56 * H_AN),
    }
    silk_ribbons = [summarize_ribbon_zone(zm, zname) for zname, zm in ribbon_zones.items()]

    # 10. Floating Motes & Background Stars in Upper Sky
    sky_clean = frames_gray[anchor_idx, : int(0.45 * H_AN), :].astype(np.float32)
    dog = cv2.GaussianBlur(sky_clean, (0, 0), 1.0) - cv2.GaussianBlur(sky_clean, (0, 0), 3.2)
    mote_mask = (dog > 12.0) & (never_ui[: int(0.45 * H_AN), :])
    n_motes, _, mote_stats, _ = cv2.connectedComponentsWithStats(mote_mask.astype(np.uint8), connectivity=8)
    mote_areas = mote_stats[1:, cv2.CC_STAT_AREA] if n_motes > 1 else np.array([])
    valid_motes = mote_areas[(mote_areas >= 1) & (mote_areas <= 40)]

    mote_stds = std_t[: int(0.45 * H_AN), :][mote_mask]
    motes_info = {
        "upper_sky_detected_point_count": int(len(valid_motes)),
        "radius_px_4k_range": [
            float(math.sqrt(np.min(valid_motes) / math.pi) * (W_4K / W_AN)) if len(valid_motes) else 1.5,
            float(math.sqrt(np.max(valid_motes) / math.pi) * (W_4K / W_AN)) if len(valid_motes) else 6.0,
        ],
        "median_twinkle_std": float(np.median(mote_stds)) if len(mote_stds) else 0.0,
    }

    def strip_private(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    motion_spec = {
        "static_vs_dynamic": static_vs_dynamic,
        "loop_analysis": loop_analysis,
        "orbital_rings": {
            "outer_glyph_ring": strip_private(outer_ring_res),
            "inner_dots_band": strip_private(inner_ring_res),
            "outermost_faint_band": strip_private(outermost_band_res),
        },
        "upper_vortex": upper_vortex,
        "lower_radial_fan": lower_radial_fan,
        "accretion_dynamics": accretion_dynamics,
        "silk_ribbons": silk_ribbons,
        "motes": motes_info,
    }

    viz_buffers = {
        "std_t": std_t,
        "static_mask": static_mask,
        "mean_vx_4k": mean_vx_4k,
        "mean_vy_4k": mean_vy_4k,
        "mean_mag_4k": mean_mag_4k,
        "outer_kymo_raw": outer_ring_res["_kymo_raw"],
        "outer_kymo_hp": outer_ring_res["_kymo_hp"],
        "outer_lp_mean": outer_ring_res["_clean_lp_mean"],
        "outer_th_deg": outer_ring_res["_th_deg"],
        "lags_sec": lags_sec,
        "lag_corr_ring": lag_corr_ring,
        "lag_l1_ring": lag_l1_ring,
        "r_bins_norm_h": r_bins / H_AN,
        "radial_energy": radial_energy,
    }

    return motion_spec, viz_buffers


def render_motion_heatmap(
    viz: dict[str, Any],
    ui_detection: dict[str, Any],
    static_vs_dynamic: dict[str, Any],
    out_path: Path,
) -> None:
    """Render UI-masked temporal motion heatmap + optical flow quiver + static/dynamic map."""
    std_t = viz["std_t"]
    static_mask = viz["static_mask"]
    vx = viz["mean_vx_4k"]
    vy = viz["mean_vy_4k"]
    mag = viz["mean_mag_4k"]

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="#0b0e18")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.10, left=0.03, right=0.97, top=0.90, bottom=0.06)

    ax1 = fig.add_subplot(gs[0, 0])
    vmax = float(np.percentile(std_t, 99.3))
    im1 = ax1.imshow(std_t, cmap="inferno", vmin=0.0, vmax=max(10.0, vmax), aspect="equal")
    step = 28
    yg, xg = np.mgrid[step // 2 : H_AN : step, step // 2 : W_AN : step]
    uv_x = vx[yg, xg]
    uv_y = vy[yg, xg]
    uv_m = mag[yg, xg]
    keep = uv_m > 18.0
    if np.any(keep):
        ax1.quiver(
            xg[keep],
            yg[keep],
            uv_x[keep],
            -uv_y[keep],
            color="#48e5ff",
            scale=1200,
            width=0.0022,
            headwidth=3.8,
            alpha=0.88,
        )

    sx, sy = W_AN / W_4K, H_AN / H_4K
    for reg in ui_detection["regions"]:
        x1, y1, x2, y2 = reg["bbox_4k_px"]
        rect = Rectangle((x1 * sx, y1 * sy), (x2 - x1) * sx, (y2 - y1) * sy, fill=False, edgecolor="#00ffcc", linestyle="--", linewidth=1.6)
        ax1.add_patch(rect)
        if x1 * sx > 0.75 * W_AN:
            ax1.text(x1 * sx - 6, max(16, y1 * sy + 12), f"UI masked: {reg['name']}", color="#00ffcc", fontsize=8.5, ha="right")
        else:
            ax1.text(x1 * sx, max(16, y1 * sy - 6), f"UI masked: {reg['name']}", color="#00ffcc", fontsize=8.5, ha="left")

    ax1.set_title("UI-Masked Motion Intensity (std_t) + DIS Optical Flow Vectors (4K px/s)", color="white", fontsize=13, pad=10)
    ax1.set_axis_off()
    cbar = fig.colorbar(im1, ax=ax1, fraction=0.035, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=9)
    cbar.set_label("Temporal std_t (0-255 levels)", color="white", fontsize=10)

    ax2 = fig.add_subplot(gs[0, 1])
    seg_rgb = np.zeros((H_AN, W_AN, 3), dtype=np.float32)
    seg_rgb[static_mask] = [0.08, 0.14, 0.36]
    seg_rgb[~static_mask] = [0.98, 0.72, 0.18]
    ax2.imshow(seg_rgb, aspect="equal")
    ax2.axhline(0.66 * H_AN, color="#7df9ff", linestyle=":", linewidth=1.5)
    ax2.text(16, 0.66 * H_AN - 12, "y = 0.66H (Mosaic Cityscape boundary)", color="#7df9ff", fontsize=9.5)

    summary_txt = (
        f"Static threshold: std_t < {static_vs_dynamic['static_threshold_std_levels']:.2f}\n"
        f"Noise floor (corner p25): {static_vs_dynamic['noise_floor_upper_corner_std_p25']:.2f}\n"
        f"Full frame static: {static_vs_dynamic['full_frame_static_pct']:.1f}%\n"
        f"Sky (y<0.62H) static: {static_vs_dynamic['painted_sky_y_lt_062_static_pct']:.1f}%\n"
        f"Mosaic (y>=0.66H) all static: {static_vs_dynamic['mosaic_y_ge_066_all_static_pct']:.1f}%\n"
        f"Mosaic wings (outside ribbon/ring) static: {static_vs_dynamic['mosaic_y_ge_066_outside_ribbon_ring_static_pct']:.1f}%"
    )
    ax2.text(
        18,
        24,
        summary_txt,
        color="white",
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#070913", edgecolor="#48e5ff", alpha=0.88),
    )
    ax2.set_title("Static (Blue) vs Dynamic (Gold) Classification", color="white", fontsize=13, pad=10)
    ax2.set_axis_off()

    fig.suptitle("Silver_Palace_07_25.mkv - Measured Motion & Static/Dynamic Separation", color="white", fontsize=16, fontweight="bold")
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=100)
    plt.close(fig)


def render_layer_diagram(
    clean_frame_4k: np.ndarray,
    spec: dict[str, Any],
    out_path: Path,
) -> None:
    """Render annotated 1920x1080 layer geometry diagram directly from spec.json measurements."""
    img_rgb = cv2.cvtColor(clean_frame_4k, cv2.COLOR_BGR2RGB)
    img_1080 = cv2.resize(img_rgb, (1920, 1080), interpolation=cv2.INTER_AREA)
    s = 0.5

    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100, facecolor="#0b0e18")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.02)
    ax.imshow(img_1080, aspect="equal")

    bh = spec["singularity_and_accretion"]
    cx, cy = bh["singularity_core"]["center_px_4k"]
    r_core = bh["singularity_core"]["radius_contour_px_4k"]
    r_phot = bh["photon_ring"]["non_horizontal_overall"]["r_peak_px"]
    r_arch = bh["photon_ring"]["upper_lensing_arch"]["r_arch_outer_envelope_px_4k"]

    ax.plot(cx * s, cy * s, marker="+", color="#ff3b3b", markersize=14, markeredgewidth=2)
    ax.add_patch(Circle((cx * s, cy * s), r_core * s, fill=False, edgecolor="#ff4757", linewidth=2.0))
    ax.add_patch(Circle((cx * s, cy * s), r_phot * s, fill=False, edgecolor="#ffa502", linewidth=1.6, linestyle="--"))
    ax.add_patch(Wedge((cx * s, cy * s), r_arch * s, 225, 315, fill=False, edgecolor="#ffeaa7", linewidth=1.8, linestyle=":"))

    beam = bh["accretion_horizon_beam"]
    x_lt, x_rt = beam["x_left_tip_px_4k"], beam["x_right_tip_px_4k"]
    slope, intercept = beam["line_slope"], beam["line_intercept_y_px_4k"]
    y_lt = slope * x_lt + intercept
    y_rt = slope * x_rt + intercept
    ax.plot([x_lt * s, x_rt * s], [y_lt * s, y_rt * s], color="#00d2d3", linewidth=1.5, linestyle="--")
    ax.text(
        x_lt * s,
        y_lt * s - 14,
        f"Horizon Beam: len={beam['total_length_norm_width']*100:.1f}%W, tilt={beam['tilt_deg']:+.2f} deg",
        color="#00d2d3",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#070913", alpha=0.82),
    )

    oring = spec["orbital_rings"]["outer_glyph_ring"]
    ocx, ocy = oring["center_norm"][0] * 1920, oring["center_norm"][1] * 1080
    orad = oring["fitted_circle_radius_px_4k"] * s
    ax.add_patch(Circle((ocx, ocy), orad, fill=False, edgecolor="#2ed573", linewidth=2.0, linestyle="-."))
    rot_info = oring["rotation"]
    wave_info = oring["brightness_wave"]
    ax.text(
        ocx + orad + 12,
        ocy - 140,
        f"Outer Glyph Ring\nrot: {rot_info['angular_velocity_deg_per_sec']:+.2f} deg/s ({rot_info['direction']})\nwave T={wave_info['dominant_period_sec']:.2f}s ({wave_info['wave_mode']})",
        color="#2ed573",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#070913", alpha=0.85),
    )

    iring = spec["orbital_rings"]["inner_dots_band"]
    ir_mid = 0.5 * (iring["r_min_px_4k"] + iring["r_max_px_4k"]) * s
    ax.add_patch(Circle((cx * s, cy * s), ir_mid, fill=False, edgecolor="#70a1ff", linewidth=1.4, linestyle=":"))

    vtx = spec["upper_vortex"]
    vx, vy = vtx["center_px_4k"][0] * s, vtx["center_px_4k"][1] * s
    vr = vtx["outer_radius_px_4k"] * s
    ax.add_patch(Circle((vx, vy), vr, fill=False, edgecolor="#ff6b81", linewidth=2.0))
    ax.text(
        vx + vr + 10,
        vy,
        f"Vortex: {vtx['rotation']['angular_velocity_deg_per_sec']:+.1f} deg/s ({vtx['rotation']['direction']})",
        color="#ff6b81",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#070913", alpha=0.85),
    )

    fan = spec["lower_radial_fan"]
    a0, a1 = fan["angular_span_deg"]
    r_fan_med = fan["ray_outer_radius_px_4k_min_max_median"][2] * s
    ax.add_patch(Wedge((cx * s, cy * s), r_fan_med, a0, a1, fill=False, edgecolor="#ffda79", linewidth=1.6, linestyle="--"))
    ax.text(
        cx * s - 95,
        cy * s + r_fan_med + 22,
        f"Lower Fan: {fan['detected_ray_count']} rays, twinkle ~{fan['per_ray_median_freq_hz']:.2f} Hz",
        color="#ffda79",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#070913", alpha=0.85),
    )

    for rib in spec["silk_ribbons"]:
        if rib.get("pixel_count_an", 0) == 0:
            continue
        rx = rib["centroid_norm"][0] * 1920
        ry = rib["centroid_norm"][1] * 1080
        vx_r, vy_r = rib["mean_velocity_px_s_4k"]
        spd = rib["mean_vector_speed_px_s_4k"]
        if spd > 5.0:
            scale_arr = 0.85
            ax.annotate(
                "",
                xy=(rx + vx_r * s * scale_arr, ry + vy_r * s * scale_arr),
                xytext=(rx, ry),
                arrowprops=dict(arrowstyle="->,head_width=0.4,head_length=0.5", color="#18dcff", lw=2.2),
            )
            ax.text(
                rx + 8,
                ry - 10,
                f"{rib['name']}\n{spd:.1f} px/s ({rib['direction_cardinal']}, coh={rib['directional_coherence']:.2f})",
                color="#18dcff",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#070913", alpha=0.82),
            )

    ax.axhline(0.66 * 1080, color="#c56cf0", linestyle="-.", linewidth=1.4)
    ax.text(18, 0.66 * 1080 - 10, "Mosaic Cityscape Top Zone (~0.66H)", color="#c56cf0", fontsize=9.5)

    for reg in spec["ui_detection"]["regions"]:
        x1, y1, x2, y2 = reg["bbox_4k_px"]
        ax.add_patch(Rectangle((x1 * s, y1 * s), (x2 - x1) * s, (y2 - y1) * s, fill=False, edgecolor="#ff3f34", linewidth=2.0, linestyle="--"))
        ax.text(
            x1 * s,
            max(18, y1 * s - 8),
            f"UI: {reg['name']}",
            color="#ff3f34",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#070913", alpha=0.85),
        )

    ax.set_title("Silver Palace 4K Layer Geometry & Measured Motion Vectors (from spec.json)", color="white", fontsize=15, fontweight="bold", pad=10)
    ax.set_axis_off()
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=100)
    plt.close(fig)


def render_palette_swatches(palettes: dict[str, Any], out_path: Path) -> None:
    """Render CIE LAB / RGB / HEX color swatches per region."""
    names = list(palettes.keys())
    n_rows = len(names)
    fig, ax = plt.subplots(figsize=(16, 1.45 * n_rows + 1.0), dpi=120, facecolor="#10131e")
    ax.set_facecolor("#10131e")

    for row_idx, rname in enumerate(names):
        y = n_rows - 1 - row_idx
        reg = palettes[rname]
        ax.text(0.0, y + 0.45, f"{rname}\n(mean {reg['mean_hex']})", color="white", fontsize=10, va="center", fontweight="bold")
        x_cursor = 2.6
        for sw in reg["swatches"]:
            rgb_norm = [v / 255.0 for v in sw["rgb"]]
            w_box = 1.65
            ax.add_patch(Rectangle((x_cursor, y + 0.10), w_box, 0.72, facecolor=rgb_norm, edgecolor="#2c3246", linewidth=1.0))
            L, a, b = sw["lab"]
            lbl = f"{sw['hex']} ({sw['weight_pct']:.1f}%)\nLAB({L:.0f},{a:+.0f},{b:+.0f})"
            txt_col = "#111111" if L > 60 else "#f5f5f5"
            ax.text(x_cursor + w_box * 0.5, y + 0.46, lbl, color=txt_col, fontsize=8.0, ha="center", va="center", fontweight="bold")
            x_cursor += w_box + 0.12

    ax.set_xlim(-0.1, 12.2)
    ax.set_ylim(-0.1, n_rows + 0.2)
    ax.set_axis_off()
    fig.suptitle("Silver_Palace_07_25.mkv - Measured Region Color Palettes (RGB / HEX / CIE LAB)", color="white", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=120)
    plt.close(fig)


def render_kymograph_diagnostic(
    viz: dict[str, Any],
    spec: dict[str, Any],
    out_path: Path,
) -> None:
    """Render outer ring kymographs, rotation slope overlay, loop correlation, and radial profile."""
    kymo_raw = viz["outer_kymo_raw"]
    kymo_hp = viz["outer_kymo_hp"]
    th_deg = viz["outer_th_deg"]
    lags_sec = viz["lags_sec"]
    lag_corr = viz["lag_corr_ring"]
    r_bins_h = viz["r_bins_norm_h"]
    rad_e = viz["radial_energy"]

    t_sec = np.arange(kymo_raw.shape[0]) / FPS_AN
    omega = spec["orbital_rings"]["outer_glyph_ring"]["rotation"]["angular_velocity_deg_per_sec"]
    wave_period = spec["orbital_rings"]["outer_glyph_ring"]["brightness_wave"]["dominant_period_sec"]

    fig = plt.figure(figsize=(18, 12), dpi=110, facecolor="#0b0e18")
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.20, left=0.06, right=0.97, top=0.92, bottom=0.07)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(
        kymo_raw.T,
        aspect="auto",
        origin="lower",
        extent=[0, t_sec[-1], th_deg[0], th_deg[-1]],
        cmap="magma",
        vmin=float(np.percentile(kymo_raw, 10)),
        vmax=float(np.percentile(kymo_raw, 99)),
    )
    ax1.set_title(f"Outer Glyph Ring Raw Kymograph (Brightness Wave T = {wave_period:.2f}s)", color="white", fontsize=12)
    ax1.set_xlabel("Time (s)", color="white")
    ax1.set_ylabel("Polar Angle theta (deg, + = CW)", color="white")
    ax1.tick_params(colors="white")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(
        kymo_hp.T,
        aspect="auto",
        origin="lower",
        extent=[0, t_sec[-1], th_deg[0], th_deg[-1]],
        cmap="coolwarm",
        vmin=-2.5,
        vmax=2.5,
    )
    if abs(omega) > 0.05:
        for th0 in [-120, -40, 40, 120]:
            th_line = th0 + omega * t_sec
            th_wrapped = ((th_line + 180.0) % 360.0) - 180.0
            breaks = np.where(np.abs(np.diff(th_wrapped)) > 180.0)[0] + 1
            for seg_t, seg_th in zip(np.split(t_sec, breaks), np.split(th_wrapped, breaks)):
                ax2.plot(seg_t, seg_th, color="#2ed573", linewidth=1.8, linestyle="--", alpha=0.9)
    ax2.set_title(f"High-Pass Kymograph + Measured Slope ({omega:+.2f} deg/s)", color="white", fontsize=12)
    ax2.set_xlabel("Time (s)", color="white")
    ax2.set_ylabel("Polar Angle theta (deg)", color="white")
    ax2.tick_params(colors="white")

    ax3 = fig.add_subplot(gs[1, 0], facecolor="#121626")
    ax3.plot(lags_sec, lag_corr, color="#18dcff", linewidth=2.2, label="Outer Ring Lag Correlation")
    for pk in spec["loop_analysis"]["ring_lag_peaks"]:
        ax3.axvline(pk["period_sec"], color="#ff4757", linestyle="--", linewidth=1.5)
        ax3.text(pk["period_sec"] + 0.15, pk["mean_pearson_corr"], f"{pk['period_sec']:.2f}s (r={pk['mean_pearson_corr']:.2f})", color="#ff6b81", fontsize=9.5)
    ax3.set_title("Outer Ring Temporal Lag Self-Similarity", color="white", fontsize=12)
    ax3.set_xlabel("Lag (seconds)", color="white")
    ax3.set_ylabel("Mean Pearson Correlation", color="white")
    ax3.tick_params(colors="white")
    ax3.grid(True, color="#262c42", alpha=0.6)
    ax3.legend(facecolor="#0b0e18", labelcolor="white")

    ax4 = fig.add_subplot(gs[1, 1], facecolor="#121626")
    ax4.plot(r_bins_h, rad_e, color="#ffa502", linewidth=2.2, label="Radial Motion Energy std_t(r)")
    r_core_h = spec["singularity_and_accretion"]["singularity_core"]["radius_norm_height"]
    r_ring_h = spec["orbital_rings"]["outer_glyph_ring"]["fitted_circle_radius_norm_height"]
    ax4.axvline(r_core_h, color="#ff4757", linestyle=":", linewidth=1.5, label=f"Core r={r_core_h:.3f}H")
    ax4.axvline(r_ring_h, color="#2ed573", linestyle="--", linewidth=1.5, label=f"Outer Ring r={r_ring_h:.3f}H")
    ax4.set_title("Radial Motion Profile E(r) Around Black Hole", color="white", fontsize=12)
    ax4.set_xlabel("Radius (fraction of frame height H)", color="white")
    ax4.set_ylabel("Mean std_t (0-255)", color="white")
    ax4.tick_params(colors="white")
    ax4.grid(True, color="#262c42", alpha=0.6)
    ax4.legend(facecolor="#0b0e18", labelcolor="white")

    fig.suptitle("Silver_Palace_07_25.mkv - Kymograph, Periodicity & Radial Diagnostics", color="white", fontsize=15, fontweight="bold")
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=110)
    plt.close(fig)


def main() -> int:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_KEY_DIR.mkdir(parents=True, exist_ok=True)

    log("[1/7] Probing video metadata...")
    metadata = probe_video_metadata(VIDEO_PATH)
    log(f"      {metadata['width']}x{metadata['height']} @ {metadata['fps_nominal']} fps, frames={metadata['frame_count_exact']}, cfr={metadata['is_cfr']}")

    log("[2/7] Decoding 30fps analysis stream (720p gray)...")
    frames_gray = decode_analysis_stream(VIDEO_PATH)
    log(f"      Decoded {frames_gray.shape[0]} analysis frames.")

    log("[3/7] Detecting UI overlays (360p scan + 60fps ROI timing + 4K masks)...")
    ui_detection, ui_mask_4k, _, clean_sample_times = detect_ui_overlays(VIDEO_PATH, frames_gray, metadata)
    Image.fromarray(ui_mask_4k).save(ANALYSIS_DIR / "ui_mask.png")
    log(f"      UI detected: {ui_detection['ui_detected']}, regions={len(ui_detection['regions'])}, clean intervals={len(ui_detection['clean_ui_free_intervals_sec'])}")

    log("[4/7] Extracting lossless 4K keyframes into analysis/frames_key/...")
    keyframe_paths = extract_keyframes_4k(VIDEO_PATH, clean_sample_times, FRAMES_KEY_DIR)
    log(f"      Saved {len(keyframe_paths)} keyframes.")

    clean_ts_used = clean_sample_times[:3] if len(clean_sample_times) >= 3 else clean_sample_times
    clean_frames_4k = [read_4k_frame(VIDEO_PATH, t) for t in clean_ts_used]

    log("[5/7] Measuring black hole core, photon ring, lensing arch & accretion horizon at 4K...")
    bh_geom = measure_black_hole_and_accretion_4k(clean_frames_4k)

    log("[6/7] Running motion analysis, optical flow, loop FFT & polar kymographs...")
    motion_spec, viz_buffers = analyze_motion_and_loops(frames_gray, ui_detection, bh_geom)

    log("[7/7] Measuring 4K color palettes & generating visual diagnostic charts...")
    palettes = measure_color_palettes_4k(clean_frames_4k[0], bh_geom, ui_mask_4k, viz_buffers["std_t"])

    uncertainties = []
    outer_rot_std = motion_spec["orbital_rings"]["outer_glyph_ring"]["rotation"]["angular_velocity_std_deg_per_sec"]
    if outer_rot_std > 2.0:
        uncertainties.append(f"Outer glyph ring angular velocity spread across frames is {outer_rot_std:.2f} deg/s (modulated by brightness wave dimming).")
    for band_name in ["inner_dots_band", "outermost_faint_band"]:
        by_s = motion_spec["orbital_rings"][band_name]["rotation"]["by_stride"]
        if not by_s:
            uncertainties.append(f"{band_name} rotation had low cross-correlation (<0.35), possibly stationary or pure twinkle.")
    if motion_spec["loop_analysis"]["primary_orbital_period_sec"] is None:
        uncertainties.append("No strong global loop peak (>0.04 prominence) detected above 2.0s in outer ring correlation.")
    if ui_detection["ui_detected"]:
        uncertainties.append("UI-masked regions only have motion/color measurements from the UI-free time intervals (see ui_detection.clean_ui_free_intervals_sec).")

    spec: dict[str, Any] = {
        "metadata": metadata,
        "coordinate_conventions": {
            "image_axes": "+x right, +y down; normalized [0, 1] relative to 3840x2160",
            "polar_angle_deg": "atan2(y - cy, x - cx) in [-180, 180): 0 = 3 o'clock, +90 = 6 o'clock, -90 = 12 o'clock",
            "rotation_sign": "CW (clockwise on screen) when d(theta)/dt > 0; CCW (counter-clockwise) when d(theta)/dt < 0",
        },
        "ui_detection": ui_detection,
        "keyframes": keyframe_paths,
        "singularity_and_accretion": bh_geom,
        "color_palette": palettes,
        **motion_spec,
        "uncertainties_and_notes": uncertainties,
    }
    spec_clean = ensure_clean_number(spec)
    with open(ANALYSIS_DIR / "spec.json", "w", encoding="utf-8") as f:
        json.dump(spec_clean, f, indent=2, ensure_ascii=False)

    render_motion_heatmap(viz_buffers, ui_detection, motion_spec["static_vs_dynamic"], ANALYSIS_DIR / "motion_heatmap.png")
    render_layer_diagram(clean_frames_4k[0], spec_clean, ANALYSIS_DIR / "layer_diagram.png")
    render_palette_swatches(palettes, ANALYSIS_DIR / "palette_swatches.png")
    render_kymograph_diagnostic(viz_buffers, spec_clean, ANALYSIS_DIR / "kymograph_diagnostic.png")

    log("Done. Generated analysis/spec.json and all visual artifacts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
