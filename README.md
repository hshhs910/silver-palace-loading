<div align="center">

# Silver Palace — 4K Loading Scene

**4K WebGL2 procedural live wallpaper recreating the *Silver Palace* loading scene with real-time speed, color presets & Lively Wallpaper controls.**

<p>
  <a href="https://github.com/hshhs910/silver-palace-loading/releases/latest">
    <img src="https://img.shields.io/github/v/release/hshhs910/silver-palace-loading?label=Release&color=E0BF73&style=for-the-badge" alt="GitHub Release v1.0.0" />
  </a>
  <a href="https://github.com/hshhs910/silver-palace-loading/stargazers">
    <img src="https://img.shields.io/github/stars/hshhs910/silver-palace-loading?color=F2C94C&style=for-the-badge" alt="GitHub Stars" />
  </a>
  <a href="https://github.com/hshhs910/silver-palace-loading/network/members">
    <img src="https://img.shields.io/github/forks/hshhs910/silver-palace-loading?color=7FB3FF&style=for-the-badge" alt="GitHub Forks" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/hshhs910/silver-palace-loading?color=6EE7B7&style=for-the-badge" alt="MIT License" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/WebGL2-GLSL%20ES%203.00-0F176D?style=flat-square&logo=webgl&logoColor=E0BF73" alt="WebGL2" />
  <img src="https://img.shields.io/badge/Resolution-4K%203840%C3%972160-131B3A?style=flat-square" alt="4K 3840x2160" />
  <img src="https://img.shields.io/badge/Lively-Wallpaper%20Ready-1A244D?style=flat-square" alt="Lively Wallpaper" />
  <img src="https://img.shields.io/badge/Dependencies-Zero%20Runtime-24305E?style=flat-square" alt="Zero Dependencies" />
</p>

<p>
  <a href="https://hshhs910.github.io/silver-palace-loading/"><strong>Live Demo</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/hshhs910/silver-palace-loading/releases/latest"><strong>Download <code>.zip</code> (v1.0.0)</strong></a>
  &nbsp;·&nbsp;
  <a href="#installation"><strong>Installation</strong></a>
  &nbsp;·&nbsp;
  <a href="#real-time-controls"><strong>Customization</strong></a>
  &nbsp;·&nbsp;
  <a href="#fork--customize"><strong>Fork &amp; Customize</strong></a>
</p>

<br />

<img src="docs/media/preview.gif" alt="Silver Palace — 4K Loading Scene Live Wallpaper Preview" width="100%" />

</div>

---

## Key Features & Hybrid 4K Architecture

Instead of looping a heavy 4K video file, this wallpaper reconstructs the *Silver Palace* sanctuary procedurally in **WebGL2 (`RGBA16F` HDR)**:

- **Clean 4K Static Mosaic Plate:** Preserves the intricate Gustav Klimt blue-and-gold architectural mosaic without loading text, progress bars, or compression ghosting.
- **Dual-Phase RK2 Flow-Mapped Impasto Ribbons:** Two staggered advection phases blended along a 4K brush-grain & directional flow map keep silk currents flowing continuously with zero seam reset.
- **4K Glyph Atlas & 360° Polar Lensing Arch:** Crisp vector-grade celestial glyphs, 11:20 vortex sprites, polar gravitational lensing halo, anti-overshoot horizon beam, and a 61-ray lower radiance fan.
- **GPU Fine Sand & Stardust System:** Renders **14,000** (scalable `2,800 – 28,000`) flow-advected sand grains plus inner orbital dots sampled directly from the ribbon density field.
- **Selective HDR Bloom & Tone Mapping:** Multi-resolution bloom pyramid (`1/4` and `1/8` HDR targets), linear unsharp sharpening, and ACES / soft highlight rolloff.
- **Desktop-Friendly Power Saving & Zero Dependencies:** Automatically pauses GPU rendering when occluded (`document.hidden`) or frozen (`globalSpeed = 0`), supports 30/60/120/Unlimited FPS caps, and runs 100% offline even via local `file://`.

| Render Pass | Shader / System | Role |
| :--- | :--- | :--- |
| **1. Base & Ribbons** | `src/shaders/scene.frag.glsl` | 4K static plate + subtle upper-sky stars + Dual-Phase RK2 impasto silk ribbons |
| **2. Celestial Atlas** | `src/shaders/sprites.vert.glsl` / `.frag.glsl` | Instanced outer orbital glyphs + upper-left spiral vortex (`assets/glyph_atlas.png`) |
| **3. Singularity Core** | `src/shaders/scene_bh.frag.glsl` | Event horizon void + 360° polar lensing arch + horizon beam + 61-ray lower fan |
| **4. Fine Sand & Dots** | `src/shaders/particles.vert.glsl` / `.frag.glsl` | Inner orbital dots + flow-advected fine golden sand grains (`particleSystem.js`) |
| **5. HDR Post & Grade** | `bloom_extract` / `bloom_blur` / `composite_post.frag.glsl` | Quarter & eighth-res bloom, unsharp contrast, ACES tone curve & live grading |

---

## Color Presets Gallery

<div align="center">
  <img src="docs/media/presets_gallery.png" alt="Silver Palace Color Presets Gallery" width="100%" />
</div>

<br />

| Preset | Sky Tint | Accent Tint | Visual Mood |
| :--- | :---: | :---: | :--- |
| **Original Silver Palace** | `#0F176D` | `#E8DFCC` | Calibrated neutral baseline matching the original cobalt & warm-ivory gold scene |
| **High-Contrast Royal Gold** | `#050B44` | `#FFD27D` | Deeper sapphire shadows with richer imperial gold highlights & bloom |
| **Midnight Sapphire** | `#071E59` | `#A6D4FF` | Cool obsidian night sky accented by crisp icy cyan-silver starlight |
| **Astral Silver** | `#0C142B` | `#F0F4FF` | Monochrome-leaning astral silver gleam with bright pale-platinum filaments |
| **Custom** | *User Pick* | *User Pick* | Uses your custom `Sky Tint`, `Accent Tint`, contrast, saturation & hue pickers |

---

## Real-Time Controls

Press **`H`** anytime in a browser (or right-click **Customize** inside Lively Wallpaper / Wallpaper Engine) to toggle the live Glassmorphism drawer with real-time resolution, FPS, and HDR readout.

<div align="center">
  <img src="docs/media/controls_ui.png" alt="Silver Palace Interactive Controls Panel (Key H)" width="100%" />
</div>

<br />

| Category | Property Key | Control | Default | Range / Options |
| :--- | :--- | :--- | :---: | :--- |
| **Motion** | `globalSpeed` | Global Speed | `1.00` | `0.00` (Pause) – `3.00` |
| **Motion** | `orbitSpeed` | Celestial Orbit Speed | `1.00` | `0.00 – 3.00` |
| **Motion** | `nebulaFlowSpeed` | Nebula Silk Flow Speed | `1.00` | `0.00 – 3.00` |
| **Motion** | `pulseSpeed` | Wave & Ray Pulse Speed | `1.00` | `0.00 – 3.00` |
| **Color** | `colorPreset` | Color Preset | `Original Silver Palace` | 4 Built-in Presets + `Custom` |
| **Color** | `contrast` | Contrast | `1.08` | `0.60 – 1.60` |
| **Color** | `brightness` | Brightness | `1.00` | `0.50 – 1.50` |
| **Color** | `saturation` | Saturation | `1.05` | `0.00 – 1.80` |
| **Color** | `hueShift` | Hue Shift (deg) | `0` | `-180° – +180°` |
| **Color** | `accentTint` | Accent Tint | `#E8DFCC` | Hex Color Picker |
| **Color** | `skyTint` | Sky Tint | `#0F176D` | Hex Color Picker |
| **Color** | `bloomIntensity` | Bloom Intensity | `1.00` | `0.00 – 2.00` |
| **Color** | `iconReadabilityDim` | Icon Readability Dim | `0.00` | `0.00 – 0.50` |
| **Quality** | `resolutionPreset` | Render Resolution | `Auto` | `Auto`, `1080p`, `1440p`, `4K (3840x2160)` |
| **Quality** | `sharpness` | Post-Process Sharpness | `0.40` | `0.00 – 1.50` |
| **Quality** | `fpsLimit` | FPS Limit | `60` | `30`, `60`, `120`, `Unlimited` |
| **Quality** | `particleDensity` | Star & Sand Density | `1.00` | `0.20 – 2.00` (`2.8k – 28k` grains) |

---

## Installation

### 1. Lively Wallpaper (Windows — Recommended 1-Click)

1. Download **`SilverPalace-Loading-4K.zip`** from the [**Latest Release (v1.0.0)**](https://github.com/hshhs910/silver-palace-loading/releases/latest).
2. **Drag and drop the `.zip` file directly** onto the Lively Wallpaper window.
   > **Important:** Do **not** extract the `.zip` beforehand — dragging the raw `.zip` lets Lively import `LivelyInfo.json` cleanly at archive root without triggering a duplicate `LivelyInfo.json already exists` error.
3. Right-click the active wallpaper in Lively → **Customize** to adjust speed, 4K scaling, presets, and icon dimming.

> **Hướng dẫn nhanh (Tiếng Việt):**
> 1. Tải file **`SilverPalace-Loading-4K.zip`** tại mục [**Releases**](https://github.com/hshhs910/silver-palace-loading/releases/latest).
> 2. **Kéo thả thẳng file `.zip`** vào giao diện Lively Wallpaper *(không giải nén trước để tránh lỗi trùng `LivelyInfo.json`)*.
> 3. Chuột phải vào hình nền trong Lively → chọn **Customize** để tinh chỉnh tốc độ, màu preset, làm dịu nền đọc icon và giới hạn FPS.

### 2. Wallpaper Engine

1. Download the release archive (extracted) or clone the repository.
2. In Wallpaper Engine, click **Wallpaper Editor / Open Wallpaper** → select **`index.html`**.
3. User properties integrate automatically via `window.wallpaperPropertyListener`.

### 3. Browser / Live Demo

- Open the hosted demo directly: **[https://hshhs910.github.io/silver-palace-loading/](https://hshhs910.github.io/silver-palace-loading/)**
- Or open local **`index.html`** in Chrome / Edge and press **`H`** to toggle the real-time control drawer.

---

## Fork & Customize

Want to make your own variant or publish a custom color theme?

1. **Fork the repository:** Click **Fork** in the top-right corner of GitHub to create your own copy.
2. **Customize colors or shaders:**
   - Add or adjust color presets in [`src/config/presets.js`](src/config/presets.js).
   - Tune WebGL2 GLSL passes in [`src/shaders/`](src/shaders/), then rebuild the inline shader bundle:
     ```bash
     python scripts/build_shader_bundle.py
     ```
3. **Publish your Live Demo or Lively `.zip`:**
   - Enable **Settings → Pages → Build and deployment → Deploy from branch (`main` / `/`)** to host your own live preview.
   - Package a clean Lively-ready archive locally into `dist/SilverPalace-Loading-4K.zip`:
     ```bash
     python scripts/package_release.py
     ```

---

## Credits & Disclaimer

- **Fan-Made Non-Commercial Project:** This repository is an independent, non-commercial WebGL2 artistic recreation inspired by the loading screen of *Silver Palace*. All original game visual design and intellectual property belong to their respective creators.
- **License:** Source code & scripts in this repository are licensed under the [MIT License](LICENSE).
