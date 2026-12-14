<div align="center">

# Silver Palace — 4K Loading Scene

**4K hybrid WebGL2 live wallpaper recreating the loading screen of [*Silver Palace*](https://silverpalace.elementagames.com/) (an upcoming open-world Victorian detective ARPG by Silver Studio / Elementa Games), complete with real-time speed, color presets, bilingual EN/VI controls, and Lively Wallpaper / Wallpaper Engine integration.**

<p>
  <a href="https://github.com/hshhs910/silver-palace-loading/releases/latest">
    <img src="https://img.shields.io/github/v/release/hshhs910/silver-palace-loading?label=Release&color=E0BF73&style=for-the-badge" alt="GitHub Release v1.2.0" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/Code%20License-MIT-6EE7B7?style=for-the-badge" alt="Code License: MIT" />
  </a>
  <img src="https://img.shields.io/badge/WebGL2-4K%20HDR16F-0F176D?style=for-the-badge&logo=webgl&logoColor=E0BF73" alt="WebGL2 4K HDR16F" />
</p>

<p>
  <a href="https://hshhs910.github.io/silver-palace-loading/"><strong>▶ Live Demo</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/hshhs910/silver-palace-loading/releases/latest/download/SilverPalace-Loading-4K.zip"><strong>⬇ Download <code>.zip</code></strong></a>
  &nbsp;·&nbsp;
  <a href="#tieng-viet"><strong>🇻🇳 Tiếng Việt</strong></a>
</p>

<br />

<img src="docs/media/preview.gif" alt="Silver Palace — 4K Loading Scene Live Wallpaper Preview" width="100%" />

</div>

---

## Install in 30 Seconds

### 1. Lively Wallpaper (Windows — Recommended)
1. Download [**`SilverPalace-Loading-4K.zip`**](https://github.com/hshhs910/silver-palace-loading/releases/latest/download/SilverPalace-Loading-4K.zip) from the Latest Release.
   > **Important:** Download `SilverPalace-Loading-4K.zip` directly — do **not** download GitHub's `Source code (zip)` and do **not** extract the archive before importing.
2. **Drag and drop `SilverPalace-Loading-4K.zip`** straight onto the Lively Wallpaper window.
3. Right-click the active wallpaper in Lively → **Customize** to adjust speed, color presets, 4K resolution, and icon readability dimming inside Lively's native settings panel *(the `H`-key overlay is only for browser viewing)*.

### 2. Wallpaper Engine (Windows / Steam)
1. Download and extract [**`SilverPalace-Loading-4K.zip`**](https://github.com/hshhs910/silver-palace-loading/releases/latest/download/SilverPalace-Loading-4K.zip).
2. In Wallpaper Engine, click **Create Wallpaper / Open Wallpaper** → select **`index.html`**.
3. All **17 properties** (motion, color presets, RGB pickers, bloom, resolution, FPS cap, particle density) load automatically via [`project.json`](project.json) and `window.wallpaperPropertyListener`.

### 3. Browser / Live Demo (Offline `file://` Ready)
- Open the hosted [**Live Demo**](https://hshhs910.github.io/silver-palace-loading/) or open local `index.html` directly in Chrome / Edge (works 100% offline with inline asset bundles).
- Press **`H`** to open the bilingual controls panel (auto-detects `EN` / `VI` from browser locale, with a one-click **`EN / VI`** toggle in the header).

---

## Requirements

- **Operating System:** Windows 10 / 11 for desktop wallpaper hosts *(or any desktop OS with a WebGL2 browser for Live Demo / `index.html`)*.
- **Graphics (GPU):** WebGL2-capable GPU supporting `EXT_color_buffer_float` for `RGBA16F` HDR rendering *(automatically falls back to `RGBA8` on older GPUs)*.
- **Wallpaper Host:** [**Lively Wallpaper**](https://www.rocksdanister.com/lively/) `2.x+` or [**Wallpaper Engine**](https://www.wallpaperengine.io/) *(Steam Web wallpaper)*.
- **Download Size:** `4.13 MB` (`3.94 MiB`, self-contained offline `.zip` — zero runtime CDN or external dependencies).

---

## Color Presets

<div align="center">
  <img src="docs/media/presets_gallery.png" alt="Silver Palace Color Presets Gallery" width="100%" />
</div>

<br />

| Preset | Sky Tint | Accent Tint | Visual Mood |
| :--- | :---: | :---: | :--- |
| **Original Silver Palace** | `#0F176D` | `#E8DFCC` | Calibrated baseline preserving the cobalt sky & warm ivory-gold mosaic |
| **High-Contrast Royal Gold** | `#050B44` | `#FFD27D` | Deepened sapphire shadows with imperial gold highlights & stronger bloom |
| **Midnight Sapphire** | `#041B5C` | `#52C4FF` | Deepened indigo-sapphire night sky paired with icy cerulean celestial highlights |
| **Astral Silver** | `#232A38` | `#F5F8FF` | Low-saturation monochrome moonlight silver with crisp silver-white highlights |
| **Custom** | *User Pick* | *User Pick* | Full manual control over `Sky Tint`, `Accent Tint`, contrast, saturation & hue |

---

## In-Browser Controls

When previewing in a browser, press **`H`** to toggle the floating Glassmorphism drawer with live resolution, HDR mode, and **`EN / VI`** language switching. In Lively Wallpaper and Wallpaper Engine, these same 17 parameters appear directly in each app's native customization UI.

<div align="center">
  <img src="docs/media/controls_ui.png" alt="Silver Palace In-Browser Controls Panel (English UI)" width="100%" />
</div>

<br />

<details>
<summary><strong>Hybrid 4K Architecture &amp; Render Passes</strong></summary>

<br />

Rather than streaming a heavy looping video file, this wallpaper combines calibrated 4K derived textures (`assets/*.js`) with a 5-pass **WebGL2 (`RGBA16F` HDR)** shader pipeline:

| Render Pass | Shader / Module | Role |
| :--- | :--- | :--- |
| **1. Base &amp; Ribbons** | [`src/shaders/scene.frag.glsl`](src/shaders/scene.frag.glsl) | Clean 4K mosaic plate + twinkling upper-sky stars + Dual-Phase RK2 flow-mapped impasto ribbons |
| **2. Celestial Atlas** | [`src/shaders/sprites.vert.glsl`](src/shaders/sprites.vert.glsl) / [`.frag.glsl`](src/shaders/sprites.frag.glsl) | Instanced 55 outer orbital glyphs + upper-left spiral vortex (`glyph_atlas`) |
| **3. Singularity Core** | [`src/shaders/scene_bh.frag.glsl`](src/shaders/scene_bh.frag.glsl) | Event horizon void + 360° polar lensing arch + horizon beam + 61-ray lower radiance fan |
| **4. Fine Sand &amp; Dots** | [`src/shaders/particles.vert.glsl`](src/shaders/particles.vert.glsl) / [`.frag.glsl`](src/shaders/particles.frag.glsl) | Flow-advected GPU sand grains (`2,800 – 28,000`) via [`particleSystem.js`](src/webgl/particleSystem.js) |
| **5. HDR Bloom &amp; Grade** | `bloom_extract` / `bloom_blur` / [`composite_post.frag.glsl`](src/shaders/composite_post.frag.glsl) | Multi-resolution (`1/4` + `1/8`) bloom, unsharp micro-contrast, ACES rolloff &amp; live grading |

</details>

<details>
<summary><strong>All 17 Customizable Properties</strong></summary>

<br />

Every setting below is synchronized across the in-browser `H` panel, [`LivelyProperties.json`](LivelyProperties.json), and [`project.json`](project.json):

| Category | Property Key | Control | Default | Range / Options |
| :--- | :--- | :--- | :---: | :--- |
| **Motion** | `globalSpeed` | Global Speed | `1.00` | `0.00` (Pause) – `3.00` |
| **Motion** | `orbitSpeed` | Celestial Orbit Speed | `1.00` | `0.00 – 3.00` |
| **Motion** | `nebulaFlowSpeed` | Nebula Silk Flow Speed | `1.00` | `0.00 – 3.00` |
| **Motion** | `pulseSpeed` | Wave &amp; Ray Pulse Speed | `1.00` | `0.00 – 3.00` |
| **Color** | `colorPreset` | Color Preset | `Original Silver Palace` | 4 Built-in Presets + `Custom` |
| **Color** | `contrast` | Contrast | `1.08` | `0.60 – 1.60` |
| **Color** | `brightness` | Brightness | `1.00` | `0.50 – 1.50` |
| **Color** | `saturation` | Saturation | `1.05` | `0.00 – 1.80` |
| **Color** | `hueShift` | Hue Shift (deg) | `0` | `-180° – +180°` |
| **Color** | `accentTint` | Celestial Accent Tint | `#E8DFCC` | Hex / WE RGB Picker |
| **Color** | `skyTint` | Sky Base Tint | `#0F176D` | Hex / WE RGB Picker |
| **Color** | `bloomIntensity` | Bloom Intensity | `1.00` | `0.00 – 2.00` |
| **Color** | `iconReadabilityDim` | Icon Readability Dim | `0.00` | `0.00 – 0.50` |
| **Quality** | `resolutionPreset` | Render Resolution | `Auto` | `Auto`, `1080p`, `1440p`, `4K (3840x2160)` |
| **Quality** | `sharpness` | Post-Process Sharpness | `0.40` | `0.00 – 1.50` |
| **Quality** | `fpsLimit` | FPS Limit | `60` | `30`, `60`, `120`, `Unlimited` |
| **Quality** | `particleDensity` | Star &amp; Dust Density | `1.00` | `0.20 – 2.00` |

</details>

<details>
<summary><strong>Fork, Customize &amp; Build Locally</strong></summary>

<br />

All runtime assets are already pre-bundled in `assets/` and `src/`. You do **not** need `tools/extraction/` (reference scripts requiring a local capture video) to fork or customize this project.

1. **Customize colors or shaders:**
   - Edit or add presets in [`src/config/presets.js`](src/config/presets.js).
   - Edit GLSL passes in [`src/shaders/`](src/shaders/), then rebuild the inline shader bundle:
     ```powershell
     py -3 scripts/build_shader_bundle.py
     ```
2. **Package a Lively / Wallpaper Engine release `.zip`:**
   ```powershell
   py -3 scripts/package_release.py
   ```
   Outputs and verifies `dist/SilverPalace-Loading-4K.zip` (`index.html`, `LivelyInfo.json`, `LivelyProperties.json`, `project.json`, `LICENSE`, `ASSETS_NOTICE.md`, `README.txt`, `assets/`, `src/` at archive root) and writes `dist/RELEASE_NOTES.md` with its computed `SHA-256` checksum.
3. **Regenerate showcase media (optional, requires `uv` + Chrome + FFmpeg):**
   ```powershell
   uv run scripts/generate_showcase_media.py
   ```

</details>

---

## Performance

Measured on **NVIDIA GeForce RTX 3050 Laptop GPU · AMD Ryzen 7 4800H · Windows 11 · Chrome WebGL2 (`RGBA16F`, 144 Hz display)**:

| Resolution | FPS (`Unlimited` VSync) | FPS (`60` Limit) | JS Heap RAM | Estimated GPU VRAM (FBOs + Textures) |
| :--- | :---: | :---: | :---: | :---: |
| **1080p** (`1920×1080`) | `115.7 FPS` *(peak `144.1`)* | `60.0 FPS` | `~18 MB` | `~90 – 120 MB` |
| **1440p** (`2560×1440`) | `103.0 FPS` *(peak `142.1`)* | `60.1 FPS` | `~19 MB` | `~115 – 155 MB` |
| **4K** (`3840×2160`) | `109.8 FPS` *(peak `136.2`)* | `59.7 FPS` | `~13 MB` | `~160 – 220 MB` |

- **Accurate Frame Pacing:** Delta-time accumulator pacing holds `30` (`30.0 FPS` measured), `60` (`59.7–60.1 FPS` measured), and `120` FPS caps accurately on both 60 Hz and 120/144/165 Hz displays.
- **Power Saving:** Automatically pauses WebGL rendering whenever the page/desktop is occluded (`document.visibilitychange`) or when `globalSpeed` is set to `0` (`0` GPU draw calls).
- **Recommended Cap:** Set `FPS Limit` to `30` or `60` on laptops to keep GPU utilization minimal.

---

## License & Fan-Art Disclaimer

- **Source Code (`src/`, `scripts/`, `tools/`, GLSL shaders, `index.html`, configs):** Licensed under the [**MIT License**](LICENSE).
- **Derived Artwork Textures (`assets/`):** Visual artwork and *Silver Palace* IP belong to **Silver Studio / Elementa Games**. Excluded from MIT and distributed strictly for non-commercial fan-made wallpaper use — see [**`ASSETS_NOTICE.md`**](ASSETS_NOTICE.md) for full scope and immediate takedown instructions via GitHub Issue.

---

<a id="tieng-viet"></a>

## Tiếng Việt — Hướng dẫn cài đặt nhanh

### Cài đặt trong 30 giây
- **Lively Wallpaper (Khuyên dùng):**
  1. Tải trực tiếp file [**`SilverPalace-Loading-4K.zip`**](https://github.com/hshhs910/silver-palace-loading/releases/latest/download/SilverPalace-Loading-4K.zip) *(không tải `Source code (zip)` của GitHub và **không giải nén trước**)*.
  2. **Kéo thả thẳng file `.zip`** vào cửa sổ Lively Wallpaper.
  3. Chuột phải vào hình nền trong Lively → chọn **Customize** để mở bảng chỉnh thông số của Lively *(phím `H` chỉ dùng khi mở trên trình duyệt)*.
- **Wallpaper Engine:**
  1. Giải nén **`SilverPalace-Loading-4K.zip`**.
  2. Trong Wallpaper Engine, chọn **Create Wallpaper / Open Wallpaper** → trỏ tới **`index.html`** (đã có sẵn `project.json` ánh xạ đủ 17 thuộc tính).
- **Trình duyệt / Live Demo:**
  - Mở [**Live Demo**](https://hshhs910.github.io/silver-palace-loading/) hoặc mở trực tiếp `index.html` (chạy offline `file://` bình thường), nhấn phím **`H`** để bật bảng điều khiển song ngữ **EN / VI** (tự nhận diện theo ngôn ngữ trình duyệt, có nút chuyển nhanh ở góc trên bảng).

### Tinh chỉnh thông số gợi ý
- **Dễ nhìn icon desktop:** Tăng **Làm dịu nền đọc icon** (`0.15 – 0.30`) hoặc chọn preset **Midnight Sapphire** / **Astral Silver**.
- **Tiết kiệm pin trên laptop:** Đặt **Giới hạn FPS** về `30` hoặc `60` và **Độ phân giải** ở `1080p` hoặc `Auto` *(hình nền tự động tạm dừng GPU khi bạn mở cửa sổ toàn màn hình khác)*.

---

## More Wallpapers by Me

- [**Gargantua ASCII Black Hole**](https://github.com/hshhs910/gargantua-ascii-black-hole) — Interactive ASCII / terminal-inspired black hole live wallpaper.
