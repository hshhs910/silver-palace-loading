(function (ns) {
  "use strict";

  const I18N = {
    en: {
      panelAria: "Wallpaper Controls",
      panelTitle: "Silver Palace 4K Controls (Key H)",
      closeBtn: "Close",
      closeBtnAria: "Close controls panel",
      langSwitchAria: "Switch language to Vietnamese",
      statusLoading: "Initializing WebGL2...",
      groupMotion: "Speed & Motion",
      "prop.globalSpeed": "Global Speed",
      "prop.orbitSpeed": "Celestial Orbit Speed",
      "prop.nebulaFlowSpeed": "Nebula Silk Flow Speed",
      "prop.pulseSpeed": "Wave & Ray Pulse Speed",
      groupColor: "Color & Contrast",
      "prop.colorPreset": "Color Preset",
      "opt.custom": "Custom",
      "prop.contrast": "Contrast",
      "prop.brightness": "Brightness",
      "prop.saturation": "Saturation",
      "prop.hueShift": "Hue Shift (deg)",
      "prop.accentTint": "Celestial Accent Tint",
      "prop.skyTint": "Sky Base Tint",
      "prop.bloomIntensity": "Bloom Intensity",
      "prop.iconReadabilityDim": "Icon Readability Dim",
      groupQuality: "4K Quality & Performance",
      "prop.resolutionPreset": "Render Resolution",
      "opt.auto": "Auto",
      "prop.sharpness": "Post-Process Sharpness",
      "prop.fpsLimit": "FPS Limit",
      "opt.unlimited": "Unlimited",
      "prop.particleDensity": "Star & Dust Density",
      resetBtn: "Reset Defaults"
    },
    vi: {
      panelAria: "Bảng điều khiển hình nền",
      panelTitle: "Silver Palace 4K Controls (Phím H)",
      closeBtn: "Đóng",
      closeBtnAria: "Đóng bảng điều khiển",
      langSwitchAria: "Chuyển ngôn ngữ sang Tiếng Anh",
      statusLoading: "Đang khởi tạo WebGL2...",
      groupMotion: "Tốc độ & Chuyển động",
      "prop.globalSpeed": "Tốc độ tổng thể",
      "prop.orbitSpeed": "Tốc độ vòng thiên văn",
      "prop.nebulaFlowSpeed": "Tốc độ dải lụa tinh vân",
      "prop.pulseSpeed": "Nhịp sóng sáng & tia",
      groupColor: "Màu sắc & Tương phản",
      "prop.colorPreset": "Bảng màu Preset",
      "opt.custom": "Tùy chỉnh (Custom)",
      "prop.contrast": "Độ tương phản",
      "prop.brightness": "Độ sáng",
      "prop.saturation": "Độ bão hòa màu",
      "prop.hueShift": "Xoay sắc độ (Hue Shift)",
      "prop.accentTint": "Màu nhấn thiên văn",
      "prop.skyTint": "Màu chủ đạo nền trời",
      "prop.bloomIntensity": "Cường độ phát sáng (Bloom)",
      "prop.iconReadabilityDim": "Làm dịu nền đọc icon",
      groupQuality: "Độ nét 4K & Hiệu năng",
      "prop.resolutionPreset": "Độ phân giải",
      "opt.auto": "Tự động (Auto)",
      "prop.sharpness": "Độ sắc nét hậu kỳ",
      "prop.fpsLimit": "Giới hạn FPS",
      "opt.unlimited": "Không giới hạn",
      "prop.particleDensity": "Mật độ sao & hạt bụi",
      resetBtn: "Khôi phục mặc định"
    }
  };

  let currentLang = "en";

  function detectInitialLanguage() {
    try {
      const param = new URLSearchParams(window.location.search).get("lang");
      if (param) {
        const lower = param.toLowerCase();
        if (lower === "en" || lower === "vi") return lower;
      }
    } catch (_) {
      // Ignore malformed URL search params
    }

    try {
      const saved = window.localStorage.getItem("sp_ui_lang");
      if (saved === "en" || saved === "vi") return saved;
    } catch (_) {
      // localStorage may be restricted under sandboxed WebViews or file://
    }

    const navLang = (navigator.languages && navigator.languages[0]) || navigator.language || "en";
    return /^vi\b/i.test(navLang) ? "vi" : "en";
  }

  function applyLanguage(lang, persist) {
    currentLang = lang === "vi" ? "vi" : "en";
    const dict = I18N[currentLang];
    document.documentElement.lang = currentLang;

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key && dict[key] !== undefined) {
        el.textContent = dict[key];
      }
    });

    document.querySelectorAll("[data-i18n-aria]").forEach((el) => {
      const key = el.getAttribute("data-i18n-aria");
      if (key && dict[key] !== undefined) {
        el.setAttribute("aria-label", dict[key]);
      }
    });

    const langBtn = document.getElementById("sp-lang-btn");
    if (langBtn) {
      langBtn.setAttribute("aria-label", dict.langSwitchAria);
      langBtn.querySelectorAll("[data-lang-opt]").forEach((span) => {
        span.classList.toggle("is-active", span.getAttribute("data-lang-opt") === currentLang);
      });
    }

    if (persist) {
      try {
        window.localStorage.setItem("sp_ui_lang", currentLang);
      } catch (_) {
        // Ignore storage errors
      }
    }
  }

  function showError(message) {
    const el = document.getElementById("sp-error-banner");
    if (el) {
      el.textContent = message;
      el.hidden = false;
    }
    console.error("[SilverPalace]", message);
  }

  function loadAssetImage(relativePath, inlineDataUrl) {
    return new Promise((resolve, reject) => {
      const loadFromUrl = (url, label, onFail) => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => resolve(img);
        img.onerror = () => onFail(label);
        img.src = url;
      };

      if (inlineDataUrl) {
        loadFromUrl(inlineDataUrl, relativePath, () => {
          reject(new Error(`Failed to decode inline data for ${relativePath}.`));
        });
        return;
      }

      loadFromUrl(relativePath, relativePath, () => {
        reject(new Error(`Missing both inline data and ${relativePath}.`));
      });
    });
  }

  async function bootstrap() {
    applyLanguage(detectInitialLanguage(), false);

    const langBtn = document.getElementById("sp-lang-btn");
    if (langBtn) {
      langBtn.addEventListener("click", () => {
        applyLanguage(currentLang === "en" ? "vi" : "en", true);
      });
    }

    const canvas = document.getElementById("sp-canvas");
    if (!canvas) {
      showError("Canvas element #sp-canvas not found.");
      return;
    }

    if (!ns.SCENE_DATA || !ns.SHADERS) {
      showError("Scene geometry or shader bundle failed to load.");
      return;
    }

    let renderer;
    const controller = new ns.LayerController();
    try {
      renderer = new ns.SilverPalaceRenderer(canvas, controller, ns.SCENE_DATA, ns.SHADERS);
    } catch (err) {
      showError(err && err.message ? err.message : String(err));
      return;
    }

    const bridge = ns.installLivelyBridge(controller, renderer);

    try {
      const [
        plateImg,
        flowImg,
        pigmentImg,
        impastoImg,
        archPolarImg,
        glyphAtlasImg,
        horizonBeamImg,
        lowerFanImg,
        innerOrbitImg
      ] = await Promise.all([
        loadAssetImage("assets/static_plate_4k.webp", ns.STATIC_PLATE_DATA_URL),
        loadAssetImage("assets/ribbon_flow_4k.png", ns.RIBBON_FLOW_DATA_URL),
        loadAssetImage("assets/ribbon_pigment_4k.webp", ns.RIBBON_PIGMENT_DATA_URL),
        loadAssetImage("assets/impasto_brush_atlas.webp", ns.IMPASTO_BRUSH_DATA_URL),
        loadAssetImage("assets/arch_polar_tex.webp", ns.ARCH_POLAR_DATA_URL),
        loadAssetImage("assets/glyph_atlas.png", ns.GLYPH_ATLAS_DATA_URL),
        loadAssetImage("assets/horizon_beam_4k.webp", ns.HORIZON_BEAM_DATA_URL),
        loadAssetImage("assets/lower_fan_4k.webp", ns.LOWER_FAN_DATA_URL),
        loadAssetImage("assets/inner_orbit_4k.webp", ns.INNER_ORBIT_DATA_URL)
      ]);
      renderer.uploadStaticPlateImage(plateImg);
      renderer.uploadRibbonFlowImage(flowImg);
      renderer.uploadRibbonPigmentImage(pigmentImg);
      renderer.uploadImpastoBrushImage(impastoImg);
      renderer.uploadArchPolarImage(archPolarImg);
      renderer.uploadGlyphAtlasImage(glyphAtlasImg);
      renderer.uploadHorizonBeamImage(horizonBeamImg);
      renderer.uploadLowerFanImage(lowerFanImg);
      renderer.uploadInnerOrbitImage(innerOrbitImg);
    } catch (err) {
      showError(err && err.message ? err.message : String(err));
    }

    renderer.renderFrame();
    renderer.start();

    window.__SILVER_PALACE_DEBUG__ = {
      setDeterministicTime: (tSec) => {
        controller.setDeterministicTime(tSec);
        renderer.renderFrame();
      },
      clearDeterministicTime: () => {
        controller.clearDeterministicTime();
      },
      renderNow: () => renderer.renderFrame(),
      setState: (k, v) => bridge.applyProperty(k, v),
      getState: () => ({ ...controller.state }),
      getDiagnostics: () => renderer.getDiagnostics(),
      setLanguage: (lang) => applyLanguage(lang, false),
      getLanguage: () => currentLang
    };
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrap);
  } else {
    bootstrap();
  }
})(window.SilverPalace = window.SilverPalace || {});
