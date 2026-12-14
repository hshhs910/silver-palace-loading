(function (ns) {
  "use strict";

  const DROPDOWNS = {
    colorPreset: ns.PRESET_NAMES,
    resolutionPreset: ["Auto", "1080p", "1440p", "4K (3840x2160)"],
    fpsLimit: ["30", "60", "120", "Unlimited"]
  };

  const NUMERIC_LIMITS = {
    globalSpeed: [0.0, 3.0, 1.0],
    orbitSpeed: [0.0, 3.0, 1.0],
    nebulaFlowSpeed: [0.0, 3.0, 1.0],
    pulseSpeed: [0.0, 3.0, 1.0],
    contrast: [0.6, 1.6, 1.08],
    brightness: [0.5, 1.5, 1.0],
    saturation: [0.0, 1.8, 1.05],
    hueShift: [-180, 180, 0],
    bloomIntensity: [0.0, 2.0, 1.0],
    iconReadabilityDim: [0.0, 0.5, 0.0],
    sharpness: [0.0, 1.5, 0.4],
    particleDensity: [0.2, 2.0, 1.0]
  };

  function rgbStringToHex(rawVal, fallbackHex) {
    if (typeof rawVal !== "string") return fallbackHex;
    const trimmed = rawVal.trim();
    if (/^#[0-9a-fA-F]{6}$/.test(trimmed)) {
      return trimmed.toUpperCase();
    }
    if (/^#[0-9a-fA-F]{3}$/.test(trimmed)) {
      const hex = trimmed.slice(1).split("").map((c) => c + c).join("");
      return `#${hex.toUpperCase()}`;
    }

    // Wallpaper Engine color properties arrive as space-separated 0..1 RGB floats ("0.91 0.87 0.80")
    const parts = trimmed.split(/[\s,]+/).filter(Boolean).map(Number);
    if (parts.length >= 3 && parts.slice(0, 3).every((n) => Number.isFinite(n))) {
      const [r, g, b] = parts;
      const scale = Math.max(r, g, b) <= 1.0 && Math.min(r, g, b) >= 0.0 ? 255 : 1;
      const toHex = (c) => Math.max(0, Math.min(255, Math.round(c * scale)))
        .toString(16)
        .padStart(2, "0")
        .toUpperCase();
      return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
    }
    return fallbackHex;
  }

  function normalizeProperty(name, rawVal) {
    if (name in DROPDOWNS) {
      const list = DROPDOWNS[name];
      if (typeof rawVal === "number" && list[rawVal] !== undefined) {
        return list[rawVal];
      }
      if (typeof rawVal === "string") {
        if (list.includes(rawVal)) return rawVal;
        const idx = parseInt(rawVal, 10);
        if (!Number.isNaN(idx) && list[idx] !== undefined) return list[idx];
      }
      return list[0];
    }
    if (name === "accentTint" || name === "skyTint") {
      const fallback = name === "accentTint" ? "#E8DFCC" : "#0F176D";
      return rgbStringToHex(rawVal, fallback);
    }
    const [minV, maxV, defV] = NUMERIC_LIMITS[name] || [-Infinity, Infinity, 1.0];
    const num = Number(rawVal);
    if (!Number.isFinite(num)) return defV;
    return Math.min(maxV, Math.max(minV, num));
  }

  function installLivelyBridge(controller, renderer) {
    const inputsMap = new Map();
    const panel = document.getElementById("sp-controls-panel");
    const fpsBadge = document.getElementById("sp-status-readout");
    let panelVisible = false;

    const CANONICAL_KEYS = Object.keys(controller.state).reduce((acc, k) => {
      acc[k.toLowerCase()] = k;
      return acc;
    }, {});

    function syncUiFromState(state) {
      for (const [key, el] of inputsMap.entries()) {
        if (!(key in state)) continue;
        const val = state[key];
        el.value = String(val);
        const out = document.getElementById(`val-${key}`);
        if (out) {
          out.textContent = typeof val === "number" ? val.toFixed(key === "hueShift" ? 0 : 2) : String(val);
        }
      }
    }

    function updateStatusReadout() {
      if (!fpsBadge) return;
      const d = renderer.getDiagnostics();
      const hdrTag = d.useFloatFbo ? "HDR16F" : "RGBA8";
      if (!controller.deterministicMode && d.fps > 0) {
        fpsBadge.textContent = `${d.width}×${d.height} · ${Math.round(d.fps)} FPS · ${hdrTag}`;
      } else {
        fpsBadge.textContent = `${d.width}×${d.height} · WebGL2 ${hdrTag}`;
      }
    }

    function applyProperty(rawName, val) {
      const name = (rawName in controller.state)
        ? rawName
        : CANONICAL_KEYS[String(rawName || "").toLowerCase()];
      if (!name || !(name in controller.state)) return;
      const normalized = normalizeProperty(name, val);
      controller.setState(name, normalized);
      syncUiFromState(controller.state);
      if (panelVisible && name === "resolutionPreset") {
        updateStatusReadout();
      }
      if (controller.deterministicMode) {
        renderer.renderFrame();
      }
    }

    // Lively Wallpaper official callback
    window.livelyPropertyListener = function (name, val) {
      applyProperty(name, val);
    };

    // Wallpaper Engine official callback (accepts camelCase and lowercase property keys)
    window.wallpaperPropertyListener = {
      applyUserProperties: function (properties) {
        if (!properties || typeof properties !== "object") return;
        for (const [rawKey, propObj] of Object.entries(properties)) {
          const key = CANONICAL_KEYS[rawKey.toLowerCase()];
          if (!key || !propObj || !("value" in propObj)) continue;
          applyProperty(key, propObj.value);
        }
      }
    };

    // Wire interactive browser test panel (toggled via 'H' key)
    if (panel) {
      panel.querySelectorAll("[data-prop]").forEach((el) => {
        const prop = el.getAttribute("data-prop");
        inputsMap.set(prop, el);
        el.addEventListener("input", () => applyProperty(prop, el.value));
        el.addEventListener("change", () => applyProperty(prop, el.value));
      });

      const resetBtn = document.getElementById("sp-reset-btn");
      if (resetBtn) {
        resetBtn.addEventListener("click", () => {
          controller.resetDefaults();
          syncUiFromState(controller.state);
          if (panelVisible) updateStatusReadout();
        });
      }

      const closeBtn = document.getElementById("sp-close-btn");
      if (closeBtn) {
        closeBtn.addEventListener("click", () => togglePanel(false));
      }

      syncUiFromState(controller.state);
    }

    function togglePanel(forceState) {
      if (!panel) return;
      panelVisible = typeof forceState === "boolean" ? forceState : !panelVisible;
      panel.hidden = !panelVisible;
      if (panelVisible) {
        updateStatusReadout();
      }
    }

    window.addEventListener("keydown", (e) => {
      if (e.key === "h" || e.key === "H") {
        if (document.activeElement && ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) {
          return;
        }
        e.preventDefault();
        togglePanel();
      } else if (e.key === "Escape" && panelVisible) {
        togglePanel(false);
      }
    });

    setInterval(() => {
      if (panelVisible) updateStatusReadout();
    }, 500);

    return { applyProperty, syncUiFromState, togglePanel };
  }

  ns.installLivelyBridge = installLivelyBridge;
})(window.SilverPalace = window.SilverPalace || {});
