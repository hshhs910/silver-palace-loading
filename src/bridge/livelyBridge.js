(function (ns) {
  "use strict";

  const DROPDOWNS = {
    colorPreset: ns.PRESET_NAMES,
    resolutionPreset: ["Auto", "1080p", "1440p", "4K (3840x2160)"],
    fpsLimit: ["30", "60", "120", "Unlimited"]
  };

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
      if (typeof rawVal === "string" && rawVal.startsWith("#")) return rawVal;
      return name === "accentTint" ? "#E8DFCC" : "#0F176D";
    }
    const num = Number(rawVal);
    return Number.isFinite(num) ? num : 1.0;
  }

  function installLivelyBridge(controller, renderer) {
    const inputsMap = new Map();
    const panel = document.getElementById("sp-controls-panel");
    const fpsBadge = document.getElementById("sp-status-readout");
    let panelVisible = false;

    function syncUiFromState(state) {
      for (const [key, el] of inputsMap.entries()) {
        if (!(key in state)) continue;
        const val = state[key];
        if (el.tagName === "SELECT") {
          el.value = String(val);
        } else {
          el.value = String(val);
        }
        const out = document.getElementById(`val-${key}`);
        if (out) {
          out.textContent = typeof val === "number" ? val.toFixed(key === "hueShift" ? 0 : 2) : String(val);
        }
      }
    }

    function applyProperty(name, val) {
      if (!(name in controller.state)) return;
      const normalized = normalizeProperty(name, val);
      controller.setState(name, normalized);
      syncUiFromState(controller.state);
      if (controller.deterministicMode) {
        renderer.renderFrame();
      }
    }

    // Lively Wallpaper official callback
    window.livelyPropertyListener = function (name, val) {
      applyProperty(name, val);
    };

    // Wallpaper Engine compatibility callback
    window.wallpaperPropertyListener = {
      applyUserProperties: function (props) {
        for (const [k, obj] of Object.entries(props || {})) {
          if (obj && "value" in obj) {
            applyProperty(k, obj.value);
          }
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
      if (!panelVisible || !fpsBadge) return;
      const d = renderer.getDiagnostics();
      fpsBadge.textContent = `${d.width}x${d.height} | ${d.fps} FPS | ${d.useFloatFbo ? "HDR16F" : "RGBA8"}`;
    }, 500);

    return { applyProperty, syncUiFromState, togglePanel };
  }

  ns.installLivelyBridge = installLivelyBridge;
})(window.SilverPalace = window.SilverPalace || {});
