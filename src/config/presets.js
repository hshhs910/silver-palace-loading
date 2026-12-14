(function (ns) {
  "use strict";

  /**
   * Color & Grading Presets for Silver Palace 4K Live Wallpaper.
   * Default preset ("Original Silver Palace") preserves measured spec.json palette
   * with neutral tintStrength = 0 so original RGB/LAB fidelity is untouched.
   */
  const PRESET_NAMES = [
    "Original Silver Palace",
    "High-Contrast Royal Gold",
    "Midnight Sapphire",
    "Astral Silver",
    "Custom"
  ];

  const PRESETS = {
    "Original Silver Palace": {
      skyTint: "#0F176D",
      accentTint: "#E8DFCC",
      tintStrength: 0.0,
      preserveOriginal: 1.0,
      contrastOffset: -0.08,
      brightnessMul: 1.0,
      saturationMul: 1.0 / 1.05,
      bloomMul: 1.0
    },
    "High-Contrast Royal Gold": {
      skyTint: "#050B44",
      accentTint: "#FFD27D",
      tintStrength: 0.72,
      preserveOriginal: 0.12,
      contrastOffset: 0.14,
      brightnessMul: 0.98,
      saturationMul: 1.12,
      bloomMul: 1.22
    },
    "Midnight Sapphire": {
      skyTint: "#071E59",
      accentTint: "#A6D4FF",
      tintStrength: 0.68,
      preserveOriginal: 0.25,
      contrastOffset: 0.04,
      brightnessMul: 0.92,
      saturationMul: 1.02,
      bloomMul: 0.95
    },
    "Astral Silver": {
      skyTint: "#0C142B",
      accentTint: "#F0F4FF",
      tintStrength: 0.74,
      preserveOriginal: 0.20,
      contrastOffset: 0.10,
      brightnessMul: 1.02,
      saturationMul: 0.85,
      bloomMul: 1.12
    },
    "Custom": {
      skyTint: null,
      accentTint: null,
      tintStrength: 0.65,
      preserveOriginal: 0.25,
      contrastOffset: 0.0,
      brightnessMul: 1.0,
      saturationMul: 1.0,
      bloomMul: 1.0
    }
  };

  function hexToLinearRgb(hex) {
    if (typeof hex !== "string") return [1, 1, 1];
    const clean = hex.replace("#", "").trim();
    const full = clean.length === 3
      ? clean.split("").map((c) => c + c).join("")
      : clean.padEnd(6, "0").slice(0, 6);
    const r = parseInt(full.slice(0, 2), 16) / 255;
    const g = parseInt(full.slice(2, 4), 16) / 255;
    const b = parseInt(full.slice(4, 6), 16) / 255;
    return [
      Math.pow(Number.isFinite(r) ? r : 1, 2.2),
      Math.pow(Number.isFinite(g) ? g : 1, 2.2),
      Math.pow(Number.isFinite(b) ? b : 1, 2.2)
    ];
  }

  function resolveEffectiveGrading(state) {
    const presetName = PRESET_NAMES.includes(state.colorPreset)
      ? state.colorPreset
      : PRESET_NAMES[0];
    const p = PRESETS[presetName];

    let skyHex = p.skyTint || state.skyTint;
    let accentHex = p.accentTint || state.accentTint;
    let tintStrength = p.tintStrength;

    // Allow manual color pickers to take effect even if user tweaks them on Original
    if (presetName === "Original Silver Palace") {
      const userChangedSky = state.skyTint.toUpperCase() !== "#0F176D";
      const userChangedAccent = state.accentTint.toUpperCase() !== "#E8DFCC";
      if (userChangedSky || userChangedAccent) {
        skyHex = state.skyTint;
        accentHex = state.accentTint;
        tintStrength = 0.62;
      }
    }

    return {
      presetName,
      skyTintLin: hexToLinearRgb(skyHex),
      accentTintLin: hexToLinearRgb(accentHex),
      tintStrength,
      preserveOriginal: p.preserveOriginal,
      contrast: Math.max(0.4, state.contrast + p.contrastOffset),
      brightness: state.brightness * p.brightnessMul,
      saturation: state.saturation * p.saturationMul,
      hueShiftDeg: state.hueShift,
      bloomIntensity: state.bloomIntensity * p.bloomMul,
      iconReadabilityDim: state.iconReadabilityDim,
      sharpness: state.sharpness
    };
  }

  ns.PRESET_NAMES = PRESET_NAMES;
  ns.PRESETS = PRESETS;
  ns.resolveEffectiveGrading = resolveEffectiveGrading;
})(window.SilverPalace = window.SilverPalace || {});
