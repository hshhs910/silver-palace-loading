(function (ns) {
  "use strict";

  const DEFAULT_STATE = {
    globalSpeed: 1.0,
    orbitSpeed: 1.0,
    nebulaFlowSpeed: 1.0,
    pulseSpeed: 1.0,
    colorPreset: "Original Silver Palace",
    contrast: 1.08,
    brightness: 1.0,
    saturation: 1.05,
    hueShift: 0,
    accentTint: "#E8DFCC",
    skyTint: "#0F176D",
    bloomIntensity: 1.0,
    iconReadabilityDim: 0.0,
    resolutionPreset: "Auto",
    sharpness: 0.4,
    fpsLimit: "60",
    particleDensity: 1.0
  };

  class LayerController {
    constructor() {
      this.state = { ...DEFAULT_STATE };
      this.orbitTime = 0;
      this.nebulaTime = 0;
      this.pulseTime = 0;
      this.deterministicMode = false;
      this.onChangeCallbacks = [];
    }

    onChange(cb) {
      this.onChangeCallbacks.push(cb);
    }

    setState(key, val) {
      if (!(key in this.state)) return false;
      this.state[key] = val;
      for (const cb of this.onChangeCallbacks) {
        cb(key, val, this.state);
      }
      return true;
    }

    resetDefaults() {
      this.state = { ...DEFAULT_STATE };
      this.deterministicMode = false;
      for (const cb of this.onChangeCallbacks) {
        cb("*", null, this.state);
      }
    }

    /**
     * Advance independent animation clocks so speed changes remain smooth
     * and globalSpeed === 0 pauses all animations without jumps on resume.
     */
    advance(dtSec) {
      if (this.deterministicMode) return;
      const dt = Math.min(Math.max(dtSec, 0), 0.1);
      const g = Math.max(0, this.state.globalSpeed);
      this.orbitTime += dt * g * Math.max(0, this.state.orbitSpeed);
      this.nebulaTime += dt * g * Math.max(0, this.state.nebulaFlowSpeed);
      this.pulseTime += dt * g * Math.max(0, this.state.pulseSpeed);
    }

    /**
     * Jump all layer clocks to an exact video timestamp (for Phase 3 comparison).
     */
    setDeterministicTime(tSec) {
      this.deterministicMode = true;
      this.orbitTime = tSec * Math.max(0, this.state.orbitSpeed);
      this.nebulaTime = tSec * Math.max(0, this.state.nebulaFlowSpeed);
      this.pulseTime = tSec * Math.max(0, this.state.pulseSpeed);
    }

    clearDeterministicTime() {
      this.deterministicMode = false;
    }
  }

  ns.DEFAULT_STATE = DEFAULT_STATE;
  ns.LayerController = LayerController;
})(window.SilverPalace = window.SilverPalace || {});
