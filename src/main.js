(function (ns) {
  "use strict";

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
      const tryDataUri = () => {
        if (!inlineDataUrl) {
          reject(new Error(`Missing both ${relativePath} and inline fallback data.`));
          return;
        }
        const imgFallback = new Image();
        imgFallback.onload = () => resolve(imgFallback);
        imgFallback.onerror = () => reject(new Error(`Failed to decode inline data for ${relativePath}.`));
        imgFallback.src = inlineDataUrl;
      };

      if (window.location.protocol === "file:" && inlineDataUrl) {
        tryDataUri();
        return;
      }

      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = () => tryDataUri();
      img.src = relativePath;
    });
  }

  async function bootstrap() {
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
      getDiagnostics: () => renderer.getDiagnostics()
    };
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrap);
  } else {
    bootstrap();
  }
})(window.SilverPalace = window.SilverPalace || {});
