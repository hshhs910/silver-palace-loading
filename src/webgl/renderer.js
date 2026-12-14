(function (ns) {
  "use strict";

  const RESOLUTION_MAP = {
    "Auto": null,
    "1080p": [1920, 1080],
    "1440p": [2560, 1440],
    "4K (3840x2160)": [3840, 2160]
  };

  function compileShader(gl, type, source, label) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh) || "Unknown shader error";
      gl.deleteShader(sh);
      throw new Error(`Shader compile error (${label}): ${log}`);
    }
    return sh;
  }

  function linkProgram(gl, vertSrc, fragSrc, label) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc, `${label}.vert`);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc, `${label}.frag`);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) || "Unknown link error";
      gl.deleteProgram(prog);
      throw new Error(`Program link error (${label}): ${log}`);
    }
    return prog;
  }

  function createFbo(gl, width, height, useFloat) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const internalFmt = useFloat ? gl.RGBA16F : gl.RGBA8;
    const type = useFloat ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, width, height, 0, gl.RGBA, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.deleteTexture(tex);
      gl.deleteFramebuffer(fbo);
      return null;
    }
    return { fbo, tex, width, height };
  }

  function destroyFbo(gl, target) {
    if (!target) return;
    gl.deleteFramebuffer(target.fbo);
    gl.deleteTexture(target.tex);
  }

  function createFloatDataTex(gl, width, height, data) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  function buildRayTexture(gl, sceneData) {
    const W = 64;
    const H = 2;
    const data = new Float32Array(W * H * 4);
    const deg2rad = Math.PI / 180;
    const rays = sceneData.lower_rays || [];

    for (let i = 0; i < Math.min(rays.length, W); i++) {
      const r = rays[i];
      const idx0 = i * 4;
      data[idx0 + 0] = r.angle_deg * deg2rad;
      data[idx0 + 1] = r.r_start_norm_h;
      data[idx0 + 2] = r.r_end_norm_h;
      data[idx0 + 3] = r.brightness;

      const idx1 = (W + i) * 4;
      data[idx1 + 0] = r.phase || 0;
      data[idx1 + 1] = r.tip_brightness !== undefined ? r.tip_brightness : r.brightness;
      data[idx1 + 2] = 0;
      data[idx1 + 3] = 0;
    }

    return createFloatDataTex(gl, W, H, data);
  }

  function buildLensingContourTexture(gl, sceneData) {
    const W = 360;
    const H = 1;
    const data = new Float32Array(W * H * 4);
    const contour = sceneData.lensingContour360 || [];

    for (let i = 0; i < Math.min(contour.length, W); i++) {
      const c = contour[i];
      const idx = i * 4;
      data[idx + 0] = c[0];
      data[idx + 1] = c[1];
      data[idx + 2] = c[2];
      data[idx + 3] = c[3];
    }

    return createFloatDataTex(gl, W, H, data);
  }

  function buildHorizonTexture(gl, sceneData) {
    const W = 128;
    const H = 2;
    const data = new Float32Array(W * H * 4);
    const prof = sceneData.horizon_profile || [];

    for (let i = 0; i < Math.min(prof.length, W); i++) {
      const hp = prof[i];
      const idx0 = i * 4;
      data[idx0 + 0] = hp[0];
      data[idx0 + 1] = hp[1];
      data[idx0 + 2] = hp[2];
      data[idx0 + 3] = hp[3];

      const idx1 = (W + i) * 4;
      data[idx1 + 0] = hp[4] || 0;
      data[idx1 + 1] = hp[5] !== undefined ? hp[5] : 0.5;
      data[idx1 + 2] = 0;
      data[idx1 + 3] = 0;
    }

    return createFloatDataTex(gl, W, H, data);
  }

  class SilverPalaceRenderer {
    constructor(canvas, controller, sceneData, shaders) {
      this.canvas = canvas;
      this.controller = controller;
      this.sceneData = sceneData;
      this.shaders = shaders;

      const gl = canvas.getContext("webgl2", {
        antialias: false,
        alpha: false,
        depth: false,
        stencil: false,
        powerPreference: "high-performance",
        preserveDrawingBuffer: true
      });
      if (!gl) {
        throw new Error("WebGL2 is not supported on this browser/GPU.");
      }
      this.gl = gl;

      this.hasFloatFbo = Boolean(gl.getExtension("EXT_color_buffer_float"));
      this.useFloatFbo = this.hasFloatFbo;
      this.vao = gl.createVertexArray();
      gl.bindVertexArray(this.vao);

      this.progScene = linkProgram(gl, shaders.fullscreenVert, shaders.sceneFrag, "scene");
      this.progSprites = linkProgram(gl, shaders.spritesVert, shaders.spritesFrag, "sprites");
      this.progSceneBh = linkProgram(gl, shaders.fullscreenVert, shaders.sceneBhFrag, "scene_bh");
      this.progParticles = linkProgram(gl, shaders.particlesVert, shaders.particlesFrag, "particles");
      this.progExtract = linkProgram(gl, shaders.fullscreenVert, shaders.bloomExtractFrag, "bloom_extract");
      this.progBlur = linkProgram(gl, shaders.fullscreenVert, shaders.bloomBlurFrag, "bloom_blur");
      this.progComposite = linkProgram(gl, shaders.fullscreenVert, shaders.compositePostFrag, "composite_post");

      this.cacheUniforms();

      this.rayTex = buildRayTexture(gl, sceneData);
      this.lensingContourTex = buildLensingContourTexture(gl, sceneData);
      this.horizonTex = buildHorizonTexture(gl, sceneData);

      this.staticPlateTex = this.createPlaceholderTex([1, 2, 27, 255], gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE);
      this.ribbonFlowTex = this.createPlaceholderTex([128, 128, 0, 255], gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE);
      this.ribbonPigmentTex = this.createPlaceholderTex([4, 9, 40, 255], gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE);
      this.impastoBrushTex = this.createPlaceholderTex([128, 118, 0, 255], gl.REPEAT, gl.REPEAT);
      this.archPolarTex = this.createPlaceholderTex([24, 24, 38, 255], gl.REPEAT, gl.CLAMP_TO_EDGE);
      this.glyphAtlasTex = this.createPlaceholderTex([0, 0, 0, 0], gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE);
      this.horizonBeamTex = this.createPlaceholderTex([0, 0, 0, 0], gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE);
      this.lowerFanTex = this.createPlaceholderTex([0, 0, 0, 0], gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE);
      this.innerOrbitTex = this.createPlaceholderTex([0, 0, 0, 0], gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE);

      this.spriteSystem = new ns.SpriteSystem(gl, sceneData);
      this.particleSystem = new ns.ParticleSystem(gl, sceneData);

      this.plateLoaded = false;
      this.ribbonFlowLoaded = false;
      this.ribbonPigmentLoaded = false;
      this.impastoBrushLoaded = false;
      this.archPolarLoaded = false;
      this.glyphAtlasLoaded = false;
      this.horizonBeamLoaded = false;
      this.lowerFanLoaded = false;
      this.innerOrbitLoaded = false;
      this.needsRender = true;

      this.fbos = { scene: null, q1: null, q2: null, e1: null, e2: null };
      this.width = 0;
      this.height = 0;

      this.rafId = 0;
      this.running = false;
      this.lastTickMs = 0;
      this.lastRenderMs = 0;
      this.frameAccumulatorMs = 0;
      this.fpsWindowStart = 0;
      this.fpsFrameCount = 0;
      this.currentFps = 0;

      this.boundVisibility = () => this.handleVisibility();
      this.boundResize = () => this.resizeIfNeeded();
      document.addEventListener("visibilitychange", this.boundVisibility);
      window.addEventListener("resize", this.boundResize);

      this.controller.onChange((key) => {
        this.needsRender = true;
        if (key === "fpsLimit" || key === "*") {
          this.frameAccumulatorMs = 0;
        }
        if (key === "resolutionPreset" || key === "*") {
          this.resizeIfNeeded();
        }
      });

      this.resizeIfNeeded();
    }

    createPlaceholderTex(rgbaBytes, wrapS, wrapT) {
      const gl = this.gl;
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      const px = new Uint8Array(rgbaBytes);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapT);
      return tex;
    }

    uploadImageTex(tex, img, options) {
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, options.wrapS);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, options.wrapT);
      if (options.mipmap) {
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.generateMipmap(gl.TEXTURE_2D);
        if (options.maxLod !== undefined) {
          gl.texParameterf(gl.TEXTURE_2D, gl.TEXTURE_MAX_LOD, options.maxLod);
        }
      } else {
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      }
      this.needsRender = true;
    }

    uploadStaticPlateImage(img) {
      const gl = this.gl;
      this.uploadImageTex(this.staticPlateTex, img, {
        mipmap: true,
        wrapS: gl.CLAMP_TO_EDGE,
        wrapT: gl.CLAMP_TO_EDGE
      });
      this.plateLoaded = true;
    }

    uploadRibbonFlowImage(img) {
      const gl = this.gl;
      this.uploadImageTex(this.ribbonFlowTex, img, {
        mipmap: false,
        wrapS: gl.CLAMP_TO_EDGE,
        wrapT: gl.CLAMP_TO_EDGE
      });
      this.ribbonFlowLoaded = true;
    }

    uploadRibbonPigmentImage(img) {
      const gl = this.gl;
      this.uploadImageTex(this.ribbonPigmentTex, img, {
        mipmap: true,
        wrapS: gl.CLAMP_TO_EDGE,
        wrapT: gl.CLAMP_TO_EDGE
      });
      this.ribbonPigmentLoaded = true;
    }

    uploadImpastoBrushImage(img) {
      const gl = this.gl;
      this.uploadImageTex(this.impastoBrushTex, img, {
        mipmap: true,
        wrapS: gl.REPEAT,
        wrapT: gl.REPEAT
      });
      this.impastoBrushLoaded = true;
    }

    uploadArchPolarImage(img) {
      const gl = this.gl;
      this.uploadImageTex(this.archPolarTex, img, {
        mipmap: false,
        wrapS: gl.REPEAT,
        wrapT: gl.CLAMP_TO_EDGE
      });
      this.archPolarLoaded = true;
    }

    uploadGlyphAtlasImage(img) {
      const gl = this.gl;
      this.uploadImageTex(this.glyphAtlasTex, img, {
        mipmap: true,
        maxLod: 2.0,
        wrapS: gl.CLAMP_TO_EDGE,
        wrapT: gl.CLAMP_TO_EDGE
      });
      this.glyphAtlasLoaded = true;
    }

    uploadHorizonBeamImage(img) {
      const gl = this.gl;
      this.uploadImageTex(this.horizonBeamTex, img, {
        mipmap: false,
        wrapS: gl.CLAMP_TO_EDGE,
        wrapT: gl.CLAMP_TO_EDGE
      });
      this.horizonBeamLoaded = true;
    }

    uploadLowerFanImage(img) {
      const gl = this.gl;
      this.uploadImageTex(this.lowerFanTex, img, {
        mipmap: true,
        maxLod: 2.0,
        wrapS: gl.CLAMP_TO_EDGE,
        wrapT: gl.CLAMP_TO_EDGE
      });
      this.lowerFanLoaded = true;
    }

    uploadInnerOrbitImage(img) {
      const gl = this.gl;
      this.uploadImageTex(this.innerOrbitTex, img, {
        mipmap: true,
        maxLod: 2.0,
        wrapS: gl.CLAMP_TO_EDGE,
        wrapT: gl.CLAMP_TO_EDGE
      });
      this.innerOrbitLoaded = true;
    }

    cacheUniforms() {
      const gl = this.gl;
      const getLocs = (prog, names) => {
        const out = {};
        for (const n of names) out[n] = gl.getUniformLocation(prog, n);
        return out;
      };

      this.uScene = getLocs(this.progScene, [
        "uStaticPlate", "uRibbonFlow", "uRibbonPigment", "uImpastoBrush",
        "uResolution", "uNebulaTime", "uPulseTime", "uAnchorTime",
        "uVMaxUvPerSec", "uFlowCycleSec", "uFlowSpeedMul", "uImpastoStrength",
        "uParticleDensity", "uSkyTint", "uAccentTint", "uTintStrength"
      ]);

      this.uSprites = getLocs(this.progSprites, [
        "uGlyphAtlas", "uResolution",
        "uOrbitTime", "uNebulaTime", "uPulseTime", "uAnchorTime",
        "uCyclePeriodSec", "uOuterRingCenter", "uOuterOmegaRad",
        "uSkyTint", "uAccentTint", "uTintStrength"
      ]);

      this.uSceneBh = getLocs(this.progSceneBh, [
        "uLensingContour", "uHorizonTex", "uArchPolar", "uImpastoBrush",
        "uHorizonBeam", "uLowerFan", "uInnerOrbit",
        "uResolution", "uOrbitTime", "uNebulaTime", "uPulseTime", "uAnchorTime", "uCyclePeriodSec",
        "uBhCenter", "uBeamSlope", "uBeamOffsetY", "uArchFlowRad",
        "uInnerOmegaRad", "uFanOmegaRad", "uInnerOrbitRMaxH", "uLowerFanRMaxH",
        "uHorizonHalfH", "uArchOuterPadH",
        "uSkyTint", "uAccentTint", "uTintStrength"
      ]);

      this.uParticles = getLocs(this.progParticles, [
        "uRibbonFlow", "uRibbonPigment", "uResolution",
        "uOrbitTime", "uNebulaTime", "uPulseTime", "uAnchorTime", "uVMaxUvPerSec",
        "uBhCenter", "uBhCoreR", "uInnerOmegaRad", "uOuterOmegaRad", "uArchFlowRad", "uOuterRingCenter",
        "uSkyTint", "uAccentTint", "uTintStrength"
      ]);

      this.uExtract = getLocs(this.progExtract, ["uSceneTex", "uThreshold", "uKnee"]);
      this.uBlur = getLocs(this.progBlur, ["uInputTex", "uTexelOffset"]);
      this.uComposite = getLocs(this.progComposite, [
        "uSceneTex", "uBloomQuarterTex", "uBloomEighthTex", "uTexelSize",
        "uBloomIntensity", "uSharpness", "uContrast", "uBrightness",
        "uSaturation", "uHueShiftDeg", "uIconReadabilityDim", "uPreserveOriginal"
      ]);
    }

    computeTargetSize() {
      const preset = this.controller.state.resolutionPreset;
      const fixed = RESOLUTION_MAP[preset];
      if (fixed) {
        return fixed;
      }
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      const w = Math.max(320, Math.min(3840, Math.round(window.innerWidth * dpr)));
      const h = Math.max(180, Math.min(2160, Math.round(window.innerHeight * dpr)));
      return [w, h];
    }

    resizeIfNeeded() {
      const [tw, th] = this.computeTargetSize();
      if (tw === this.width && th === this.height) return;

      this.width = tw;
      this.height = th;
      this.canvas.width = tw;
      this.canvas.height = th;
      this.needsRender = true;

      const gl = this.gl;
      for (const k of Object.keys(this.fbos)) {
        destroyFbo(gl, this.fbos[k]);
        this.fbos[k] = null;
      }

      const qw = Math.max(64, Math.floor(tw / 4));
      const qh = Math.max(36, Math.floor(th / 4));
      const ew = Math.max(32, Math.floor(tw / 8));
      const eh = Math.max(18, Math.floor(th / 8));

      let scene = createFbo(gl, tw, th, this.useFloatFbo);
      if (!scene && this.useFloatFbo) {
        this.useFloatFbo = false;
        scene = createFbo(gl, tw, th, false);
      }
      this.fbos.scene = scene;
      this.fbos.q1 = createFbo(gl, qw, qh, this.useFloatFbo);
      this.fbos.q2 = createFbo(gl, qw, qh, this.useFloatFbo);
      this.fbos.e1 = createFbo(gl, ew, eh, this.useFloatFbo);
      this.fbos.e2 = createFbo(gl, ew, eh, this.useFloatFbo);
    }

    renderFrame() {
      if (!this.fbos.scene) return;
      const gl = this.gl;
      const grading = ns.resolveEffectiveGrading(this.controller.state);
      const spec = this.sceneData.spec;
      const v3Meta = this.sceneData.v3_meta || {};
      const deg2rad = Math.PI / 180;

      const anchorTime = v3Meta.anchor_t_sec !== undefined ? v3Meta.anchor_t_sec : 1.658;
      const cyclePeriodSec = v3Meta.cycle_period_sec !== undefined ? v3Meta.cycle_period_sec : 8.033333;
      const outerOmegaDeg = v3Meta.omega_outer_deg_s_measured !== undefined
        ? v3Meta.omega_outer_deg_s_measured
        : spec.outer_ring_omega_deg_s;
      const vMaxUvPerSec = this.sceneData.v_max_uv_per_sec !== undefined ? this.sceneData.v_max_uv_per_sec : 0.085;

      // Pass 1: Static Plate + Dual-Phase RK2 Flow-Mapped Ribbons + Lower 61-Ray Fan -> HDR FBO
      gl.bindVertexArray(this.vao);
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos.scene.fbo);
      gl.viewport(0, 0, this.width, this.height);
      gl.useProgram(this.progScene);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.staticPlateTex);
      gl.uniform1i(this.uScene.uStaticPlate, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.ribbonFlowTex);
      gl.uniform1i(this.uScene.uRibbonFlow, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.ribbonPigmentTex);
      gl.uniform1i(this.uScene.uRibbonPigment, 2);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.impastoBrushTex);
      gl.uniform1i(this.uScene.uImpastoBrush, 3);

      gl.uniform2f(this.uScene.uResolution, this.width, this.height);
      gl.uniform1f(this.uScene.uNebulaTime, this.controller.nebulaTime);
      gl.uniform1f(this.uScene.uPulseTime, this.controller.pulseTime);
      gl.uniform1f(this.uScene.uAnchorTime, anchorTime);

      gl.uniform1f(this.uScene.uVMaxUvPerSec, vMaxUvPerSec);
      gl.uniform1f(this.uScene.uFlowCycleSec, 1.38);
      gl.uniform1f(this.uScene.uFlowSpeedMul, 1.50);
      gl.uniform1f(this.uScene.uImpastoStrength, 0.42);

      gl.uniform1f(this.uScene.uParticleDensity, this.controller.state.particleDensity);
      gl.uniform3fv(this.uScene.uSkyTint, grading.skyTintLin);
      gl.uniform3fv(this.uScene.uAccentTint, grading.accentTintLin);
      gl.uniform1f(this.uScene.uTintStrength, grading.tintStrength);

      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // Pass 2: 55 Outer Glyphs + 11:20 Vortex 4K Atlas Sprites -> HDR FBO
      gl.useProgram(this.progSprites);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.glyphAtlasTex);
      gl.uniform1i(this.uSprites.uGlyphAtlas, 0);

      gl.uniform2f(this.uSprites.uResolution, this.width, this.height);
      gl.uniform1f(this.uSprites.uOrbitTime, this.controller.orbitTime);
      gl.uniform1f(this.uSprites.uNebulaTime, this.controller.nebulaTime);
      gl.uniform1f(this.uSprites.uPulseTime, this.controller.pulseTime);
      gl.uniform1f(this.uSprites.uAnchorTime, anchorTime);
      gl.uniform1f(this.uSprites.uCyclePeriodSec, cyclePeriodSec);
      gl.uniform2f(this.uSprites.uOuterRingCenter, spec.outer_ring_center_norm[0], spec.outer_ring_center_norm[1]);
      gl.uniform1f(this.uSprites.uOuterOmegaRad, outerOmegaDeg * deg2rad);
      gl.uniform3fv(this.uSprites.uSkyTint, grading.skyTintLin);
      gl.uniform3fv(this.uSprites.uAccentTint, grading.accentTintLin);
      gl.uniform1f(this.uSprites.uTintStrength, grading.tintStrength);

      this.spriteSystem.draw(gl);

      // Pass 3: Black Hole Core + Polar Lensing Arch + Anti-Overshoot Horizon Beam -> HDR FBO
      gl.bindVertexArray(this.vao);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.progSceneBh);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.lensingContourTex);
      gl.uniform1i(this.uSceneBh.uLensingContour, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.horizonTex);
      gl.uniform1i(this.uSceneBh.uHorizonTex, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.archPolarTex);
      gl.uniform1i(this.uSceneBh.uArchPolar, 2);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.impastoBrushTex);
      gl.uniform1i(this.uSceneBh.uImpastoBrush, 3);

      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.horizonBeamTex);
      gl.uniform1i(this.uSceneBh.uHorizonBeam, 4);

      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D, this.lowerFanTex);
      gl.uniform1i(this.uSceneBh.uLowerFan, 5);

      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_2D, this.innerOrbitTex);
      gl.uniform1i(this.uSceneBh.uInnerOrbit, 6);

      gl.uniform2f(this.uSceneBh.uResolution, this.width, this.height);
      gl.uniform1f(this.uSceneBh.uOrbitTime, this.controller.orbitTime);
      gl.uniform1f(this.uSceneBh.uNebulaTime, this.controller.nebulaTime);
      gl.uniform1f(this.uSceneBh.uPulseTime, this.controller.pulseTime);
      gl.uniform1f(this.uSceneBh.uAnchorTime, anchorTime);
      gl.uniform1f(this.uSceneBh.uCyclePeriodSec, cyclePeriodSec);

      const innerOmegaDeg = v3Meta.omega_inner_deg_s_measured !== undefined
        ? v3Meta.omega_inner_deg_s_measured
        : -5.25;
      const fanOmegaDeg = v3Meta.omega_fan_deg_s_measured !== undefined
        ? v3Meta.omega_fan_deg_s_measured
        : -9.25;
      gl.uniform2f(this.uSceneBh.uBhCenter, spec.bh_center_norm[0], spec.bh_center_norm[1]);
      gl.uniform1f(this.uSceneBh.uBeamSlope, Math.tan(spec.beam_tilt_deg * deg2rad));
      gl.uniform1f(this.uSceneBh.uBeamOffsetY, 0.003590);
      gl.uniform1f(this.uSceneBh.uArchFlowRad, spec.arch_flow_deg_s * deg2rad);
      gl.uniform1f(this.uSceneBh.uInnerOmegaRad, innerOmegaDeg * deg2rad);
      gl.uniform1f(this.uSceneBh.uFanOmegaRad, fanOmegaDeg * deg2rad);
      gl.uniform1f(this.uSceneBh.uInnerOrbitRMaxH, v3Meta.inner_orbit_r_max_h !== undefined ? v3Meta.inner_orbit_r_max_h : (640.0 / 2160.0));
      gl.uniform1f(this.uSceneBh.uLowerFanRMaxH, v3Meta.lower_fan_r_max_h !== undefined ? v3Meta.lower_fan_r_max_h : (512.0 / 2160.0));
      gl.uniform1f(this.uSceneBh.uHorizonHalfH, v3Meta.horizon_strip_half_h !== undefined ? v3Meta.horizon_strip_half_h : 0.022);
      gl.uniform1f(this.uSceneBh.uArchOuterPadH, v3Meta.arch_polar_outer_pad_h !== undefined ? v3Meta.arch_polar_outer_pad_h : 0.008);
      gl.uniform3fv(this.uSceneBh.uSkyTint, grading.skyTintLin);
      gl.uniform3fv(this.uSceneBh.uAccentTint, grading.accentTintLin);
      gl.uniform1f(this.uSceneBh.uTintStrength, grading.tintStrength);

      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.disable(gl.BLEND);

      // Pass 4: 14,000 PDF-Spawned Flow-Advected Fine Sand Grains (skip discrete inner dots when 4K innerOrbitTex loaded)
      gl.useProgram(this.progParticles);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.ribbonFlowTex);
      gl.uniform1i(this.uParticles.uRibbonFlow, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.ribbonPigmentTex);
      gl.uniform1i(this.uParticles.uRibbonPigment, 2);

      gl.uniform2f(this.uParticles.uResolution, this.width, this.height);
      gl.uniform1f(this.uParticles.uOrbitTime, this.controller.orbitTime);
      gl.uniform1f(this.uParticles.uNebulaTime, this.controller.nebulaTime);
      gl.uniform1f(this.uParticles.uPulseTime, this.controller.pulseTime);
      gl.uniform1f(this.uParticles.uAnchorTime, anchorTime);
      gl.uniform1f(this.uParticles.uVMaxUvPerSec, vMaxUvPerSec);

      gl.uniform2f(this.uParticles.uBhCenter, spec.bh_center_norm[0], spec.bh_center_norm[1]);
      gl.uniform1f(this.uParticles.uBhCoreR, spec.bh_r_core_norm_h);
      gl.uniform1f(this.uParticles.uInnerOmegaRad, innerOmegaDeg * deg2rad);
      gl.uniform1f(this.uParticles.uOuterOmegaRad, outerOmegaDeg * deg2rad);
      gl.uniform1f(this.uParticles.uArchFlowRad, spec.arch_flow_deg_s * deg2rad);
      gl.uniform2f(this.uParticles.uOuterRingCenter, spec.outer_ring_center_norm[0], spec.outer_ring_center_norm[1]);
      gl.uniform3fv(this.uParticles.uSkyTint, grading.skyTintLin);
      gl.uniform3fv(this.uParticles.uAccentTint, grading.accentTintLin);
      gl.uniform1f(this.uParticles.uTintStrength, grading.tintStrength);

      if (!this.innerOrbitLoaded) {
        this.particleSystem.drawInnerDots(gl);
      }
      this.particleSystem.drawSandParticles(gl, this.controller.state.particleDensity);

      gl.bindVertexArray(this.vao);

      // Pass 5: Selective Bloom Extract -> Quarter FBO q1
      const q1 = this.fbos.q1;
      const q2 = this.fbos.q2;
      const e1 = this.fbos.e1;
      const e2 = this.fbos.e2;

      gl.bindFramebuffer(gl.FRAMEBUFFER, q1.fbo);
      gl.viewport(0, 0, q1.width, q1.height);
      gl.useProgram(this.progExtract);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.fbos.scene.tex);
      gl.uniform1i(this.uExtract.uSceneTex, 0);
      gl.uniform1f(this.uExtract.uThreshold, 0.98);
      gl.uniform1f(this.uExtract.uKnee, 0.16);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // Pass 6: Separable Bloom Blur (Quarter H/V + Eighth H/V)
      gl.useProgram(this.progBlur);

      gl.bindFramebuffer(gl.FRAMEBUFFER, q2.fbo);
      gl.viewport(0, 0, q2.width, q2.height);
      gl.bindTexture(gl.TEXTURE_2D, q1.tex);
      gl.uniform1i(this.uBlur.uInputTex, 0);
      gl.uniform2f(this.uBlur.uTexelOffset, 1.3 / q1.width, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.bindFramebuffer(gl.FRAMEBUFFER, q1.fbo);
      gl.bindTexture(gl.TEXTURE_2D, q2.tex);
      gl.uniform2f(this.uBlur.uTexelOffset, 0, 1.3 / q1.height);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.bindFramebuffer(gl.FRAMEBUFFER, e1.fbo);
      gl.viewport(0, 0, e1.width, e1.height);
      gl.bindTexture(gl.TEXTURE_2D, q1.tex);
      gl.uniform2f(this.uBlur.uTexelOffset, 1.6 / e1.width, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.bindFramebuffer(gl.FRAMEBUFFER, e2.fbo);
      gl.bindTexture(gl.TEXTURE_2D, e1.tex);
      gl.uniform2f(this.uBlur.uTexelOffset, 0, 1.6 / e1.height);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // Pass 7: Composite & Highlight-Safe Post-Processing to Screen
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.width, this.height);
      gl.useProgram(this.progComposite);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.fbos.scene.tex);
      gl.uniform1i(this.uComposite.uSceneTex, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, q1.tex);
      gl.uniform1i(this.uComposite.uBloomQuarterTex, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, e2.tex);
      gl.uniform1i(this.uComposite.uBloomEighthTex, 2);

      gl.uniform2f(this.uComposite.uTexelSize, 1.0 / this.width, 1.0 / this.height);
      gl.uniform1f(this.uComposite.uBloomIntensity, grading.bloomIntensity);
      gl.uniform1f(this.uComposite.uSharpness, grading.sharpness);
      gl.uniform1f(this.uComposite.uContrast, grading.contrast);
      gl.uniform1f(this.uComposite.uBrightness, grading.brightness);
      gl.uniform1f(this.uComposite.uSaturation, grading.saturation);
      gl.uniform1f(this.uComposite.uHueShiftDeg, grading.hueShiftDeg);
      gl.uniform1f(this.uComposite.uIconReadabilityDim, grading.iconReadabilityDim);
      gl.uniform1f(this.uComposite.uPreserveOriginal, grading.preserveOriginal);

      gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.needsRender = false;
    }

    start() {
      if (this.running) return;
      this.running = true;
      const now = performance.now();
      this.lastTickMs = now;
      this.lastRenderMs = now;
      this.frameAccumulatorMs = 0;
      this.fpsWindowStart = now;
      this.fpsFrameCount = 0;

      const loop = (ts) => {
        if (!this.running) return;
        this.rafId = requestAnimationFrame(loop);
        if (document.hidden) return;

        const rawDtMs = Math.max(0, ts - this.lastTickMs);
        const dtMs = Math.min(rawDtMs, 100);
        this.lastTickMs = ts;

        const isFrozen = !this.controller.deterministicMode && this.controller.state.globalSpeed <= 0;
        if (isFrozen && !this.needsRender) {
          this.frameAccumulatorMs = 0;
          return;
        }

        const fpsStr = this.controller.state.fpsLimit;
        let renderDtSec = dtMs * 0.001;
        if (fpsStr !== "Unlimited" && !this.needsRender) {
          const targetFps = parseFloat(fpsStr) || 60;
          const targetFrameMs = 1000 / targetFps;
          this.frameAccumulatorMs += dtMs;
          if (this.frameAccumulatorMs < targetFrameMs) {
            return;
          }
          this.frameAccumulatorMs %= targetFrameMs;
          renderDtSec = Math.min(Math.max(0, ts - this.lastRenderMs), 100) * 0.001;
        } else {
          this.frameAccumulatorMs = 0;
        }
        this.lastRenderMs = ts;

        this.controller.advance(renderDtSec);
        this.renderFrame();

        this.fpsFrameCount++;
        const winMs = ts - this.fpsWindowStart;
        if (winMs >= 500) {
          this.currentFps = (this.fpsFrameCount * 1000) / winMs;
          this.fpsWindowStart = ts;
          this.fpsFrameCount = 0;
        }
      };

      this.rafId = requestAnimationFrame(loop);
    }

    stop() {
      this.running = false;
      if (this.rafId) {
        cancelAnimationFrame(this.rafId);
        this.rafId = 0;
      }
    }

    handleVisibility() {
      if (!document.hidden) {
        const now = performance.now();
        this.lastTickMs = now;
        this.lastRenderMs = now;
        this.frameAccumulatorMs = 0;
      }
    }

    getDiagnostics() {
      const dbg = this.gl.getExtension("WEBGL_debug_renderer_info");
      const allLoaded = Boolean(
        this.plateLoaded &&
        this.ribbonFlowLoaded &&
        this.ribbonPigmentLoaded &&
        this.impastoBrushLoaded &&
        this.archPolarLoaded &&
        this.glyphAtlasLoaded &&
        this.horizonBeamLoaded &&
        this.lowerFanLoaded &&
        this.innerOrbitLoaded
      );
      return {
        width: this.width,
        height: this.height,
        fps: Number(this.currentFps.toFixed(2)),
        hasFloatFbo: this.hasFloatFbo,
        useFloatFbo: this.useFloatFbo,
        plateLoaded: this.plateLoaded,
        ribbonFlowLoaded: this.ribbonFlowLoaded,
        ribbonPigmentLoaded: this.ribbonPigmentLoaded,
        impastoBrushLoaded: this.impastoBrushLoaded,
        archPolarLoaded: this.archPolarLoaded,
        glyphAtlasLoaded: this.glyphAtlasLoaded,
        horizonBeamLoaded: this.horizonBeamLoaded,
        lowerFanLoaded: this.lowerFanLoaded,
        innerOrbitLoaded: this.innerOrbitLoaded,
        allTexturesLoaded: allLoaded,
        gpuRenderer: dbg ? this.gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : "masked"
      };
    }
  }

  ns.SilverPalaceRenderer = SilverPalaceRenderer;
})(window.SilverPalace = window.SilverPalace || {});
