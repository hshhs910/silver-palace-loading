(function (ns) {
  "use strict";

  const MAX_SAND_PARTICLES = 28000;
  const DEFAULT_SAND_BASE = 14000;
  const FLOATS_PER_VERTEX = 12;

  function makeRng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  class ParticleSystem {
    constructor(gl, sceneData) {
      this.gl = gl;
      const innerDots = sceneData.inner_dots || [];
      this.innerCount = innerDots.length;
      this.totalVerts = this.innerCount + MAX_SAND_PARTICLES;

      const data = new Float32Array(this.totalVerts * FLOATS_PER_VERTEX);
      const deg2rad = Math.PI / 180;
      const rng = makeRng(20260725);

      // 1) Discrete Inner Orbital Dots & Diamonds (anchored at t = 1.658s)
      for (let i = 0; i < this.innerCount; i++) {
        const d = innerDots[i];
        const base = i * FLOATS_PER_VERTEX;
        const ang1658 = (d.angle_t1658_deg !== undefined) ? d.angle_t1658_deg : d.angle_t0_deg;
        data[base + 0] = 0.0;
        data[base + 1] = ang1658 * deg2rad;
        data[base + 2] = d.radius_norm_h;
        data[base + 3] = d.size_norm_h;

        data[base + 4] = d.rgb[0];
        data[base + 5] = d.rgb[1];
        data[base + 6] = d.rgb[2];
        data[base + 7] = d.brightness;

        data[base + 8] = d.shape_type || 0.0;
        data[base + 9] = rng() * Math.PI * 2;
        data[base + 10] = 0.0;
        data[base + 11] = 0.0;
      }

      // 2) Build PDF-weighted CDF over sand_density_cdf (128x72 active ribbon cells)
      const sandCells = sceneData.sand_density_cdf || [];
      const gridDims = (sceneData.v3_meta && sceneData.v3_meta.sand_grid_dims) || [128, 72];
      const cellW = 1.0 / Math.max(1, gridDims[0]);
      const cellH = 1.0 / Math.max(1, gridDims[1]);

      const cdf = new Float64Array(Math.max(1, sandCells.length));
      let totalWeight = 0;
      for (let i = 0; i < sandCells.length; i++) {
        totalWeight += Math.max(0.0, sandCells[i][2] || 0);
        cdf[i] = totalWeight;
      }
      if (totalWeight > 0) {
        for (let i = 0; i < cdf.length; i++) {
          cdf[i] /= totalWeight;
        }
      }

      const sampleCell = () => {
        if (sandCells.length === 0 || totalWeight <= 0) {
          return [0.2 + rng() * 0.6, 0.2 + rng() * 0.6];
        }
        const r = rng();
        let lo = 0;
        let hi = cdf.length - 1;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (cdf[mid] < r) {
            lo = mid + 1;
          } else {
            hi = mid;
          }
        }
        const c = sandCells[lo];
        return [
          Math.min(0.999, Math.max(0.001, c[0] + (rng() - 0.5) * cellW)),
          Math.min(0.999, Math.max(0.001, c[1] + (rng() - 0.5) * cellH))
        ];
      };

      // 3) 28,000 Fine Sand Grains (78% PDF-spawned ribbon flow sand, 12% arch/ring/fan, 10% sky)
      for (let i = 0; i < MAX_SAND_PARTICLES; i++) {
        const base = (this.innerCount + i) * FLOATS_PER_VERTEX;
        const cat = rng();
        const isAccent = rng() < 0.09 ? 1.0 : 0.0;
        const size4K = isAccent > 0.5 ? (2.7 + rng() * 1.1) : (1.1 + rng() * 1.5);

        if (cat < 0.78) {
          const [x0, y0] = sampleCell();
          data[base + 0] = 1.0;
          data[base + 1] = x0;
          data[base + 2] = y0;
          data[base + 3] = 1.2 + rng() * 1.6;

          data[base + 4] = rng();
          data[base + 5] = (isAccent > 0.5 ? 0.52 : 0.28) + rng() * 0.28;
          data[base + 6] = size4K;
          data[base + 7] = 0.78 + rng() * 0.50;
        } else if (cat < 0.90) {
          const sub = rng();
          data[base + 0] = 2.0;
          if (sub < 0.62) {
            // Outer orbital ring & lensing arch fine dust
            const inArch = rng() < 0.32;
            data[base + 1] = 1.4;
            data[base + 2] = rng() * Math.PI * 2;
            data[base + 3] = inArch ? (0.064 + rng() * 0.068) : (0.295 + rng() * 0.082);
          } else {
            // Lower radial fan fine inter-ray stardust
            data[base + 1] = 2.4;
            data[base + 2] = (8.0 + rng() * 164.0) * deg2rad;
            data[base + 3] = 0.082 + rng() * 0.170;
          }

          data[base + 4] = rng();
          data[base + 5] = (isAccent > 0.5 ? 0.36 : 0.20) + rng() * 0.22;
          data[base + 6] = isAccent > 0.5 ? (2.4 + rng() * 1.0) : (1.1 + rng() * 1.25);
          data[base + 7] = 0.75 + rng() * 0.50;
        } else {
          // 10% Ultra-fine deep cobalt upper-sky stardust
          data[base + 0] = 3.0;
          data[base + 1] = rng();
          data[base + 2] = Math.pow(rng(), 0.88) * 0.56;
          data[base + 3] = rng() * Math.PI * 2;

          data[base + 4] = rng();
          data[base + 5] = (isAccent > 0.5 ? 0.30 : 0.16) + rng() * 0.18;
          data[base + 6] = isAccent > 0.5 ? (1.8 + rng() * 0.9) : (1.0 + rng() * 1.1);
          data[base + 7] = 0.8 + rng() * 0.4;
        }

        data[base + 8] = rng();
        data[base + 9] = 1.4 + rng() * 2.8;
        data[base + 10] = isAccent;
        data[base + 11] = 0.0;
      }

      this.vao = gl.createVertexArray();
      this.vbo = gl.createBuffer();
      gl.bindVertexArray(this.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);

      const strideBytes = FLOATS_PER_VERTEX * 4;
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, strideBytes, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, strideBytes, 16);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, strideBytes, 32);
      gl.bindVertexArray(null);
    }

    drawInnerDots(gl) {
      if (this.innerCount <= 0) return;
      gl.bindVertexArray(this.vao);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArrays(gl.POINTS, 0, this.innerCount);
      gl.disable(gl.BLEND);
    }

    drawSandParticles(gl, particleDensity) {
      const d = Math.max(0.2, Math.min(2.0, particleDensity || 1.0));
      const count = Math.min(MAX_SAND_PARTICLES, Math.max(1000, Math.round(DEFAULT_SAND_BASE * d)));
      gl.bindVertexArray(this.vao);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.drawArrays(gl.POINTS, this.innerCount, count);
      gl.disable(gl.BLEND);
    }
  }

  ns.ParticleSystem = ParticleSystem;
})(window.SilverPalace = window.SilverPalace || {});
