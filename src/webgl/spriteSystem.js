(function (ns) {
  "use strict";

  const FLOATS_PER_INST = 12;

  class SpriteSystem {
    /**
     * Instanced 4K sprite renderer for the 55 outer orbital glyphs and 11:20 vortex.
     * Uses normalized top-down image coordinates and atlas UVs from sceneData.
     */
    constructor(gl, sceneData) {
      this.gl = gl;
      const outer = sceneData.outer_glyphs || [];
      const vortex = sceneData.vortex_sprite || null;
      this.instanceCount = outer.length * 2 + (vortex ? 1 : 0);

      const quadVerts = new Float32Array([
        -1.0, -1.0,
         1.0, -1.0,
        -1.0,  1.0,
         1.0,  1.0
      ]);

      const instData = new Float32Array(Math.max(1, this.instanceCount) * FLOATS_PER_INST);
      const deg2rad = Math.PI / 180;
      const tau = Math.PI * 2;

      for (let i = 0; i < outer.length; i++) {
        const g = outer[i];
        const uv = g.atlas_uv || [0, 0, 0, 0];
        const angRad = g.angle_t1658_deg * deg2rad;
        const baseSpot = g.base_spot_factor || 1.0;
        const bright = g.brightness || 1.0;
        const phase = (i * 1.6180339887) % tau;

        for (let slot = 0; slot < 2; slot++) {
          const base = (i * 2 + slot) * FLOATS_PER_INST;
          instData[base + 0] = 0.0;
          instData[base + 1] = angRad;
          instData[base + 2] = g.radius_norm_h;
          instData[base + 3] = g.size_norm_h;

          instData[base + 4] = uv[0];
          instData[base + 5] = uv[1];
          instData[base + 6] = uv[2];
          instData[base + 7] = uv[3];

          instData[base + 8] = slot;
          instData[base + 9] = baseSpot;
          instData[base + 10] = bright;
          instData[base + 11] = phase;
        }
      }

      if (vortex) {
        const base = outer.length * 2 * FLOATS_PER_INST;
        const uv = vortex.atlas_uv || [0, 0, 0, 0];
        const center = vortex.center_norm || [0.440625, 0.181944];

        instData[base + 0] = 1.0;
        instData[base + 1] = center[0];
        instData[base + 2] = center[1];
        instData[base + 3] = vortex.size_norm_h || 0.044444;

        instData[base + 4] = uv[0];
        instData[base + 5] = uv[1];
        instData[base + 6] = uv[2];
        instData[base + 7] = uv[3];

        instData[base + 8] = 0.0;
        instData[base + 9] = 1.0;
        instData[base + 10] = 1.0;
        instData[base + 11] = vortex.pulse_period_sec || 2.007843;
      }

      this.vao = gl.createVertexArray();
      this.quadVbo = gl.createBuffer();
      this.instVbo = gl.createBuffer();

      gl.bindVertexArray(this.vao);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
      gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
      gl.vertexAttribDivisor(0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.instVbo);
      gl.bufferData(gl.ARRAY_BUFFER, instData, gl.STATIC_DRAW);

      const stride = FLOATS_PER_INST * 4;
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 0);
      gl.vertexAttribDivisor(1, 1);

      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, stride, 16);
      gl.vertexAttribDivisor(2, 1);

      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 4, gl.FLOAT, false, stride, 32);
      gl.vertexAttribDivisor(3, 1);

      gl.bindVertexArray(null);
    }

    draw(gl) {
      if (this.instanceCount <= 0) return;
      gl.bindVertexArray(this.vao);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.instanceCount);
      gl.disable(gl.BLEND);
      gl.bindVertexArray(null);
    }
  }

  ns.SpriteSystem = SpriteSystem;
})(window.SilverPalace = window.SilverPalace || {});
