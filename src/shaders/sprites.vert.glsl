#version 300 es
precision highp float;

layout(location = 0) in vec2 aQuadPos;
layout(location = 1) in vec4 aInst0; // kind, paramA, paramB, sizeNormH
layout(location = 2) in vec4 aInst1; // atlas UV bounds [u0, v0, u1, v1]
layout(location = 3) in vec4 aInst2; // orientMode, baseSpot, brightness, phaseOrPeriod

uniform vec2 uResolution;
uniform float uOrbitTime;
uniform float uPulseTime;
uniform float uAnchorTime;
uniform float uCyclePeriodSec;
uniform vec2 uOuterRingCenter;
uniform float uOuterOmegaRad;

out vec2 vAtlasUv;
out vec2 vLocalPos;
out float vKind;
out float vGain;
out vec4 vAtlasBounds;
out float vExtra;
out float vAlphaMul;

const float TAU = 6.28318530718;

void main() {
    float aspect = uResolution.x / max(1.0, uResolution.y);
    float kind = aInst0.x;
    float szH = aInst0.w;

    vec2 posImg = vec2(0.5);
    float gain = 1.0;
    float alphaMul = 1.0;

    if (kind < 0.5) {
        // Outer orbital ring glyph synced to 8.033s seamless dual-phase orbital cycle
        float cyc = max(1.0, uCyclePeriodSec);
        float p0 = fract((uOrbitTime - uAnchorTime) / cyc + 0.5);
        float tri0 = 1.0 - abs(2.0 * p0 - 1.0);
        float w0 = smoothstep(0.16, 0.36, tri0);
        float isP1 = step(0.5, aInst2.x);
        float wSlot = mix(w0, 1.0 - w0, isP1);

        if (wSlot <= 0.001) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            vAtlasUv = vec2(0.0);
            vLocalPos = vec2(0.0);
            vKind = kind;
            vGain = 0.0;
            vAtlasBounds = aInst1;
            vExtra = 0.0;
            vAlphaMul = 0.0;
            return;
        }

        float pSlot = mix(p0, fract(p0 + 0.5), isP1);
        float dtSlot = (pSlot - 0.5) * cyc;
        float dTheta = uOuterOmegaRad * dtSlot;
        float ang = aInst0.y + dTheta;
        float rH = aInst0.z;

        vec2 centerImg = uOuterRingCenter + vec2(cos(ang) * rH / aspect, sin(ang) * rH);
        float c = cos(dTheta);
        float s = sin(dTheta);
        vec2 rotLocal = vec2(aQuadPos.x * c - aQuadPos.y * s, aQuadPos.x * s + aQuadPos.y * c);
        posImg = centerImg + vec2(rotLocal.x * szH / aspect, rotLocal.y * szH);

        // Right-arc spotlight ratio matching extract_v3_assets.py (exact 1.0 at t = uAnchorTime)
        float dRightDeg = abs(mod(degrees(ang) - 26.0 + 180.0, 360.0) - 180.0);
        float curSpot = clamp(0.32 + 0.85 * exp(-pow(dRightDeg / 48.0, 2.0)), 0.25, 1.25);
        float spotGain = clamp(curSpot / max(0.20, aInst2.y), 0.35, 2.20);

        float waveNow = 1.0 + 0.19 * cos(TAU * (uPulseTime - 4.267) / cyc);
        float waveAnc = 1.0 + 0.19 * cos(TAU * (uAnchorTime - 4.267) / cyc);
        float beadPulse = 1.0 + 0.21 * sin(TAU * (uPulseTime - uAnchorTime) / 2.2 + aInst2.w);
        gain = spotGain * (waveNow / waveAnc) * beadPulse;
        alphaMul = wSlot;
    } else {
        // 11:20 Spiral Vortex sprite
        vec2 centerImg = aInst0.yz;
        posImg = centerImg + vec2(aQuadPos.x * szH / aspect, aQuadPos.y * szH);
        float period = max(0.5, aInst2.w);
        gain = 1.0 + 0.18 * sin(TAU * (uPulseTime - uAnchorTime) / period);
        alphaMul = 1.0;
    }

    vAtlasUv = mix(aInst1.xy, aInst1.zw, aQuadPos * 0.5 + 0.5);
    vLocalPos = aQuadPos;
    vKind = kind;
    vGain = gain;
    vAtlasBounds = aInst1;
    vExtra = aInst2.w;
    vAlphaMul = alphaMul;

    vec2 ndc = vec2(posImg.x * 2.0 - 1.0, 1.0 - posImg.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
}
