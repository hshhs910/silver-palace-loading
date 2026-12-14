#version 300 es
precision highp float;

layout(location = 0) in vec4 aAttr0; // kind (0=innerDot, 1=flowSand, 2=coreDust, 3=skyDust), pA, pB, pC
layout(location = 1) in vec4 aAttr1; // kind0: r,g,b,bright | kind>=1: tintBias, alphaBase, size4K, speedScale
layout(location = 2) in vec4 aAttr2; // kind0: shapeType, phase, 0, 0 | kind>=1: twPhase, twFreq, isAccent, extra

uniform sampler2D uRibbonFlow;    // 1920 x 1080 RGBA: RG=vel, B=density
uniform sampler2D uRibbonPigment; // 3840 x 2160 RGB
uniform vec2 uResolution;
uniform float uOrbitTime;
uniform float uNebulaTime;
uniform float uPulseTime;
uniform float uAnchorTime;
uniform float uVMaxUvPerSec;

uniform vec2 uBhCenter;
uniform float uBhCoreR;
uniform float uInnerOmegaRad;
uniform float uOuterOmegaRad;
uniform float uArchFlowRad;
uniform vec2 uOuterRingCenter;

out vec4 vColor;
out float vShape;
out float vSoftness;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

vec3 linearize(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec2 sampleFlowVel(vec2 uv) {
    vec2 rg = textureLod(uRibbonFlow, clamp(uv, vec2(0.001), vec2(0.999)), 0.0).rg;
    return (rg * 2.0 - 1.0) * uVMaxUvPerSec;
}

void main() {
    float aspect = uResolution.x / max(1.0, uResolution.y);
    float scaleH = uResolution.y / 2160.0;
    float kind = aAttr0.x;

    vec2 posImg = vec2(-2.0);
    float ptSize = 1.0;
    vec3 col = vec3(1.0);
    float alpha = 0.0;
    vShape = -1.0;
    vSoftness = 0.25;

    if (kind < 0.5) {
        // =====================================================================
        // 112 Discrete Inner Orbital Dots & Diamonds (anchored at uAnchorTime)
        // =====================================================================
        float ang = aAttr0.y + uInnerOmegaRad * (uOrbitTime - uAnchorTime);
        float rH = aAttr0.z;
        float szH = aAttr0.w;
        float shapeT = aAttr2.x;
        float phase = aAttr2.y;

        vec2 offH = vec2(cos(ang), sin(ang)) * rH;
        posImg = uBhCenter + vec2(offH.x / aspect, offH.y);

        float wNow = 1.0 + 0.12 * cos(uPulseTime * (TAU / 4.015686) - 1.1);
        float wAnc = 1.0 + 0.12 * cos(uAnchorTime * (TAU / 4.015686) - 1.1);
        float twNow = 1.0 + 0.10 * sin((uPulseTime - uAnchorTime) * 1.9 + phase);
        float bright = aAttr1.w * clamp(wNow / max(0.5, wAnc), 0.78, 1.28) * twNow;

        col = linearize(aAttr1.rgb) * clamp(0.95 + 0.42 * bright, 0.65, 1.48);
        ptSize = clamp(szH * 3.1 * uResolution.y, 4.0 * scaleH, 20.0 * scaleH);
        alpha = clamp(0.75 + 0.25 * bright, 0.55, 0.98);
        vShape = (shapeT > 3.5) ? 4.0 : ((shapeT > 1.5) ? 2.0 : 0.0);
        vSoftness = 0.16;

    } else if (kind < 1.5) {
        // =====================================================================
        // 78% PDF-Spawned Fine Sand Grains Advected by 3-Step RK2 Flow Field
        // =====================================================================
        vec2 p0 = aAttr0.yz;
        float lifeSec = max(0.6, aAttr0.w);
        float speedScale = aAttr1.w;

        float ph = fract((uNebulaTime - uAnchorTime) / lifeSec + aAttr2.x);
        float dtTotal = (ph - 0.5) * lifeSec * 1.28 * speedScale;
        float dtStep = dtTotal / 3.0;

        vec2 pos = p0;
        for (int s = 0; s < 3; s++) {
            vec2 v0 = sampleFlowVel(pos);
            vec2 vMid = sampleFlowVel(pos + v0 * (0.5 * dtStep));
            pos = clamp(pos + vMid * dtStep, vec2(0.001), vec2(0.999));
        }
        posImg = pos;

        vec4 flEnd = textureLod(uRibbonFlow, posImg, 0.0);
        vec3 pigCol = linearize(textureLod(uRibbonPigment, posImg, 0.0).rgb);

        float rBh = length(vec2((posImg.x - uBhCenter.x) * aspect, posImg.y - uBhCenter.y));
        float coreCull = step(uBhCoreR * 1.05, rBh);
        float lifeFade = sin(ph * PI);
        float envGate = smoothstep(0.03, 0.24, flEnd.b);
        float tw = 0.55 + 0.45 * sin((uPulseTime - uAnchorTime) * aAttr2.y + aAttr2.x * 41.0);

        vec3 sandCreamGold = linearize(mix(vec3(0.84, 0.78, 0.64), vec3(0.98, 0.94, 0.84), aAttr1.x));
        col = mix(pigCol * 1.25, sandCreamGold, 0.45);
        ptSize = max(1.15, aAttr1.z * scaleH);
        alpha = aAttr1.y * lifeFade * envGate * tw * coreCull;
        vSoftness = (aAttr2.z > 0.5) ? 0.16 : 0.24;

    } else if (kind < 2.5) {
        // =====================================================================
        // 12% Lensing Arch, Outer Ring & Lower Fan Fine Stardust
        // =====================================================================
        float subMode = aAttr0.y;
        float tw = 0.50 + 0.50 * sin((uPulseTime - uAnchorTime) * aAttr2.y + aAttr2.x * 37.0);

        if (subMode < 1.8) {
            float rH = aAttr0.w;
            float isArch = step(rH, 0.175);
            float omega = (isArch > 0.5) ? (uArchFlowRad * 0.75) : uOuterOmegaRad;
            float ang = aAttr0.z + omega * (uOrbitTime - uAnchorTime) * aAttr1.w;
            vec2 cent = (isArch > 0.5) ? uBhCenter : uOuterRingCenter;
            vec2 offH = vec2(cos(ang), sin(ang)) * rH;
            posImg = cent + vec2(offH.x / aspect, offH.y);

            float dRight = mod(ang - 0.44 + PI, TAU) - PI;
            float spot = (isArch > 0.5) ? 0.90 : (0.38 + 0.78 * exp(-(dRight * dRight) / 0.86));
            col = linearize(mix(vec3(0.76, 0.84, 0.99), vec3(0.98, 0.94, 0.84), aAttr1.x));
            ptSize = max(1.25, aAttr1.z * scaleH);
            alpha = aAttr1.y * spot * tw;
            vSoftness = 0.18;
        } else {
            float ang = aAttr0.z;
            float rH = aAttr0.w;
            vec2 offH = vec2(cos(ang), sin(ang)) * rH;
            posImg = uBhCenter + vec2(offH.x / aspect, offH.y);

            float fanTw = 0.45 + 0.55 * sin((uPulseTime - uAnchorTime) * TAU * 1.494141 + aAttr2.x * TAU);
            col = linearize(mix(vec3(0.78, 0.85, 0.99), vec3(0.98, 0.94, 0.84), aAttr1.x));
            ptSize = max(1.15, aAttr1.z * scaleH);
            alpha = aAttr1.y * fanTw * tw;
            vSoftness = 0.22;
        }

        float rBh = length(vec2((posImg.x - uBhCenter.x) * aspect, posImg.y - uBhCenter.y));
        alpha *= step(uBhCoreR * 1.05, rBh);

    } else {
        // =====================================================================
        // 10% Upper Night Sky Ultra-Fine Stardust
        // =====================================================================
        float tRel = uNebulaTime - uAnchorTime;
        float driftX = sin(tRel * 0.16 + aAttr0.w) * 0.003;
        float driftY = cos(tRel * 0.12 + aAttr0.w * 1.7) * 0.002;
        posImg = vec2(fract(aAttr0.y + driftX), clamp(aAttr0.z + driftY, 0.01, 0.58));

        float tw = 0.40 + 0.60 * sin((uPulseTime - uAnchorTime) * aAttr2.y + aAttr2.x * 53.0);
        float skyFade = smoothstep(0.58, 0.26, posImg.y);
        col = linearize(mix(vec3(0.66, 0.76, 0.98), vec3(0.97, 0.93, 0.84), aAttr1.x));
        ptSize = max(1.05, aAttr1.z * scaleH);
        alpha = aAttr1.y * tw * skyFade;
    }

    vec2 ndc = vec2(posImg.x * 2.0 - 1.0, 1.0 - posImg.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
    gl_PointSize = ptSize;
    vColor = vec4(col, clamp(alpha, 0.0, 1.0));
}
