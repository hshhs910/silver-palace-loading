#version 300 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uLensingContour; // 360 x 1 RGBA32F: [r_core, r_peak, r_mid, r_outer]
uniform sampler2D uHorizonTex;     // 128 x 2 RGBA32F
uniform sampler2D uArchPolar;      // 2048 x 384 RGB (row 0 = BH center, row 383 = r_outer+pad)
uniform sampler2D uImpastoBrush;   // 1024 x 1024 tileable impasto brush atlas
uniform sampler2D uHorizonBeam;    // 2048 x 128 RGBA painted accretion horizon filament
uniform sampler2D uLowerFan;       // 1024 x 1024 RGBA seamlessly wrapped lower fan wheel
uniform sampler2D uInnerOrbit;     // 1280 x 1280 RGBA inner pearls, hollow rings & arcs

uniform vec2 uResolution;
uniform float uOrbitTime;
uniform float uNebulaTime;
uniform float uPulseTime;
uniform float uAnchorTime;
uniform float uCyclePeriodSec;

uniform vec2 uBhCenter;
uniform float uBeamSlope;
uniform float uBeamOffsetY;
uniform float uArchFlowRad;
uniform float uInnerOmegaRad;
uniform float uFanOmegaRad;
uniform float uInnerOrbitRMaxH;
uniform float uLowerFanRMaxH;
uniform float uHorizonHalfH;
uniform float uArchOuterPadH;

uniform vec3 uSkyTint;
uniform vec3 uAccentTint;
uniform float uTintStrength;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

vec3 srgbToLin(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec3 tintWithLum(vec3 baseCol, vec3 targetTint, float amount) {
    float lum = dot(baseCol, vec3(0.2126, 0.7152, 0.0722));
    float tLum = dot(targetTint, vec3(0.2126, 0.7152, 0.0722));
    vec3 chroma = clamp(targetTint / max(0.04, tLum), vec3(0.18), vec3(2.4));
    return mix(baseCol, lum * chroma, clamp(amount, 0.0, 0.90));
}

vec3 harmonizeColor(vec3 baseLinCol, float accentBias) {
    if (uTintStrength <= 0.001) return baseLinCol;
    vec3 target = mix(uSkyTint, uAccentTint, accentBias);
    return tintWithLum(baseLinCol, target, uTintStrength * 0.74);
}

vec4 sampleContour360(float th) {
    float u = fract((th + PI) / TAU) * 360.0;
    int i0 = int(floor(u)) % 360;
    if (i0 < 0) i0 += 360;
    int i1 = (i0 + 1) % 360;
    float f = fract(u);
    vec4 c0 = texelFetch(uLensingContour, ivec2(i0, 0), 0);
    vec4 c1 = texelFetch(uLensingContour, ivec2(i1, 0), 0);
    return mix(c0, c1, f);
}

void sampleHorizon128(float px, out vec4 row0, out vec4 row1) {
    float u = clamp((px - 0.08) / 0.86, 0.0, 1.0) * 127.0;
    int i0 = clamp(int(floor(u)), 0, 127);
    int i1 = min(127, i0 + 1);
    float f = fract(u);
    vec4 a0 = texelFetch(uHorizonTex, ivec2(i0, 0), 0);
    vec4 b0 = texelFetch(uHorizonTex, ivec2(i1, 0), 0);
    vec4 a1 = texelFetch(uHorizonTex, ivec2(i0, 1), 0);
    vec4 b1 = texelFetch(uHorizonTex, ivec2(i1, 1), 0);
    row0 = mix(a0, b0, f);
    row1 = mix(a1, b1, f);
}

void main() {
    float aspect = uResolution.x / max(1.0, uResolution.y);
    float pxH = 1.0 / max(1.0, uResolution.y);

    // Uniform top-down image coordinates (+x right, +y down)
    vec2 p = vec2(vUv.x, 1.0 - vUv.y);
    vec2 dBhH = vec2((p.x - uBhCenter.x) * aspect, p.y - uBhCenter.y);
    float rBh = length(dBhH);
    float yBeamBase = uBhCenter.y + uBeamOffsetY + uBeamSlope * aspect * (p.x - uBhCenter.x);

    if (rBh > 0.305 && abs(p.y - yBeamBase) > 0.036) {
        discard;
    }

    float thBh = atan(dBhH.y, dBhH.x);
    vec4 c360 = sampleContour360(thBh);
    float rCore = c360.x;
    float rOuter = c360.w;

    vec3 outRgb = vec3(0.0);
    float outA = 0.0;

    // Shared 8.033s seamless dual-phase orbital cycle (w0 = 1.0, dt0 = 0.0 at t = uAnchorTime)
    float cycOrb = max(1.0, uCyclePeriodSec);
    float pOrb0 = fract((uOrbitTime - uAnchorTime) / cycOrb + 0.5);
    float triOrb0 = 1.0 - abs(2.0 * pOrb0 - 1.0);
    float wOrb0 = smoothstep(0.16, 0.36, triOrb0);
    float wOrb1 = 1.0 - wOrb0;
    float dtOrb0 = (pOrb0 - 0.5) * cycOrb;
    float dtOrb1 = (fract(pOrb0 + 0.5) - 0.5) * cycOrb;

    // =========================================================================
    // 3.1 Rotating 4K Inner Orbital Wheel (-5.25 deg/s synced to 8.033s cycle)
    // =========================================================================
    if (rBh >= rCore * 0.92 && rBh <= uInnerOrbitRMaxH) {
        vec3 inRgb = vec3(0.0);
        float inAlpha = 0.0;
        if (wOrb0 > 0.001) {
            float d0 = uInnerOmegaRad * dtOrb0;
            float c0 = cos(d0); float s0 = sin(d0);
            vec2 r0 = vec2(dBhH.x * c0 + dBhH.y * s0, -dBhH.x * s0 + dBhH.y * c0);
            vec2 uv0 = vec2(0.5) + r0 / (2.0 * max(0.05, uInnerOrbitRMaxH));
            vec4 tx0 = texture(uInnerOrbit, clamp(uv0, vec2(0.001), vec2(0.999)));
            inRgb += srgbToLin(tx0.rgb) * (tx0.a * wOrb0);
            inAlpha += tx0.a * wOrb0;
        }
        if (wOrb1 > 0.001) {
            float d1 = uInnerOmegaRad * dtOrb1;
            float c1 = cos(d1); float s1 = sin(d1);
            vec2 r1 = vec2(dBhH.x * c1 + dBhH.y * s1, -dBhH.x * s1 + dBhH.y * c1);
            vec2 uv1 = vec2(0.5) + r1 / (2.0 * max(0.05, uInnerOrbitRMaxH));
            vec4 tx1 = texture(uInnerOrbit, clamp(uv1, vec2(0.001), vec2(0.999)));
            inRgb += srgbToLin(tx1.rgb) * (tx1.a * wOrb1);
            inAlpha += tx1.a * wOrb1;
        }

        float wNowIn = 1.0 + 0.21 * cos(TAU * uPulseTime / 4.015686 - 1.1);
        float wAncIn = 1.0 + 0.21 * cos(TAU * uAnchorTime / 4.015686 - 1.1);
        float twIn = 1.0 + 0.08 * sin(TAU * uPulseTime / 2.007843 + thBh * 5.0 + rBh * 18.0);
        float twInAnc = 1.0 + 0.08 * sin(TAU * uAnchorTime / 2.007843 + thBh * 5.0 + rBh * 18.0);
        float waveIn = clamp((wNowIn / max(0.45, wAncIn)) * (twIn / max(0.5, twInAnc)), 0.64, 1.42);

        vec3 inLin = harmonizeColor((inRgb / max(0.001, inAlpha)) * waveIn, 0.85);
        float aIn = inAlpha
                  * smoothstep(rCore * 0.92, rCore * 1.04, rBh)
                  * (1.0 - smoothstep(uInnerOrbitRMaxH - 0.008, uInnerOrbitRMaxH, rBh));
        outRgb = outRgb * (1.0 - aIn) + inLin * aIn;
        outA = aIn + outA * (1.0 - aIn);
    }

    // =========================================================================
    // 3.2 Rotating 4K Lower Radial Fan Wheel (-9.25 deg/s synced to 8.033s cycle)
    // =========================================================================
    if (rBh >= rCore * 0.92 && rBh <= uLowerFanRMaxH && dBhH.y > -0.012) {
        vec3 fanRgb = vec3(0.0);
        float fanAlpha = 0.0;
        if (wOrb0 > 0.001) {
            float f0 = uFanOmegaRad * dtOrb0;
            float cf0 = cos(f0); float sf0 = sin(f0);
            vec2 rf0 = vec2(dBhH.x * cf0 + dBhH.y * sf0, -dBhH.x * sf0 + dBhH.y * cf0);
            vec2 uvf0 = vec2(0.5) + rf0 / (2.0 * max(0.05, uLowerFanRMaxH));
            vec4 txf0 = texture(uLowerFan, clamp(uvf0, vec2(0.001), vec2(0.999)));
            fanRgb += srgbToLin(txf0.rgb) * (txf0.a * wOrb0);
            fanAlpha += txf0.a * wOrb0;
        }
        if (wOrb1 > 0.001) {
            float f1 = uFanOmegaRad * dtOrb1;
            float cf1 = cos(f1); float sf1 = sin(f1);
            vec2 rf1 = vec2(dBhH.x * cf1 + dBhH.y * sf1, -dBhH.x * sf1 + dBhH.y * cf1);
            vec2 uvf1 = vec2(0.5) + rf1 / (2.0 * max(0.05, uLowerFanRMaxH));
            vec4 txf1 = texture(uLowerFan, clamp(uvf1, vec2(0.001), vec2(0.999)));
            fanRgb += srgbToLin(txf1.rgb) * (txf1.a * wOrb1);
            fanAlpha += txf1.a * wOrb1;
        }

        float thDeg = degrees(thBh);
        float fanAp = smoothstep(2.0, 14.0, thDeg) * (1.0 - smoothstep(166.0, 178.0, thDeg));
        float twNow = 1.0 + 0.06 * sin(uPulseTime * TAU * 1.494141 + thBh * 11.0);
        float twAnc = 1.0 + 0.06 * sin(uAnchorTime * TAU * 1.494141 + thBh * 11.0);
        float twFan = clamp(twNow / max(0.45, twAnc), 0.72, 1.32);

        vec3 fanLin = harmonizeColor((fanRgb / max(0.001, fanAlpha)) * twFan, 0.84);
        float aFan = fanAlpha
                   * fanAp
                   * smoothstep(rCore * 0.92, rCore * 1.04, rBh)
                   * (1.0 - smoothstep(uLowerFanRMaxH - 0.008, uLowerFanRMaxH, rBh));
        outRgb = outRgb * (1.0 - aFan) + fanLin * aFan;
        outA = aFan + outA * (1.0 - aFan);
    }

    // =========================================================================
    // 3.3 4K BH Core Swirls + Flared Polar Lensing Arch (Dual-Phase Flow)
    // =========================================================================
    float rLim = rOuter + uArchOuterPadH;
    if (rBh <= rLim) {
        float uPol = fract((thBh + PI) / TAU);
        float vPol = clamp(rBh / max(0.01, rLim), 0.001, 0.999);

        float onArch = smoothstep(rCore - 0.004, rCore + 0.004, rBh);
        float tArchRel = uOrbitTime - uAnchorTime;

        float archCyc = mix(1.60, 1.15, onArch);
        float ap0 = fract(tArchRel / archCyc + 0.5);
        float ap1 = fract(ap0 + 0.5);
        float aw0 = 1.0 - abs(2.0 * ap0 - 1.0);
        float aw1 = 1.0 - aw0;

        float archDir = mix(1.0, -1.0, smoothstep(-0.25, 0.25, sin(thBh)));
        float archLowerDamp = mix(1.0, 0.32, smoothstep(0.0, 0.55, sin(thBh)));
        float duPerSec = mix(0.008 / 1.60, archDir * abs(uArchFlowRad / TAU) * 1.10 * archLowerDamp, onArch);
        float du0 = (ap0 - 0.5) * archCyc * duPerSec;
        float du1 = (ap1 - 0.5) * archCyc * duPerSec;

        vec3 pol0 = srgbToLin(texture(uArchPolar, vec2(uPol - du0, vPol)).rgb);
        vec3 pol1 = srgbToLin(texture(uArchPolar, vec2(uPol - du1, vPol)).rgb);
        vec3 archLin = pol0 * aw0 + pol1 * aw1;

        float crossA = 4.0 * aw0 * aw1;
        vec3 impA0 = texture(uImpastoBrush, vec2(uPol * 6.0 - du0 * 6.0, vPol * 1.6)).rgb;
        vec3 impA1 = texture(uImpastoBrush, vec2(uPol * 6.0 - du1 * 6.0, vPol * 1.6)).rgb;
        float ridgeA = ((impA0.r * aw0 + impA1.r * aw1) - 0.5) * 2.0;
        archLin *= (1.0 + ridgeA * (0.015 + 0.14 * crossA * onArch));

        float flickNow = 1.0 + 0.11 * sin(TAU * uPulseTime / 2.007843 + cos(thBh) * 1.1);
        float flickAnc = 1.0 + 0.11 * sin(TAU * uAnchorTime / 2.007843 + cos(thBh) * 1.1);
        float flickW = (0.05 + 0.95 * onArch) * mix(1.0, 0.45, smoothstep(0.0, 0.55, sin(thBh)));
        archLin *= mix(1.0, clamp(flickNow / max(0.5, flickAnc), 0.72, 1.32), flickW);
        archLin = harmonizeColor(archLin, 0.88);

        float archA = 1.0 - smoothstep(rOuter - 0.003, rLim, rBh);
        outRgb = outRgb * (1.0 - archA) + archLin * archA;
        outA = archA + outA * (1.0 - archA);
    }

    // =========================================================================
    // 3.4 4K Painted Plasma Horizon Beam Strip (Anti-Overshoot + Anchored)
    // =========================================================================
    if (p.x > 0.080 && p.x < 0.940 && abs(p.y - yBeamBase) < uHorizonHalfH + 0.004 && rBh > rCore * 0.95) {
        vec4 h0, h1;
        sampleHorizon128(p.x, h0, h1);
        float motAmp = max(0.08, h0.w);

        float xRel = p.x - uBhCenter.x;
        float dirX = (xRel < 0.0) ? -1.0 : 1.0;
        float uBeam = (p.x - 0.08) / 0.86;
        float vBeam = 0.5 + (p.y - yBeamBase) / max(0.004, 2.0 * uHorizonHalfH);

        if (vBeam > 0.002 && vBeam < 0.998) {
            float hCyc = 1.65;
            float thRel = uNebulaTime - uAnchorTime;
            float hp0 = fract(thRel / hCyc + 0.5);
            float hp1 = fract(hp0 + 0.5);
            float hw0 = 1.0 - abs(2.0 * hp0 - 1.0);
            float hw1 = 1.0 - hw0;

            float duH0 = dirX * (hp0 - 0.5) * hCyc * 0.0075;
            float duH1 = dirX * (hp1 - 0.5) * hCyc * 0.0075;

            vec4 b0 = texture(uHorizonBeam, vec2(clamp(uBeam - duH0, 0.001, 0.999), vBeam));
            vec4 b1 = texture(uHorizonBeam, vec2(clamp(uBeam - duH1, 0.001, 0.999), vBeam));

            float bA = b0.a * hw0 + b1.a * hw1;
            if (bA > 0.002) {
                vec3 bRgb = srgbToLin(b0.rgb) * (b0.a * hw0) + srgbToLin(b1.rgb) * (b1.a * hw1);
                vec3 bCol = bRgb / max(0.002, bA);

                float crossH = 4.0 * hw0 * hw1;
                vec3 impH0 = texture(uImpastoBrush, vec2(uBeam * 6.5 - duH0 * 6.5, vBeam * 0.65)).rgb;
                vec3 impH1 = texture(uImpastoBrush, vec2(uBeam * 6.5 - duH1 * 6.5, vBeam * 0.65)).rgb;
                float ridgeH = ((impH0.r * hw0 + impH1.r * hw1) - 0.5) * 2.0;
                bCol *= (1.0 + ridgeH * (0.06 * crossH) * clamp(motAmp, 0.25, 1.0));

                float hPeriod = (xRel < 0.0) ? 2.007843 : 4.015686;
                float hAmp = (xRel < 0.0) ? 0.045 : 0.060;
                float hPhase = (xRel < 0.0) ? (p.x * 8.0) : (0.9 - p.x * 7.0);
                float pfNow = 1.0 + hAmp * sin(TAU * uPulseTime / hPeriod + hPhase);
                float pfAnc = 1.0 + hAmp * sin(TAU * uAnchorTime / hPeriod + hPhase);
                float pulseMul = clamp(pfNow / max(0.45, pfAnc), 0.62, 1.42);

                bCol = harmonizeColor(bCol * pulseMul, 0.92);
                float beamA = clamp(bA * smoothstep(rCore * 0.95, rCore * 1.04, rBh), 0.0, 1.0);
                outRgb = outRgb * (1.0 - beamA) + bCol * beamA;
                outA = beamA + outA * (1.0 - beamA);
            }
        }
    }

    fragColor = vec4(max(outRgb, vec3(0.0)), clamp(outA, 0.0, 1.0));
}
