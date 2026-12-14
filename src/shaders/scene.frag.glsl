#version 300 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uStaticPlate;   // 3840 x 2160 RGB
uniform sampler2D uRibbonFlow;    // 1920 x 1080 RGBA: RG=vel, B=density
uniform sampler2D uRibbonPigment; // 3840 x 2160 RGB
uniform sampler2D uImpastoBrush;  // 1024 x 1024 RGB tileable brushstrokes

uniform vec2 uResolution;
uniform float uNebulaTime;
uniform float uPulseTime;
uniform float uAnchorTime;

uniform float uVMaxUvPerSec;
uniform float uFlowCycleSec;
uniform float uFlowSpeedMul;
uniform float uImpastoStrength;

uniform float uParticleDensity;
uniform vec3 uSkyTint;
uniform vec3 uAccentTint;
uniform float uTintStrength;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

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

vec2 sampleVelUv(vec2 uv) {
    vec2 rg = texture(uRibbonFlow, clamp(uv, vec2(0.001), vec2(0.999))).rg;
    return (rg * 2.0 - 1.0) * uVMaxUvPerSec;
}

vec2 advectRK2(vec2 uv, vec2 vel0, float dt) {
    float h = dt * 0.5;
    vec2 vMid1 = sampleVelUv(uv - vel0 * (0.25 * dt));
    vec2 pMid = uv - vMid1 * h;
    vec2 v0_2 = sampleVelUv(pMid);
    vec2 vMid2 = sampleVelUv(pMid - v0_2 * (0.25 * dt));
    return clamp(pMid - vMid2 * h, vec2(0.001), vec2(0.999));
}

vec3 sampleImpasto2Basis(vec2 uvImg, float aspect, float wUpRight) {
    vec2 posH = vec2(uvImg.x * aspect, uvImg.y) * 2.109375;

    // Basis A: +28 deg (down-right UL/LL ribbons)
    const float cA = 0.88294759;
    const float sA = 0.46947156;
    vec2 uvA = vec2(posH.x * cA + posH.y * sA, -posH.x * sA + posH.y * cA);

    // Basis B: -38 deg (up-right S-river/UR ribbons)
    const float cB = 0.78801075;
    const float sB = -0.61566148;
    vec2 uvB = vec2(posH.x * cB + posH.y * sB, -posH.x * sB + posH.y * cB);

    vec3 bA = texture(uImpastoBrush, uvA).rgb;
    vec3 bB = texture(uImpastoBrush, uvB).rgb;
    return mix(bA, bB, wUpRight);
}

void main() {
    float aspect = uResolution.x / max(1.0, uResolution.y);
    float pxH = 1.0 / max(1.0, uResolution.y);

    // Uniform top-down image coordinates (UNPACK_FLIP_Y_WEBGL = false on all 6 textures)
    vec2 p = vec2(vUv.x, 1.0 - vUv.y);
    vec2 pH = vec2(p.x * aspect, p.y);

    // =========================================================================
    // LAYER 1 & 2: Clean 4K Static Plate (Night Sky + Gustav Klimt Mosaic)
    // =========================================================================
    vec3 plateLin = srgbToLin(texture(uStaticPlate, p).rgb);
    if (uTintStrength > 0.001) {
        float lum = dot(plateLin, vec3(0.2126, 0.7152, 0.0722));
        float goldMask = clamp((plateLin.r - plateLin.b) * 3.4 + (plateLin.g - plateLin.b) * 1.2, 0.0, 1.0)
                       * smoothstep(0.02, 0.15, lum);
        float coolMask = (1.0 - goldMask) * (1.0 - smoothstep(0.32, 0.75, lum) * 0.55);
        plateLin = tintWithLum(plateLin, uSkyTint, uTintStrength * coolMask * 0.70);
        plateLin = tintWithLum(plateLin, uAccentTint, uTintStrength * goldMask * 0.82);
    }
    vec3 col = plateLin;

    // Subtle upper-sky twinkling pinhead stars
    if (p.y < 0.56) {
        float skyFade = smoothstep(0.56, 0.25, p.y);
        float starSum = 0.0;
        for (int layer = 0; layer < 2; layer++) {
            float sc = (layer == 0) ? 120.0 : 240.0;
            vec2 grid = pH * sc;
            vec2 cid = floor(grid);
            vec2 f = fract(grid) - 0.5;
            vec2 rnd = hash22(cid + float(layer) * 53.0);
            float threshold = 1.0 - clamp(0.036 * uParticleDensity, 0.006, 0.11);
            if (rnd.x > threshold) {
                vec2 starPos = (rnd - 0.5) * 0.56;
                float d = length(f - starPos);
                float tw = 0.45 + 0.55 * sin(uPulseTime * (1.5 + rnd.y * 2.4) + rnd.x * 41.0);
                float sz = (layer == 0) ? 0.062 : 0.044;
                starSum += smoothstep(sz, 0.006, d) * tw * (0.4 + 0.6 * rnd.y);
            }
        }
        vec3 starCol = harmonizeColor(srgbToLin(vec3(0.84, 0.88, 0.99)), 0.60);
        col += starCol * starSum * skyFade * 0.26;
    }

    // =========================================================================
    // LAYER 3: Dual-Phase RK2 Flow-Mapped Impasto Oil Ribbons
    // =========================================================================
    vec4 flow = texture(uRibbonFlow, p);
    float ribB = flow.b;
    if (ribB > 0.008) {
        vec2 velUv = (flow.rg * 2.0 - 1.0) * uVMaxUvPerSec;
        float cyc = max(0.35, uFlowCycleSec);
        float tRel = uNebulaTime - uAnchorTime;

        float ph0 = fract(tRel / cyc + 0.5);
        float ph1 = fract(ph0 + 0.5);
        float w0 = 1.0 - abs(2.0 * ph0 - 1.0);
        float w1 = 1.0 - w0;

        float dt0 = (ph0 - 0.5) * cyc * uFlowSpeedMul;
        float dt1 = (ph1 - 0.5) * cyc * uFlowSpeedMul;

        vec2 p0 = advectRK2(p, velUv, dt0);
        vec2 p1 = advectRK2(p, velUv, dt1);

        vec3 pig0Srgb = texture(uRibbonPigment, p0).rgb;
        vec3 pig1Srgb = texture(uRibbonPigment, p1).rgb;

        // Un-mix deep_sky pre-blended in ribbon_pigment_4k over lower mosaic (p.y > 0.54)
        float yFade = smoothstep(0.54, 0.70, p.y);
        float wComp = smoothstep(0.02, 0.28, ribB);
        if (yFade > 0.01 && wComp > 0.16) {
            vec3 deepSky = vec3(4.0, 9.0, 40.0) / 255.0;
            vec3 unmix0 = clamp((pig0Srgb - deepSky * (1.0 - wComp)) / wComp, 0.0, 1.0);
            vec3 unmix1 = clamp((pig1Srgb - deepSky * (1.0 - wComp)) / wComp, 0.0, 1.0);
            pig0Srgb = mix(pig0Srgb, unmix0, yFade);
            pig1Srgb = mix(pig1Srgb, unmix1, yFade);
        }

        vec3 pig0 = srgbToLin(pig0Srgb);
        vec3 pig1 = srgbToLin(pig1Srgb);
        vec3 ribLin = pig0 * w0 + pig1 * w1;

        // Zero-shear 2-basis impasto dry-brush modulation & crossfade variance preservation
        vec2 tangH = normalize(vec2(velUv.x * aspect, velUv.y) + vec2(1e-5, 0.0));
        float slopeDir = (tangH.x >= 0.0) ? tangH.y : -tangH.y;
        float wUpRight = smoothstep(-0.30, 0.30, -slopeDir);

        vec3 imp0 = sampleImpasto2Basis(p0, aspect, wUpRight);
        vec3 imp1 = sampleImpasto2Basis(p1, aspect, wUpRight);
        vec3 impMix = imp0 * w0 + imp1 * w1;

        float ridge = (impMix.r - 0.5) * 2.0;
        float clump = (impMix.g - 0.46) * 2.0;
        float crossBoost = 4.0 * w0 * w1;
        float modStrength = (0.04 + 0.22 * crossBoost) * uImpastoStrength;
        ribLin *= max(0.25, 1.0 + (ridge * 0.75 + clump * 0.35) * modStrength);

        vec3 sparkleCol = harmonizeColor(srgbToLin(vec3(0.98, 0.93, 0.78)), 0.92);
        ribLin += sparkleCol * max(0.0, impMix.b - 0.48) * (0.04 + 0.16 * crossBoost) * uImpastoStrength;

        // Measured 2.008s (left) / 4.016s (right) wave normalized to 1.0 at uAnchorTime
        float isRight = smoothstep(0.45, 0.55, p.x);
        float wPer = mix(2.007843, 4.015686, isRight);
        float streamCoord = p.x * aspect * 0.8 + p.y * 0.6;
        float wNow = 1.0 + 0.07 * sin(TAU * uPulseTime / wPer - streamCoord * 9.0);
        float wAnc = 1.0 + 0.07 * sin(TAU * uAnchorTime / wPer - streamCoord * 9.0);
        ribLin *= clamp(wNow / max(0.5, wAnc), 0.84, 1.18);
        ribLin = harmonizeColor(ribLin, 0.65);

        float ribAlpha = mix(smoothstep(0.02, 0.26, ribB), smoothstep(0.08, 0.30, ribB), yFade);
        col = mix(col, ribLin, ribAlpha);
    }

    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
