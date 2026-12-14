#version 300 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSceneTex;
uniform sampler2D uBloomQuarterTex;
uniform sampler2D uBloomEighthTex;
uniform vec2 uTexelSize;

uniform float uBloomIntensity;
uniform float uSharpness;
uniform float uContrast;
uniform float uBrightness;
uniform float uSaturation;
uniform float uHueShiftDeg;
uniform float uIconReadabilityDim;
uniform float uPreserveOriginal;

vec3 acesFilmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 shiftHue(vec3 col, float angleRad) {
    const vec3 k = vec3(0.57735027);
    float cosA = cos(angleRad);
    return col * cosA + cross(k, col) * sin(angleRad) + k * dot(k, col) * (1.0 - cosA);
}

void main() {
    vec3 hdr = texture(uSceneTex, vUv).rgb;

    // 4-neighbor unsharp micro-contrast in linear HDR space
    if (uSharpness > 0.001) {
        vec3 n = texture(uSceneTex, vUv + vec2(0.0, uTexelSize.y)).rgb;
        vec3 s = texture(uSceneTex, vUv - vec2(0.0, uTexelSize.y)).rgb;
        vec3 e = texture(uSceneTex, vUv + vec2(uTexelSize.x, 0.0)).rgb;
        vec3 w = texture(uSceneTex, vUv - vec2(uTexelSize.x, 0.0)).rgb;
        vec3 blur4 = 0.25 * (n + s + e + w);
        vec3 detail = clamp(hdr - blur4, vec3(-0.22), vec3(0.22));
        hdr = max(vec3(0.0), hdr + detail * (uSharpness * 0.22));
    }

    vec3 bloom = 0.62 * texture(uBloomQuarterTex, vUv).rgb + 0.45 * texture(uBloomEighthTex, vUv).rgb;
    hdr += bloom * (uBloomIntensity * 0.18);

    // Highlight-only soft rolloff keeps calibrated [0..0.95] mosaic/sky tones linear on Original preset
    vec3 acesCol = acesFilmic(hdr * 1.06);
    vec3 softHdr = hdr / (1.0 + max(vec3(0.0), hdr - 0.95) * 0.35);
    vec3 toneCol = mix(acesCol, clamp(softHdr, 0.0, 1.0), clamp(uPreserveOriginal, 0.0, 1.0));

    // Linear -> sRGB display space
    vec3 srgb = pow(max(toneCol, vec3(0.0)), vec3(1.0 / 2.2));

    // Brightness, toe-safe contrast, saturation, global hue shift
    srgb *= uBrightness;
    if (abs(uContrast - 1.0) > 0.001) {
        if (uContrast > 1.0) {
            vec3 sCurve = srgb * srgb * (3.0 - 2.0 * srgb);
            srgb = mix(srgb, sCurve, clamp((uContrast - 1.0) * 0.95, 0.0, 1.0));
        } else {
            srgb = (srgb - 0.5) * uContrast + 0.5;
        }
    }
    if (abs(uSaturation - 1.0) > 0.001) {
        float lum = dot(srgb, vec3(0.2126, 0.7152, 0.0722));
        srgb = mix(vec3(lum), srgb, uSaturation);
    }
    if (abs(uHueShiftDeg) > 0.05) {
        srgb = shiftHue(srgb, radians(uHueShiftDeg));
    }

    if (uIconReadabilityDim > 0.001) {
        srgb *= (1.0 - uIconReadabilityDim);
    }

    fragColor = vec4(clamp(srgb, 0.0, 1.0), 1.0);
}
