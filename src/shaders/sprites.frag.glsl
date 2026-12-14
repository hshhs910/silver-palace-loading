#version 300 es
precision highp float;

in vec2 vAtlasUv;
in vec2 vLocalPos;
in float vKind;
in float vGain;
in vec4 vAtlasBounds;
in float vExtra;
in float vAlphaMul;

uniform sampler2D uGlyphAtlas;
uniform float uNebulaTime;
uniform float uAnchorTime;
uniform vec3 uSkyTint;
uniform vec3 uAccentTint;
uniform float uTintStrength;

out vec4 fragColor;

const float TAU = 6.28318530718;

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

void main() {
    vec4 tex;
    if (vKind > 0.5) {
        // Dual-phase continuous azimuthal rotation inside the 11:20 vortex cell (exact 0 at uAnchorTime)
        float vCyc = 1.40;
        float tRel = uNebulaTime - uAnchorTime;
        float vp0 = fract(tRel / vCyc + 0.5);
        float vp1 = fract(vp0 + 0.5);
        float vw0 = 1.0 - abs(2.0 * vp0 - 1.0);
        float vw1 = 1.0 - vw0;

        float rLoc = length(vLocalPos);
        float swirlScale = 0.72 * smoothstep(0.18, 0.65, rLoc) * exp(-rLoc * rLoc * 0.65);
        float a0 = -(vp0 - 0.5) * vCyc * swirlScale;
        float a1 = -(vp1 - 0.5) * vCyc * swirlScale;

        float c0 = cos(a0);
        float s0 = sin(a0);
        float c1 = cos(a1);
        float s1 = sin(a1);
        vec2 p0 = vec2(vLocalPos.x * c0 - vLocalPos.y * s0, vLocalPos.x * s0 + vLocalPos.y * c0);
        vec2 p1 = vec2(vLocalPos.x * c1 - vLocalPos.y * s1, vLocalPos.x * s1 + vLocalPos.y * c1);

        vec2 uv0 = clamp(mix(vAtlasBounds.xy, vAtlasBounds.zw, p0 * 0.5 + 0.5), vAtlasBounds.xy, vAtlasBounds.zw);
        vec2 uv1 = clamp(mix(vAtlasBounds.xy, vAtlasBounds.zw, p1 * 0.5 + 0.5), vAtlasBounds.xy, vAtlasBounds.zw);
        vec4 t0 = texture(uGlyphAtlas, uv0);
        vec4 t1 = texture(uGlyphAtlas, uv1);
        float aMix = t0.a * vw0 + t1.a * vw1;
        vec3 rgbMix = (t0.rgb * t0.a * vw0 + t1.rgb * t1.a * vw1) / max(0.001, aMix);
        tex = vec4(rgbMix, aMix);
    } else {
        tex = texture(uGlyphAtlas, vAtlasUv);
    }

    if (tex.a <= 0.004) discard;

    vec3 linCol = pow(max(tex.rgb, vec3(0.0)), vec3(2.2)) * vGain;
    linCol = harmonizeColor(linCol, 0.88);
    fragColor = vec4(max(linCol, vec3(0.0)), tex.a * vAlphaMul);
}
