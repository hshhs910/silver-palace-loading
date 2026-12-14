#version 300 es
precision highp float;

in vec4 vColor;
in float vShape;
in float vSoftness;

uniform vec3 uSkyTint;
uniform vec3 uAccentTint;
uniform float uTintStrength;

out vec4 fragColor;

vec3 tintWithLum(vec3 baseCol, vec3 targetTint, float amount) {
    float lum = dot(baseCol, vec3(0.2126, 0.7152, 0.0722));
    float tLum = dot(targetTint, vec3(0.2126, 0.7152, 0.0722));
    vec3 chroma = clamp(targetTint / max(0.04, tLum), vec3(0.18), vec3(2.4));
    return mix(baseCol, lum * chroma, clamp(amount, 0.0, 0.90));
}

void main() {
    if (vColor.a <= 0.003) discard;

    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float d = 0.0;
    float mask = 0.0;

    if (vShape > 3.5) {
        d = (abs(q.x) + abs(q.y)) * 0.72;
        mask = 1.0 - smoothstep(0.66, 0.96, d);
        float border = smoothstep(0.32, 0.45, d) * mask;
        mask = mask * 0.74 + border * 0.26;
    } else if (vShape > 1.5) {
        d = length(q);
        mask = smoothstep(0.38, 0.56, d) * (1.0 - smoothstep(0.76, 0.96, d));
    } else if (vShape > -0.5) {
        d = length(q);
        mask = 1.0 - smoothstep(0.62, 0.95, d);
    } else {
        d = length(q);
        if (d > 1.0) discard;
        mask = 1.0 - smoothstep(1.0 - vSoftness, 1.0, d);
        mask = mask * (0.82 + 0.22 * (1.0 - d * d));
    }

    if (mask <= 0.003) discard;

    vec3 col = vColor.rgb;
    if (uTintStrength > 0.001) {
        vec3 target = mix(uSkyTint, uAccentTint, 0.85);
        col = tintWithLum(col, target, uTintStrength * 0.74);
    }

    fragColor = vec4(col, vColor.a * mask);
}
