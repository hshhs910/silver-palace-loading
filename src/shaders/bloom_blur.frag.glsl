#version 300 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uInputTex;
uniform vec2 uTexelOffset; // (dx, 0) for H pass, (0, dy) for V pass

void main() {
    // 9-tap separable Gaussian weights (sigma ~ 2.0)
    const float w0 = 0.22702703;
    const float w1 = 0.19459459;
    const float w2 = 0.12162162;
    const float w3 = 0.05405405;
    const float w4 = 0.01621622;

    vec3 sum = texture(uInputTex, vUv).rgb * w0;
    sum += (texture(uInputTex, vUv + uTexelOffset * 1.0).rgb + texture(uInputTex, vUv - uTexelOffset * 1.0).rgb) * w1;
    sum += (texture(uInputTex, vUv + uTexelOffset * 2.0).rgb + texture(uInputTex, vUv - uTexelOffset * 2.0).rgb) * w2;
    sum += (texture(uInputTex, vUv + uTexelOffset * 3.0).rgb + texture(uInputTex, vUv - uTexelOffset * 3.0).rgb) * w3;
    sum += (texture(uInputTex, vUv + uTexelOffset * 4.0).rgb + texture(uInputTex, vUv - uTexelOffset * 4.0).rgb) * w4;

    fragColor = vec4(sum, 1.0);
}
