"""Screen nonuniform vertical phase centers with a WebGPU compute shader."""

import json

import numpy as np
import wgpu
from wgpu.utils import preconfigure_default_device
from wgpu.utils.compute import compute_with_buffers

SHADER = """
@group(0) @binding(0) var<storage, read> pos: array<f32>;
@group(0) @binding(1) var<storage, read_write> power: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let du = f32(1u + i % 512u) / 512.0;
    var a = vec2<f32>(0.0);
    for (var j = 0u; j < ROWS; j++) {
        let phase = 6.2831853 * du * pos[i / 512u * ROWS + j] * 455.0 / 1500.0;
        a += vec2<f32>(cos(phase), sin(phase));
    }
    power[i] = dot(a,a) / f32(ROWS * ROWS);
}
"""


def main():
    adapter = next(
        a
        for a in wgpu.gpu.enumerate_adapters_sync()
        if a.info["adapter_type"] == "DiscreteGPU"
    )
    print(adapter.info)
    preconfigure_default_device("sonar", adapter=adapter)
    rng = np.random.default_rng(17)
    best = {}
    for rows in (4, 6):
        # 1.5 mm minimum spacing, 0.25 mm manufacturing grid.
        gaps = rng.integers(6, 41, (8192, rows - 1))
        z = np.pad(gaps.cumsum(1), ((0, 0), (1, 0))).astype("f") / 4
        size = len(z) * 512
        result = compute_with_buffers(
            {0: z}, {1: (size, "f")}, SHADER.replace("ROWS", f"{rows}u"), n=size // 128
        )
        p = np.frombuffer(result[1], "f").reshape(-1, 512)
        ref = (
            abs(
                np.exp(
                    2j * np.pi * 455 / 1500 * z[:16, :, None] * np.arange(1, 513) / 512
                ).mean(1)
            )
            ** 2
        )
        np.testing.assert_allclose(p[:16], ref, atol=2e-5)
        # Rank the widest RMS apertures under three off-axis power limits.
        peak = p[:, 63:].max(1)
        for cap in (0.4, 0.6, 0.8):
            ok = np.flatnonzero(peak <= cap)
            if len(ok):
                i = ok[z[ok].std(1).argmax()]
                best[f"{rows}-{cap}"] = z[i].tolist()
                print(rows, cap, z[i], peak[i])
    with open("arrays.json", "w") as f:
        json.dump(best, f, indent=2)


if __name__ == "__main__":
    main()
