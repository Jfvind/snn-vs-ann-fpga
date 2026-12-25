# Phase 1 Design & Alignment Assumptions

Recorded assumptions for the software pipeline (`sw/`), golden models, and RTL test vectors, aligned with [`docs/spec.md`](spec.md) and [`config/network.json`](../config/network.json).

1. **N-MNIST Preprocessing (#6)**
   - **Spatial crop:** Center-crop from `34x34` to `28x28` using `x, y in [3, 30]` (inclusive, 0-indexed).
   - **Polarity & binning:** Merge `ON` and `OFF` polarities and use **binary OR** per `(timestep, pixel)` bin (at most one spike per pixel per time step). Events are sorted by time step and packed as `u16`: `(t << 10) | addr`, where `addr = y * 28 + x`.
   - **ANN evaluation:** N-MNIST is evaluated on the SNN (event-driven); if ANN comparison on N-MNIST is needed later, frame-integrated `uint8` images can be added without changing the SNN pipeline.

2. **LFSR Rate Encoding (#6, #10)**
   - **Topology:** 16-bit right-shift Fibonacci LFSR with polynomial `x^16 + x^14 + x^13 + x^11 + 1` (taps at 1-based bit positions `16, 14, 13, 11`; 0-based XOR of bits `0, 2, 3, 5` shifted into bit `15`).
   - **Initialization:** Resets to `snn.lfsr_seed` (`0xACE1` = `44257`) at the start of every image, advancing once per pixel per time step.
   - **Spike rule:** Pixel `p` spikes (`1`) when `p > (lfsr & 0xFF)`.

3. **SNN Membrane Leak & Arithmetic (#8, #10)**
   - **Leak:** Standard arithmetic right shift `V -= V >> k` (flooring toward `-infinity`, matching both Python `int >> k` and Chisel `SInt >> k`), with no extra zero-clamping on negative membranes.
   - **Headroom:** Membrane bit-width `W_W + ceil(log2(N_in)) + 1` (`19` bits for Layer 1, `16` bits for Layer 2) prevents overflow without clamping.

4. **RTL Test Vectors (#11)**
   - **Committed CI vectors:** A few tiny synthetic cases (`16-8-4` config) saved in `hw/src/test/resources/vectors/` so CI runs without datasets.
   - **Full-size vectors:** Generated `784-128-10` vectors saved under `sw/data/vectors/` (git-ignored via `sw/data/`).
