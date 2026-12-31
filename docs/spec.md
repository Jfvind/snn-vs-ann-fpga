# Interface and fixed-point spec

The contract between `sw/` and `hw/`. All parameters live in
[`config/network.json`](../config/network.json): `common` (shared, identical
for both networks), `ann`, `snn`, and `export` (written by the export script).

## Overview

```mermaid
flowchart LR
    cfg[("config/network.json")]
    subgraph sw ["sw/ (Python)"]
        train["Train + quantize<br/>ANN / SNN"] --> export["Export"]
        golden["Golden models"]
    end
    subgraph hw ["hw/ + fpga/"]
        rtl["Chisel RTL"] --> bit["Bitstream"]
    end
    host["host/"]

    cfg --> train
    cfg --> rtl
    export -- "weights/*.hex" --> rtl
    export -- "scales, threshold" --> cfg
    golden -- "test vectors" --> rtl
    host -- "UART: image or events" --> bit
    bit -- "UART: class, cycles" --> host
```

## Topology and number formats (`common`)

| | Value |
|---|---|
| Layers | 784-128-10 (fallback 256-64-10 on 16x16) |
| Bias | none |
| Weights | int8, symmetric per-layer scale `s_w`, range [-127, 127] |
| Input pixels, ANN activations | uint8 |
| Spikes | 1 bit |
| Output | argmax, ties go to the lowest index |

**Derived widths** (Chisel computes these from the config):

| | Formula | Layer 1 | Layer 2 |
|---|---|---|---|
| ANN accumulator | `W_W + W_A + ceil(log2(N_in))` | 26 | 23 |
| SNN membrane | `W_W + ceil(log2(N_in)) + 1` | 19 | 16 |

## ANN

```mermaid
flowchart LR
    x["uint8 in"] --> mac["MAC<br/>int8 x uint8"] --> acc["acc"] --> rq["(acc x M) >> S<br/>clamp 0..255"] --> y["uint8 out"]
```

`M` and `S` are per-layer integers from the export. The clamp is the ReLU.
The last layer skips requantization: argmax runs on `acc`.

## SNN

One neuron, one time step:

```mermaid
flowchart LR
    leak["Leak<br/>V -= V >> k"] --> int["Integrate<br/>V += w per input spike"] --> cmp{"V >= threshold?"}
    cmp -- yes --> fire["Spike out<br/>reset V"]
    cmp -- no --> next["Next step"]
    fire --> next
```

| Parameter | Key | Default |
|---|---|---|
| Time steps (max 64) | `snn.timesteps` | 25 |
| Leak shift `k` | `snn.leak_shift` | 3 (beta = 0.875) |
| Reset | `snn.reset` | `subtract` (or `zero`) |
| Threshold | `export.snn.threshold` | `round(1.0 / s_w)` |
| Encoding | `snn.encoding` | `rate_lfsr` |
| LFSR seed | `snn.lfsr_seed` | `0xACE1` |

- **MNIST encoding:** done on-chip. Pixel `p` spikes when `p > lfsr[7:0]`
  (compared before stepping). The 16-bit right-shifting Fibonacci LFSR
  (taps 16, 14, 13, 11: `fb = state[0] ^ state[2] ^ state[3] ^ state[5]`,
  `next = {fb, state[15:1]}`) resets to `lfsr_seed` at the start of each
  inference and advances once per pixel per step. The golden model uses the
  same LFSR, so results are bit-exact.
- **N-MNIST:** center-cropped to 28x28, polarities merged, binned into
  `timesteps` bins in Python, and sent as events.
- **Classification:** output spike count over all steps, then argmax.
- **Fair comparison:** `common` is always shared. The SNN is retrained for
  each time-step setting, and every setting is compared with the same ANN.

## Weight files

Hex, one weight per line, two's complement (`-3` → `fd`). The file is
`weights/<net>_l<layer>_b<bank>.hex`. With `P = common.num_pe` banks, neuron
`o` goes in bank `o mod P` at address `(o div P) * N_in + i`. With `P = 1`
this is plain row-major `[o][i]`.

## UART protocol

115200 baud, 8N1, little-endian.

```mermaid
sequenceDiagram
    participant H as Host
    participant F as FPGA
    H->>F: 0x01 + 784 pixel bytes (image)
    Note over H,F: or 0x02 + u16 count + count x u16 event (SNN only)
    F->>H: status (1) + class (1) + cycles (4) + activity (4)
```

| Field | Meaning |
|---|---|
| `event` (u16) | `[15:10]` time step, `[9:0]` input address, sorted by time step |
| `status` | `0x00` OK, `0xEE` error |
| `cycles` | compute cycles only; UART time excluded |
| `activity` | MACs (ANN) or synaptic events (SNN) |

`0x7F` is a ping and is answered with `0x7F`.