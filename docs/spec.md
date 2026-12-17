# Interface and fixed-point spec

The contract between `sw/` (training, export, golden models) and `hw/` (RTL).
If you change something here, change `config/network.json` and tell the others.

All parameters live in **`config/network.json`**, the single source of truth.
Python reads it for training and export, and Chisel reads it at elaboration.
It has three sections:

- `common`: shared by both networks. These must be identical for a fair comparison.
- `ann`: ANN-only parameters.
- `snn`: SNN-only parameters.

## 1. Network topology (common)

| Parameter | Default | Fallback |
|---|---|---|
| Layers | 784-128-10 | 256-64-10 (16x16 input) |
| Bias | none | |
| Hidden activation | ReLU (ANN) / LIF (SNN) | |
| Output | argmax, ties go to the lowest index | |

Neither network uses biases. That keeps the datapaths simpler and identical,
and costs very little accuracy on MNIST.

## 2. Number formats (common)

| Signal | Format | Width |
|---|---|---|
| Weights | signed two's complement | `W_W` = 8 |
| Input pixels | unsigned | 8 (0–255) |
| ANN hidden activations | unsigned (after ReLU) | `W_A` = 8 |
| Spikes | 1 bit | 1 |

Weights are signed because trained weights are both positive and negative.
Activations are unsigned because ReLU outputs are never negative.

Quantization is symmetric and per layer: `w_int = round(w_float / s_w)`,
clamped to [-127, 127]. The scale `s_w` is written to the config at export.

### Accumulator and membrane widths

These are derived from the other parameters, not set by hand. Chisel computes
them from the config:

```
ANN accumulator:   W_ACC = W_W + W_A + ceil(log2(N_in))
SNN membrane:      W_MEM = W_W + ceil(log2(N_in)) + 1
```

| Layer | N_in | ANN W_ACC | SNN W_MEM |
|---|---|---|---|
| 1 | 784 | 26 | 19 |
| 2 | 128 | 23 | 16 |

The SNN membrane needs no activation-width term because spikes are 1 bit: an
incoming spike just adds a weight. The `+1` is headroom for one step above
threshold before reset.

## 3. ANN specifics

- Requantization between layers:
  `a = clamp((acc * M) >> S, 0, 255)`
  `M` (16-bit unsigned) and `S` are per-layer integers written by the export
  script. ReLU is the lower clamp.
- The output layer is not requantized: argmax runs directly on the accumulator.

## 4. SNN specifics (all parameterizable)

| Parameter | Config key | Default | Notes |
|---|---|---|---|
| Time steps | `snn.timesteps` | 25 | Main sweep parameter |
| Leak | `snn.leak_shift` | 3 | `V -= V >> k`, i.e. beta = 1 - 2^-k (k = 3: beta = 0.875) |
| Threshold | `snn.threshold` | derived | `round(1.0 / s_w)` from export |
| Reset | `snn.reset` | `"subtract"` | `"subtract"` or `"zero"` |
| Input encoding | `snn.encoding` | `"rate_lfsr"` | See below |
| LFSR seed | `snn.lfsr_seed` | `0xACE1` | 16-bit, same seed in the golden model |

- **The leak is a shift, not a multiply**, so it costs no DSPs. Training uses
  the same beta, so the float model matches what the hardware can do.
- **The threshold is derived, not free.** Training uses threshold 1.0 in float.
  After weights are scaled by `s_w`, the integer threshold is `round(1.0 / s_w)`.
- **Order within a time step, per neuron:** leak, then integrate the incoming
  spikes, then compare with the threshold, then fire and reset.
- **Input encoding (MNIST).** Each time step, pixel `p` spikes if
  `p > lfsr_value[7:0]`. A 16-bit Fibonacci LFSR (taps 16, 14, 13, 11) is
  advanced once per pixel per time step. The encoding is done on-chip, so the
  host sends the same 784-byte image to both accelerators. The golden model
  uses the same LFSR, so results are bit-exact.
- **Classification:** output spike count over all time steps, then argmax.
  Ties go to the lowest index.
- **N-MNIST:** events come from the host (see section 6). Time bins are made
  in Python, with `snn.timesteps` bins per sample. The 34x34 sensor is
  center-cropped to 28x28 and the two polarities are merged, so N-MNIST uses
  the same 784-input topology as MNIST.

### What links the two networks

The SNN parameters have no ANN equivalent. To keep the comparison fair:

- `common` (topology, weight width, quantization method, input images, test
  set) is always identical.
- The ANN is trained once. The SNN is retrained for each time-step setting.
- Results are reported at **each SNN time-step setting against the same ANN**,
  for accuracy as well as cost, so the trade-off is visible instead of hidden
  in one chosen point.

## 5. Weight files

Format: **hex text, one weight per line**, two's complement, 2 hex digits for
8-bit, e.g. `-3` -> `fd`. Both Chisel `loadMemoryFromFile` and Vivado
`$readmemh` read this directly. ONNX is a model-exchange format; it does not
initialize memories, so it is not used.

Layout for `P` processing elements (`common.num_pe`, default 1):

- One file per layer per bank: `weights/<net>_l<layer>_b<bank>.hex`,
  e.g. `ann_l1_b0.hex`.
- Output neuron `o` goes in bank `o mod P`.
- Within a bank, the order is `(o div P)`-major, then input index `i`.
  Address = `(o div P) * N_in + i`.

With `P = 1`, this is plain row-major `[o][i]` in a single file per layer.
The export script also writes the derived values (`s_w`, `M`, `S`, threshold)
back into `config/network.json` under `export`.

## 6. Host <-> FPGA protocol (UART)

115200 baud, 8N1. All multi-byte values are little-endian.

**Requests (host to FPGA):**

| Command | Byte | Payload |
|---|---|---|
| Classify image | `0x01` | 784 bytes (or 256 for the fallback), row-major pixels |
| Classify events (SNN only) | `0x02` | `u16 count`, then `count` x `u16 event` |
| Ping | `0x7F` | none |

Each `event` is `[15:10] timestep, [9:0] input address`. Events must be sorted
by timestep. The 6-bit timestep field limits `snn.timesteps` to 64.

**Response (FPGA to host):**

| Field | Bytes | Notes |
|---|---|---|
| Status | 1 | `0x00` = OK, `0xEE` = error |
| Class | 1 | 0–9 |
| Cycles | 4 | Compute cycles only, from start to done; UART time excluded |
| Activity | 4 | Number of MACs (ANN) or synaptic events (SNN) |

`Ping` answers with `0x7F`. Latency and energy figures use `Cycles`.
UART transfer time is not part of any measurement.