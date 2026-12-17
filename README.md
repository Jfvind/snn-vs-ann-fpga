# snn-vs-ann-fpga
Measuring SNN on an FPGA compared to conventional ANN.

## Specs
See [docs/spec.md](docs/spec.md) for the interface and number formats.

<details>
<summary>Show the file tree</summary>

```
snn-vs-ann-fpga/
├── README.md              # overview, how to build/run, results summary
├── sw/                    # Python: training, quantization, golden models
│   ├── ann/
│   ├── snn/
│   ├── common/            # dataset loading, weight export, fixed-point utils
│   └── requirements.txt
├── hw/                    # Chisel (sbt project)
│   ├── src/main/scala/
│   │   ├── common/        # memories, fixed-point, UART/AXI interface
│   │   ├── ann/
│   │   └── snn/
│   └── src/test/scala/    # ChiselTest against golden-model vectors
├── fpga/                  # Vivado scripts (TCL), constraints, bitstream flow
├── host/                  # PC-side scripts: send images, read results, benchmark
├── results/               # raw CSVs + plotting scripts
├── report/                # LaTeX report
└── .github/workflows/     # CI: Python tests + sbt test
```

</details>
