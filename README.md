# fherma-polymul-batched-cuda

Batched negacyclic polynomial multiplication on CUDA, built for the
[FHERMA](https://fherma.io) `polymul/negacyclic-batched@1.0.0` challenge —
a core kernel for fully homomorphic encryption (FHE), where ciphertext
multiplication reduces to negacyclic convolutions over RNS limbs.

## What it computes

Given two batched tensors

- `a` — `tensor<B x N x L x u32>`
- `b` — `tensor<B x N x L x u32>`

it returns `c — tensor<B x N x L x u32>`, the `B` independent negacyclic
products in a single call. The challenge's determined ranking point is
`B = 128`, `N = 65,536`.

## Approach

- **RNS-NTT core** (`solve.cu`): residue-number-system decomposition with
  number-theoretic transforms per limb, batched across the `B` independent
  products so the GPU stays saturated at large `N`.
- **Transfer-bound optimization**: at this shape the host/device copies are a
  first-order cost, so the implementation retains the `brk` heap across calls
  and pipelines pinned-memory staging for H2D/D2H transfers instead of
  reallocating and synchronizing per call.
- **Measured region only**: `init` (setup) never sees the input data; only
  `run` is timed, matching the FHERMA harness contract
  (`init -> state`, `run(state, inputs) -> outputs`, `free(state)`).

## Repository layout

| File | Role |
| --- | --- |
| `solve.cu` | The CUDA implementation (the part written and maintained here) |
| `fherma.h`, `main.cpp`, `CMakeLists.txt`, `fherma.toml` | FHERMA-generated harness: I/O, verification, and build wiring |

The harness files carry generated-file headers and are refreshed by
`fherma implementation init --update`, which never touches `solve.cu`.

## Build

Requires a CUDA toolkit and CMake:

```sh
cmake -S . -B build
cmake --build build
```

## Maintainer

Chun-Hao Tsao ([@fromtaoyuanhsinchuuuu](https://github.com/fromtaoyuanhsinchuuuu)),
undergraduate researcher at National Taiwan University working on
cryptographic kernel optimization and formal verification of Rust's
standard library.

## License

MIT — see [LICENSE](LICENSE).
