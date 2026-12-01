# InferenceEngine

**v0.0.1** · **CUDA C++** · **Work in progress**

A GPU-first language-model inference engine built from the ground up in CUDA C++. The project focuses on the systems and low-level GPU kernels behind inference, from model loading and memory management to Tensor Core attention.

> **Development livestreams:** The entire development of this software has been streamed on YouTube: **[youtube.com/@SevyWagner](https://www.youtube.com/@SevyWagner)**. The streams cover the design, implementation, debugging, and testing process.

## Current state — v0.0.1

The project currently includes the core infrastructure, custom attention kernels for both the prefill and decode phases, and a baseline RMSNorm kernel. **The inference engine is not yet end-to-end functional**; the tokenizer, execution path, and driver are still being developed.

| Component | Status | Description |
| --- | --- | --- |
| **GGUF parser** | Implemented | Infrastructure for reading GGUF model files and tensor metadata. |
| **Memory management** | Implemented | Host and device arenas for managing allocations. |
| **Tensors** | Implemented | Foundational tensor containers and host/device data handling. |
| **Matrix multiplication** | Implemented | GPU matrix multiplication backed by **cuBLAS**. |
| **Fused attention prefill** | Implemented | Custom causal grouped-query attention (GQA) prefill kernel, written with **CuTe** and Tensor Core MMA instructions. |
| **Fused attention decode** | Implemented | Custom split-KV GQA decode kernel using **CuTe** and Tensor Core MMA instructions, accompanied by a hierarchical multiwarp reduction kernel. |
| **RMSNorm** | Implemented | Custom fused RMS normalization kernel using warp shuffles and shared-memory reduction, supporting in-place and out-of-place output. |
| **Numerical tests** | Available | GoogleTest suite covering matrix multiplication and comparing attention and RMSNorm kernels against CPU references. |

### Custom fused attention kernels

The primary GPU milestones in v0.0.1 are custom **FlashAttention-style GQA prefill and decode kernels** that I designed and implemented myself using **CuTe**, the low-level tensor programming framework within NVIDIA CUTLASS.

#### Prefill-phase attention

The prefill kernel uses Tensor Core matrix multiply-accumulate instructions for both attention-score computation and the attention/value product, with online softmax to avoid materializing the full attention matrix in global memory.

#### Decode-phase attention

The decode phase uses a dedicated two-kernel implementation designed to expose parallelism along the KV sequence dimension, compensating for the singleton query sequence dimension during autoregressive generation.

The implementation consists of:

- **Split-KV attention kernel:** Distributes KV partitions across independent CTAs, each responsible for a single query head and KV partition. Both matrix multiplication operations are formulated such that the singleton dimension maps to the smaller output dimension of the Tensor Core MMA instruction. Each CTA computes its partial attention output, local softmax maximum, and local softmax denominator. Warp shuffle operations redistribute the softmax probabilities directly between register fragments for the subsequent attention/value product.
- **Multiwarp reduction kernel:** Assigns each CTA to a query head and distributes KV partitions across independent warps. A hierarchical maximum reduction determines the global softmax maximum for the query head, after which each warp accumulates its assigned partial outputs and denominators with the appropriate exponential correction factors. A shared-memory tree reduction combines the warp-local partial outputs, followed by final normalization and writeback to global memory.

The reduction kernel uses a configurable upper bound on the number of warps per CTA, allowing it to accommodate increasing context lengths without unbounded growth in per-CTA resource requirements.

Both attention implementations use FP16 Tensor Core operands with FP32 accumulation.

**Current limitations:**

- Designed around **SM80 Tensor Core instructions** and compilable for **NVIDIA Ampere and newer GPUs** with an appropriate CUDA toolchain.
- Currently configured specifically for **128-dimensional attention heads** (`head_dim = 128`).
- Both prefill and decode implementations are baseline kernels, with further performance optimizations and architecture-specific implementations planned.

The current head-dimension restriction is primarily a matter of the host-side problem and CTA tile shapes, rather than a fundamental limitation of the approach. Support for additional head dimensions is an immediate next step.

## Dependencies

| Dependency | Purpose |
| --- | --- |
| **CUDA C++ / CUDA Toolkit** | Core implementation, device memory management, and GPU kernel execution. |
| **cuBLAS (cuBLASLt)** | GPU matrix multiplication. |
| **NVIDIA CUTLASS / CuTe** | Low-level tensor layouts, data movement, and Tensor Core MMA operations used by the custom attention kernels. |
| **CMake 4.0+** | Build configuration. |
| **GoogleTest** | Numerical correctness tests. |

The project uses **C++20**. CUTLASS is used for its CuTe primitives rather than a prebuilt attention implementation.

## Build and test

With the CUDA Toolkit and CUTLASS headers available to the compiler:

```bash
cmake -S . -B build -DINSTALL_GTEST=ON
cmake --build build -j
```

The project defaults to CMake's **native** CUDA architecture selection unless `CMAKE_CUDA_ARCHITECTURES` is specified explicitly. The `INSTALL_GTEST` option fetches GoogleTest during configuration; an existing GoogleTest installation can also be used.

Run the test executable:

```bash
./build/test/test
```

The attention and RMSNorm tests compare GPU outputs against CPU reference implementations, using combined absolute/relative tolerances. The main executable currently reports that the inference driver has not yet been implemented.

## Roadmap

### Immediate plans

- [x] Implement a custom **RMSNorm kernel**.
- [x] Implement a dedicated **attention decode kernel**.
- [ ] Extend the existing attention kernels to additional head dimensions by adjusting the host-side problem and CTA tile configurations.
- [ ] Implement **SIMT** versions of the attention kernels.
- [ ] Implement a **RoPE (rotary positional embedding) kernel**.
- [ ] Finish the **execution graphs** that connect model operations.
- [ ] Implement the **tokenizer**.
- [ ] Complete the **inference driver**.

### Longer-term plans

- [ ] Profile and optimize the baseline GPU kernels across varying workloads and GPU architectures.
- [ ] Develop more specialized attention kernels for different head sizes and workloads.
- [ ] Introduce architecture-specific implementations, **starting with NVIDIA Blackwell**, to take advantage of newer GPU capabilities.

## Project layout

```text
InferenceEngine/
├── include/
│   ├── containers/             # Tensor infrastructure
│   ├── cuda_resources/         # CUDA resource and handle management
│   ├── memory/                 # Host and device arenas
│   └── model/
│       ├── decoder_layer/      # Attention and RMSNorm kernels
│       └── ggml/               # GGUF and quantization interfaces
├── src/                        # Core implementations and current driver stub
├── test/                       # GoogleTest numerical correctness tests
├── model_arch.md               # Model tensor-layout notes
└── CMakeLists.txt
```

---

**Follow the development:** [YouTube — @SevyWagner](https://www.youtube.com/@SevyWagner)

License: This project is licensed under the Apache License, Version 2.0. See LICENSE for details.

Copyright (c) 2026 Severin Wagner
