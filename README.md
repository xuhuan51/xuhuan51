<div align="center">
  <img
    src="./assets/typing-intro.svg"
    alt="Hi, I'm Guangli Liu. AI Infra and LLM Inference Optimization."
    width="100%"
  />

  <p>
    I build and optimize LLM &amp; multimodal inference systems — from 256-Die disaggregated MoE clusters and GPU kernels<br/>
    to multi-GPU speculative decoding, KV-cache scheduling, and cross-accelerator performance simulation.
  </p>

  <p>
    <code>LLM Serving</code>
    <code>PD Disaggregation &amp; Large-EP MoE</code>
    <code>SGLang / vLLM</code>
    <code>Speculative Decoding</code>
    <code>CUDA / Triton / CuTeDSL</code>
  </p>

  <sub>
    M.S. in Computer Science @ Zhejiang Normal University · Class of 2027 · Open to AI Infra roles
  </sub>
</div>

<br/>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/hazy-pixel-art-dark.gif"/>
    <source media="(prefers-color-scheme: light)" srcset="./assets/hazy-pixel-art-light.gif"/>
    <img
      src="./assets/hazy-pixel-art-light.gif"
      alt="Animated developer workspace"
      width="100%"
    />
  </picture>
</div>

## What I Work On

- **Large-Scale Disaggregated MoE Serving (256-Die Clusters)** — 16-node (128× Ascend 910C, 256-Die) PD-disaggregated inference for **GLM-5.3 W8A8 (750B)** (`TP16/EP16` Prefill + `DP4+DPA/EP64` Decode), ACLGraph, MemFabric SDMA, MTP-3, **MLA TP-Dedup HiCache** (Rank-0 pinned Host pool + HCCS broadcast), **64-Die Online EPLB** P2P deadlock fixes, and full 64-Die CANN `msprof` operator attribution.
- **LLM Inference, Speculative Decoding &amp; GPU Kernels** — SGLang / vLLM serving, **Kimi-K3 MXFP4 (2.8T) + DSpark** on 8× NVIDIA B300 (NV18), **SM100 CuTeDSL** fused Ragged KDA kernels, Auto-SPS CUDA Graph profiling, PyTorch Profiler / Nsight Systems trace attribution, and DCP=4 long-context scaling.
- **Performance Simulation &amp; Heterogeneous Serving** — lightweight multi-accelerator simulation on **AISimulate v0.16** (native Rust `AnchorTimingProvider`, shared-MoE DP-Attention, disaggregated P→D KV handoff, and 64-Die Ascend 910C / MetaX C550 blind-test validation), plus cache-aware routing (NVIDIA Dynamo / Mooncake).
- **Multimodal DiT &amp; Custom Kernel Optimization** — multi-GPU video/audio DiT acceleration (**MiniMax-H3 / VDN-MiniMax-H3** on MetaX C550: FP32 Triton Gauss-Jordan `inv(I+A)`, native Block-Sparse Attention, zero-leak LeMiCa caching, ChunkDiT, and 2K/4K Ulysses + FSDP) across NVIDIA B300, Ascend 910C, MetaX C550, and TianShu BI-V150.

## Selected Work

| Project | Highlights |
| --- | --- |
| [**Ascend 910C 256-Die MoE Disaggregated Serving**](https://github.com/xuhuan51/ascend-moe-disagg) | 16-node (128× Ascend 910C, 256-Die) PD-disaggregated serving &amp; SGLang source optimization for **GLM-5.3 W8A8 (750B, 256 experts)**: **12.4×** 8K/1K SLA Goodput vs same-card Non-PD; **1,445.1 tok/s** on 8P8D C256; full-stack (HiCache + EPLB + MTP-3) hits **172.0 tok/s** (**1.99×** throughput, **11.0×** lower TTFT, **5.26×** Goodput) on 32K AgentX; **MLA TP-Dedup HiCache** (**16×** less pinned RAM `588→36.7 GB`, **70×** SDMA recovery) and **64-Die EPLB** P2P deadlock fix + `msprof` attribution (**-11.9%** DeepEP with `RED0`, quantifying **+18.5%** `GroupedMatmul` tax in `RED64`). |
| [**Kimi-K3 on 8×B300: Speculative Serving &amp; CuTeDSL**](https://github.com/xuhuan51/kimi-k3-b300-spec-serving) | Full-stack serving &amp; kernel study for **Kimi-K3 MXFP4 (2.8T, 69 KDA + 23 MLA)** on 8×B300 NV18 (14 controlled arms, 72 cases): **1,661.4 tok/s** clean C64 8K/1K (**+33.3%** pure spec vs FP8 NoSpec) &amp; **2,387.5 tok/s** C128 2K/512 (**+51.9%**); **SM100 CuTeDSL Ragged KDA** fusion (**5.21× / 4.04×** layer speedup, `0.00000` GPU err), Dispersed-Page Auto-SPS, and DCP=4 scaling. |
| [**MiniMax-H3 Multi-GPU DiT Optimization**](https://github.com/xuhuan51/minimax-h3-dit-optimization) | Full-stack **MiniMax-H3 / VDN-MiniMax-H3** video/audio DiT acceleration on MetaX C550: 30-line FP32 Triton Gauss-Jordan `inv(I+A)` (**19.2×** op speedup, **662×** lower error vs TF32 Cholesky), native `block_sparse_attn` + zero-leak LeMiCa (768p 15s **7.25×–12.67×** speedup), ChunkDiT long-video (**46s→114s**), and 2K/4K super-resolution (**1.05×–1.11×** vs 4× RTX PRO 5000, up to **4.02×** with 2-step + TAEH3). |
| [**AISimulate Multi-Accelerator**](https://github.com/xuhuan51/aisimulate-multi-accelerator) | Lightweight cross-hardware LLM serving simulation on **AISimulate v0.16** (native Rust `AnchorTimingProvider`, shared-MoE DP-Attention &amp; α–β disaggregated KV handoff): **8–30 min** zero-reuse calibration across Ascend 910C (up to 64 Dies) &amp; MetaX C550, achieving **5.9%–10.5% throughput MAPE** across 5 model architectures (Qwen3-235B 64D `5.92%`, Intern-S1 BF16 `6.84%`, C550 Qwen3-32B `8.94%`) and **96.2%** 64-Die topology ranking accuracy. |

## Open Source

**Merged**
- **SGLang** · [#63050](https://github.com/sgl-project/sglang/pull/63050) (**Merged**) — add Kimi-K3 (E=896, topk=16) B300 SXM6 AC moe_front epilogue and dual-stream overlap strategy tuning tables (+4.3%–9.2% epilogue, +3.2%–16.1% overlap).
- **vLLM** · [#51381](https://github.com/vllm-project/vllm/pull/51381) (**Merged**) — propagate request `session_id` into GPU `BlockStored` KV Events with backward-compatible serialization and prefix-cache regression tests.
- **vLLM-Omni** · [#8279](https://github.com/vllm-project/vllm-omni/pull/8279) (**Merged**) — fix Qwen3-Omni realtime routing fallback under typed stage configs.
- **NVIDIA Dynamo / aisim** · [#928](https://github.com/ai-dynamo/aisim/pull/928) / [#785](https://github.com/ai-dynamo/aisim/pull/785) / [#736](https://github.com/ai-dynamo/aisim/pull/736) (**Merged**) — add SGLang serial-replay CPU batch-selection modeling and Chunked Prefill search; fix large calibration checkpoint loss during supervised search.

**Selected Active PRs (In Review)**
- **SGLang** · [#60873](https://github.com/sgl-project/sglang/pull/60873) — MLA host-memory TP deduplication with Rank-0 pinned pool and HCCS broadcast (`16×` pinned RAM reduction, `3.61×` D2H speedup, `70×` SDMA recovery).
- **SGLang** · [#60808](https://github.com/sgl-project/sglang/pull/60808) — default NPU EPLB P2P batch chunk size to `1` with per-chunk sync, eliminating 64-Die multi-node Ascend HCCL cyclic deadlocks.
- **SGLang** · [#63052](https://github.com/sgl-project/sglang/pull/63052) — add TP2/TP4 and expand TP8 B300 SXM6 AC sp_collective tuning tables (+15%–86% vs NCCL) with pply_into copy fallback for kimi_k3 FP8 o_proj.
- **SGLang** · [#61283](https://github.com/sgl-project/sglang/pull/61283) — enable fused SM100 CuTeDSL verify kernel for compact ragged KDA verify (`5.21× / 4.04×` layer speedup).
- **SGLang** · [#56290](https://github.com/sgl-project/sglang/pull/56290) — auto-profile DSpark SPS cost table from captured ragged verify CUDA graphs.
- **SGLang** · [#56738](https://github.com/sgl-project/sglang/pull/56738) — support DFlash/DFlash2 speculative decoding on Ascend NPU (ModelSlim QuaRot, bidirectional SWA, DCP, and Triton/fused-KV acceleration).
- **NVIDIA Dynamo / aisim** · [#1329](https://github.com/ai-dynamo/aisim/pull/1329) — add `fixed_overhead_ms` and `write_amplification` to disaggregated KV handoff timing.

## Working With

`Python` · `C++` · `Rust` · `CUDA` · `Triton` · `CuTeDSL` · `PyTorch` · `SGLang` · `vLLM` · `NCCL` · `HCCL` · `Nsight Systems` · `CANN msprof` · `Docker` · `Kubernetes` · `Prometheus`

<details>
<summary>Earlier work: AI agents and agent platforms</summary>

- **DBOps Enterprise Copilot** — LangGraph Text-to-SQL agent with hybrid schema retrieval, SQL validation, and Kubernetes delivery (200+ internal users, 400+ daily calls).
- **Argus &amp; Alice** — AIOps workflows and agent-platform engineering: evidence-based RCA, sandbox runtimes, streaming orchestration, and evaluation.

</details>

<div align="center">
  <sub>
    From kernel profiling to faster LLM serving.<br/>
    Pixel animation from
    <a href="https://github.com/Hazy019/hazy-readme-cards">Hazy Readme Cards</a>,
    used under the MIT License.
  </sub>
</div>
