<div align="center">
  <img
    src="./assets/typing-intro.svg"
    alt="Hi, I'm Guangli Liu. AI Infra and LLM Inference Optimization."
    width="100%"
  />

  <p>
    I build and optimize LLM &amp; multimodal inference systems — from GPU kernels and KV-cache scheduling<br/>
    to multi-GPU speculative decoding, performance simulation, and heterogeneous accelerator serving.
  </p>

  <p>
    <code>LLM Serving</code>
    <code>SGLang / vLLM</code>
    <code>Speculative Decoding</code>
    <code>GPU Kernels</code>
    <code>Multi-GPU</code>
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

- **LLM Inference &amp; Speculative Decoding** — SGLang / vLLM serving, DSpark speculative decoding on 8×B300 (2.8T MXFP4), PyTorch Profiler / Nsight Systems trace analysis, Mamba/ReplaySSM state pool sizing, and ragged CUDA Graph optimization.
- **Performance Simulation &amp; Serving Platforms** — multi-accelerator deployment and AISimulate calibration on Ascend 910C (GLM-5.2 744B, Qwen3.5 397B), plus cache-aware routing (llm-d / NVIDIA Dynamo / Mooncake KV Cache).
- **Multimodal &amp; GPU Kernel Optimization** — multi-GPU video/audio DiT acceleration (VDN-MiniMax-H3, LightX2V 8-step distillation, Block-Sparse / AdaCluster attention, LeMiCa caching, ChunkDiT, 2K/4K Ulysses + FSDP) and CUDA / Triton kernel &amp; KV-cache tuning across NVIDIA B300, Ascend 910C, MetaX C500/C550, and Iluvatar BI-V150.

## Selected Work

| Project | Highlights |
| --- | --- |
| [**DSpark Multi-GPU Serving Benchmark**](https://github.com/xuhuan51/dspark-spec-serving-benchmark) | 8×B300 SGLang serving &amp; profiling for **Kimi-K3 MXFP4 (2.8T) + DSpark**: C32 +57.9% throughput (TPOT P50 68.6→48.6 ms); Profiler-driven Mamba pool unlock (39→72), Compact Verify + SPS table + D2H sync removal (−21.0% decode GPU time, 713.3 tok/s E2E / 1,516.0 tok/s peak). |
| [**AISimulate Multi-Accelerator**](https://github.com/xuhuan51/aisimulate-multi-accelerator) | Multi-accelerator LLM serving simulation and calibration workflows across Ascend 910C &amp; NVIDIA GPUs, cutting throughput prediction error on GLM-5.2 (+53.4%→+8.6%) and Qwen3.5-397B (+42–49%→+1.9–4.3%). |
| [**MiniMax-H3 Multi-GPU DiT Optimization**](https://github.com/xuhuan51/minimax-h3-dit-optimization) | Full-stack **MiniMax-H3 / VDN-MiniMax-H3** video/audio DiT acceleration on MetaX C550: 30-line FP32 Triton Gauss-Jordan `inv(I+A)` (19.2× op speedup, 662× lower error vs TF32 Cholesky), native `block_sparse_attn` + zero-leak LeMiCa (768p 15s **7.25×–12.67×** speedup), ChunkDiT long-video (**46s→114s**), and 2K/4K super-resolution (**1.05×–1.11×** vs 4× RTX PRO 5000, up to **4.02×** with 2-step + TAEH3). |
| [**LLM Serving Stack**](https://github.com/xuhuan51/llm-serving-stack) | Reproducible serving experiments covering TP/DP topology (2×TP4 vs TP8), vLLM V1 prefix-aware admission control (2.70× task throughput), FlashInfer decode tuning, and SLO analysis. |
| [**vLLM MoE Kernels**](https://github.com/xuhuan51/vllm-moe-kernels) | MoE kernel profiling, shape-specific tiling, and numerical correctness experiments for GPU inference optimization. |

## Open Source

- **vLLM** · [#51381](https://github.com/vllm-project/vllm/pull/51381) (**Merged**) — propagate request `session_id` into GPU `BlockStored` KV Events with backward-compatible serialization and prefix-cache regression tests.
- **vLLM-Omni** · [#8279](https://github.com/vllm-project/vllm-omni/pull/8279) (**Merged**) — fix Qwen3-Omni realtime routing fallback under typed stage configs.
- **NVIDIA Dynamo / aisim** · [#928](https://github.com/ai-dynamo/aisim/pull/928) / [#785](https://github.com/ai-dynamo/aisim/pull/785) / [#736](https://github.com/ai-dynamo/aisim/pull/736) (**Merged**) — add SGLang serial-replay CPU batch-selection modeling and Chunked Prefill search; fix large calibration checkpoint loss during supervised search.
- **SGLang** · [#56251](https://github.com/sgl-project/sglang/pull/56251) / [#56258](https://github.com/sgl-project/sglang/pull/56258) (**Open**) — eliminate per-step D2H sync on DSpark ragged-verify CUDA Graph hot path; fix Mamba/ReplaySSM state-cache reservation in KV budget hints.

## Working With

`Python` · `C++` · `CUDA` · `Triton` · `PyTorch` · `SGLang` · `vLLM` · `NCCL` · `Nsight Systems` · `Docker` · `Kubernetes` · `Prometheus`

<details>
<summary>Earlier work: AI agents and agent platforms</summary>

- [**DBOps Enterprise Copilot**](https://github.com/xuhuan51/dbops-enterprise-copilot) — LangGraph Text-to-SQL agent with hybrid schema retrieval, SQL validation, and Kubernetes delivery (200+ internal users, 400+ daily calls).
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
