# Hi, I'm Rui He (Ryan) 👋

**LLM Systems & Agent Engineer** · Inference Optimization (`vLLM` / `Ascend`) · Multi-Agent Harness · Post-Training (`SFT` / `DPO`) · AI Evaluation & Safety

🎓 **M.Sc. Data Science**, University College London (**UCL**) · **B.Eng.**, Huazhong University of Science and Technology (**HUST**)  
📍 Shanghai / Hangzhou, China · 📫 `zczqrhe@ucl.ac.uk` · 🔗 [GitCode / AtomGit (`ryan12135`)](https://gitcode.com/ryan12135)

---

## Core Focus

- **LLM Inference & Serving Optimization**: Source-level optimization on `vLLM V1` / `vllm-ascend` — Prefix Caching, Chunked Prefill, Cache-Warm SRPT & Decode Burst scheduling, MTP (`k=15`) speculative decoding, custom Triton kernels, and W8A8/W4A8 quantization trade-offs under full accuracy gates.
- **Production Agent & Harness Engineering**: Explicit state-machine & LangGraph multi-agent orchestration, JSON Schema tool calling with deterministic validation/safety gates, long-horizon context compaction, and graceful rule-based fallback.
- **Post-Training (SFT / DPO) & Data Loops**: Multi-round domain alignment with `LLaMAFactory` + `DeepSpeed` (ZeRO / bf16 / FlashAttention), leak-free session-level splits, and badcase attribution loops.
- **Evaluation & Red-Teaming**: Hybrid programmatic constraints + LLM-as-a-Judge pipelines, automated single-variable A/B ablation, and adversarial agent security evaluation.

---

## Featured Open-Source & Engineering Work

> *Note: My Nov–Dec 2026 Ascend NPU & `vllm-ascend` engineering work is primarily hosted on [GitCode (`ryan12135`)](https://gitcode.com/ryan12135).*

| Project | Platform | Highlights |
| :--- | :---: | :--- |
| **[ascend-model-agent-course](https://github.com/RyanH12135/ascend-model-agent-course)** | GitHub / [GitCode](https://gitcode.com/ryan12135/ascend-model-agent-course) | Full-stack engineering curriculum for `Ascend/model-agent`: MoFix parallel DAG workflows, zero-downtime Qdrant RAG hot-reload, Tier 1 (90-score) Skill engineering, and 4 CPU-runnable labs with automated verification. |
| **[Ascend/model-agent Contributions](https://gitcode.com/ryan12135/model-agent)** | GitCode | 13+ feature & fix branches covering DAG workflow engine hardening, serving preflight guardrails, Ascend deployment self-healing, and RAG reliability fixes. |
| **[xiaopeng-agent](https://github.com/RyanH12135/xiaopeng-agent)** | GitHub | Dual-planner (LangGraph + DeepSeek LLM / deterministic rule fallback) AI mobility service agent featuring a 5-level Safety Gate, 13 tools, real-time WebSocket HUD, Docker deployment, and **118 passing tests**. |
| **[video-agent](https://github.com/RyanH12135/video-agent)** | GitHub | Multi-stage AI video director & generation workflow orchestrating storyboard planning, pipeline execution, and interactive workbench tooling. |
| **[BenchFlow---Agent-Skill-Lift](https://github.com/RyanH12135/BenchFlow---Agent-Skill-Lift)** | GitHub | Systematic agent skill engineering, ablation analysis, and reproducible validation pipeline for agent benchmark optimization. |

---

## Recent Engineering Highlight (Nov–Dec 2026)

- **Ascend A3 Long-Context Multi-Turn LLM Inference Optimization** *(contest repo currently private during official evaluation)*:  
  Engineered **17 surgical patches** on `vllm-ascend` for `Qwen3.6-35B-A3B-w8a8` (hybrid GDN + Full Attention + MoE + MTP) on dual-die Ascend A3 (2×64 GiB HBM, 8-core CPU, 32 GiB RAM):
  - Scaled MTP speculative decoding to **`k=15`** via custom Triton Chunk-2 GDN verification kernels + confidence-gated argmax verification + draft-only native CANN sliding window (**9.9×** faster draft FIA, lossless 256K target).
  - Designed **Cache-Warm SRPT + anti-starvation aging + Decode Burst** scheduler (`LPT=8192`) and token-exact ChatML segmented LRU tokenizer cache (**18.8×** CPU speedup).
  - **Measured results**: 20-session 494-request multi-turn replay (43.75M input tokens) in **580.78 s** (**76,006 tok/s** total throughput, **13.76 ms** mean TPOT, **92.56%** prefix cache hit, **13.80 / 16.0** mean MTP accept length, 0 preemptions) with **95.00%** full 1,319-question GSM8K accuracy.

---

## Tech Stack

- **Inference & Systems**: `vLLM` · `vllm-ascend` · `SGLang` · `Triton` · `PyTorch` · `CUDA / CANN` · `Docker` · `Linux`
- **Agent & Backend**: `Python` · `LangGraph` · `FastAPI` · `WebSocket / SSE` · `Qdrant` · `JSON Schema` · `MCP`
- **Post-Training & Eval**: `LLaMAFactory` · `DeepSpeed` · `SFT / DPO` · `LLM-as-a-Judge` · `pytest`
