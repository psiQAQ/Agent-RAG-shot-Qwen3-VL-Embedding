# Agent-RAG-shot-Qwen3-VL-Embedding

Original upstream repository: [QwenLM/Qwen3-VL-Embedding](<https://github.com/QwenLM/Qwen3-VL-Embedding>)

This fork is a personal sharing and record repository based on local OpenCode experiments with:

- `Qwen3-VL-Embedding`
- `Qwen3-VL-Reranker`

It focuses on installation, bug fixes, local RAG skill setup, and practical VRAM usage observations.

> The original upstream README has been preserved as `README-QWEN.md`.

## Background

I tested the models locally with OpenCode and built a first-step Agent + RAG workflow.
The goal is not to replace standard retrieval pipelines, but to validate a practical multimodal local setup.

## 1) Installation Notes (WSL)

You can follow the upstream setup flow in `README-QWEN.md`.

In my WSL environment, an important point is `flash-attn` during:

```bash
bash scripts/setup_environment.sh
```

`flash-attn` needs local compilation. Before that, install CUDA Toolkit 12.8 and ensure `nvcc -V` works.

CUDA Toolkit 12.8 reference:

- https://developer.nvidia.com/cuda-12-8-0-download-archive?target_os=Linux&target_arch=x86_64&Distribution=WSL-Ubuntu&target_version=2.0&target_type=deb_local

Environment variables:

```bash
echo 'export CUDA_HOME=/usr/local/cuda-12.8' >> ~/.bashrc
echo 'export PATH=$CUDA_HOME/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

## 2) Local Fixes and Additions (based on current git changes)

During testing, I fixed and added several files:

- `src/models/qwen3_vl_reranker.py`
  - Adjusted tokenization/padding flow to remove warnings and keep reranker behavior stable.
- `scripts/qwen3_vl_embedding.py`
  - Added runnable script entry for local embedding usage.
- `scripts/qwen3_vl_reranker.py`
  - Fixed frame-list video handling (`sample_frames` call path) to avoid runtime errors.
  > from ./examples/Qwen3VL_Multimodal_RAG.ipynb
  > <https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/resolve/main/scripts/qwen3_vl_embedding.py>
  > <https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B/resolve/main/scripts/qwen3_vl_reranker.py>
- `examples/transformers_usage_embedding.py`
- `examples/transformers_usage_reranker.py`
  - Added standalone Python examples converted from README/notebook usage for direct execution.
- `skills/qwen3-vl-local-rag/SKILL.md`
- `skills/qwen3-vl-local-rag/scripts/qwen3_vl_local_rag.py`
  - Added a local multimodal RAG skill and script for KB build/query workflows.

## 3) Local RAG Skill (Build + Query)

I created a local RAG skill for multimodal content supported by Qwen3-VL embedding/reranker.

### Build phase

Convert local source data into a local KB, including:

- embedding tensor file (`.pt`)
- JSON metadata/index file
- PDF page images (when PDF conversion is enabled)

Supported source types include text, images, PDF, and other multimodal inputs accepted by the pipeline.

### Query phase

At query time, the workflow returns:

1. embedding retrieval candidates
2. reranked results from `Qwen3-VL-Reranker`

An Agent (for example, OpenCode) reads the reranked results and answers based on retrieved evidence.
If content is not found, the Agent can continue with other methods (for example `grep`) as fallback.

This repository currently keeps a classic, simple RAG flow as an initial exploration of Agent RAG.

## 4) Flash Attention and VRAM Observations

In my testing setup:

- with `flash-attn`, I had to use `dtype=torch.float16`
- the skill script applies this optimization path by default
- using default `torch.float32` can significantly increase VRAM usage

For text data under ~1M characters:

- `Qwen3-VL-Embedding-2B`
  - about **5.3 GB** VRAM during build/query
- `Qwen3-VL-Reranker-2B`
  - about **9 GB** VRAM during query reranking

These numbers are practical observations in my local environment and should be treated as reference ranges.

## Purpose of This Fork

This fork is for sharing and recording local experiments only.

Use it as a practical log for setup, debugging, and Agent-RAG experimentation.
