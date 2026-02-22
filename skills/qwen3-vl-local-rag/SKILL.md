---
name: qwen3-vl-local-rag
description: Use when users need to build or query a local multimodal RAG knowledge base with Qwen3-VL-Embedding and Qwen3-VL-Reranker from text, images, PDFs, or mixed files, especially when they want default per-kb folders, reranked retrieval results, and answer synthesis grounded in retrieved content.
---

# Qwen3-VL Local RAG

## Overview
Use this skill to build and query a local multimodal RAG knowledge base in this repository.
It follows the notebook pattern from `examples/embedding.ipynb`, `examples/reranker.ipynb`, and `examples/Qwen3VL_Multimodal_RAG.ipynb`.

## Runtime Environment
- Always run with project virtual environment: `./.venv/bin/python`
- Default embedding model: `./models/Qwen3-VL-Embedding-2B`
- Default reranker model: `./models/Qwen3-VL-Reranker-2B`
- Default acceleration: `attn_implementation=flash_attention_2`; once enabled, model dtype is forced to `bfloat16`
- Default KB root: `./RAG/02_rag_retrieved`
- Default query history root: `./RAG/03_query_history`

## Build Knowledge Base
Command:

```bash
./.venv/bin/python skills/qwen3-vl-local-rag/scripts/qwen3_vl_local_rag.py build --source-dir <input_dir>
```

Build Parameters and Behavior:

| Parameter | Default / Required | Description (options and effects) |
|---|---|---|
| `--source-dir` | `required str path` | Input knowledge directory; supports `.txt/.md/.rst/.json/.csv`, images, and `.pdf`. |
| `--kb-name` | default=`source-dir` folder name | Knowledge base folder name; if omitted, uses the input folder name. |
| `--kb-root` | `./RAG/02_rag_retrieved` | Knowledge base root output directory; final path is `<kb-root>/<kb-name>`. |
| `--embedding-model` | `./models/Qwen3-VL-Embedding-2B` | Embedding model path. |
| `--reranker-model` | `./models/Qwen3-VL-Reranker-2B` | Reranker model metadata written into `metadata.json` for later query use. |
| `--attn-implementation` | `flash_attention_2` | `flash_attention_2`: enable acceleration and force `dtype=bfloat16`; `none`: do not explicitly control dtype. |
| `--instruction` | `Represent the user's input` | Default retrieval instruction stored in metadata. |
| `--chunk-size` | `400` | Text chunk length; larger values reduce chunk count, smaller values improve fine-grained recall. |
| `--chunk-overlap` | `80` | Text chunk overlap; larger values improve semantic continuity across boundaries. |
| `--batch-size` | `8` | Embedding batch size; reduce if GPU memory is insufficient. |

Build Behavior Notes:
- If `pdf2image` is installed, PDFs are converted into per-page images and indexed; otherwise they are skipped with a warning.
- Successful build outputs `metadata.json` and `embeddings.pt`.

## Query Knowledge Base
Command:

```bash
./.venv/bin/python skills/qwen3-vl-local-rag/scripts/qwen3_vl_local_rag.py query --kb-dir <kb_dir> --query-text "..."
```

Query Parameters and Behavior:

| Parameter | Default / Required | Description (options and effects) |
|---|---|---|
| `--kb-dir` | `required str path` | Built knowledge base directory (must contain `metadata.json` and `embeddings.pt`). |
| `--query-text` | `""` | Text query; at least one of `--query-text` or `--query-image` is required. |
| `--query-image` | `""` | Image query path; can be combined with text as multimodal query. |
| `--embedding-model` | `./models/Qwen3-VL-Embedding-2B` | Embedding model path used for query encoding. |
| `--reranker-model` | `./models/Qwen3-VL-Reranker-2B` | Reranker model path. |
| `--attn-implementation` | `flash_attention_2` | `flash_attention_2`: enable acceleration and force `dtype=bfloat16`; `none`: do not explicitly control dtype. |
| `--instruction` | `Retrieve information relevant to the query` | Query embedding instruction. |
| `--rerank-instruction` | `Given a query, retrieve candidates that are relevant to the query.` | Reranker instruction. |
| `--top-k-retrieve` | `20` | Number of embedding retrieval candidates. |
| `--top-k-rerank` | `5` | Final number of reranked results to return. |
| `--query-history-dir` | `./RAG/03_query_history` | Default query history output directory. |
| `--query-topic` | `""` | Topic label; filename becomes `YYYY-MM-DD-HH-MM-SS-<topic>.json`. |
| `--json-output` | `""` | Explicit output path; when set, overrides default history path and naming. |

Query Behavior Notes:
- Query flow: embedding retrieval first, reranker reordering second, with source path and chunk/page location in output.
- History naming: if `--query-topic` is omitted, default filename is `YYYY-MM-DD-HH-MM-SS.json`.

## Agent Answering Workflow
After querying:
1. Read reranked top results.
2. Prioritize text chunks for direct grounded answering.
3. Cite source file and chunk/page index in the answer.
4. If only image/pdf-page evidence is available and no OCR/VLM answer step is run, return ranking + limitation clearly.

## One-shot Example
```bash
./.venv/bin/python skills/qwen3-vl-local-rag/scripts/qwen3_vl_local_rag.py build --source-dir ./RAG-test
./.venv/bin/python skills/qwen3-vl-local-rag/scripts/qwen3_vl_local_rag.py query --kb-dir ./RAG/02_rag_retrieved/<new_kb_folder> --query-text "Summarize the core conflict in Romance of the Three Kingdoms"
```
