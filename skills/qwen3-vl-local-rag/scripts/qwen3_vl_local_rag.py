from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import torch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


REPO_ROOT = _repo_root()

import sys

sys.path.insert(0, str(REPO_ROOT))

from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
from src.models.qwen3_vl_reranker import Qwen3VLReranker


TEXT_EXTS = {".txt", ".md", ".rst", ".json", ".csv", ".tsv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff"}
PDF_EXTS = {".pdf"}
TEXT_DECODINGS = ["utf-8", "utf-8-sig", "gb18030", "gbk", "big5"]


@dataclass
class KBItem:
    item_id: int
    source_path: str
    modality: str
    chunk_index: int | None
    page_index: int | None
    content: dict[str, Any]
    preview: str


def read_text_auto(file_path: Path) -> tuple[str, str]:
    raw = file_path.read_bytes()
    for enc in TEXT_DECODINGS:
        try:
            text = raw.decode(enc)
            if "\x00" in text:
                continue
            return text, enc
        except Exception:
            continue
    return raw.decode("utf-8", errors="ignore"), "utf-8(ignore)"


def iter_source_files(source_dir: Path) -> list[Path]:
    files = [p for p in source_dir.rglob("*") if p.is_file()]
    files.sort()
    return files


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not text.strip():
        return []
    chunks: list[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start = max(0, end - overlap)
    return chunks


def build_items(
    source_dir: Path,
    kb_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> list[KBItem]:
    items: list[KBItem] = []
    item_id = 0

    try:
        from pdf2image import convert_from_path
    except Exception:
        convert_from_path = None

    pdf_image_dir = kb_dir / "pdf_pages"
    pdf_image_dir.mkdir(parents=True, exist_ok=True)

    for fp in iter_source_files(source_dir):
        ext = fp.suffix.lower()

        if ext in TEXT_EXTS:
            text, used_encoding = read_text_auto(fp)
            print(f"[INFO] Text encoding: {fp} -> {used_encoding}")
            chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
            for idx, chunk in enumerate(chunks):
                items.append(
                    KBItem(
                        item_id=item_id,
                        source_path=str(fp),
                        modality="text",
                        chunk_index=idx,
                        page_index=None,
                        content={"text": chunk},
                        preview=chunk[:180].replace("\n", " "),
                    )
                )
                item_id += 1
            continue

        if ext in IMAGE_EXTS:
            items.append(
                KBItem(
                    item_id=item_id,
                    source_path=str(fp),
                    modality="image",
                    chunk_index=None,
                    page_index=None,
                    content={"image": str(fp)},
                    preview=fp.name,
                )
            )
            item_id += 1
            continue

        if ext in PDF_EXTS:
            if convert_from_path is None:
                print(f"[WARN] Skip PDF (pdf2image unavailable): {fp}")
                continue
            try:
                pages = convert_from_path(str(fp))
            except Exception as e:
                print(f"[WARN] Skip PDF conversion failed: {fp} ({e})")
                continue

            for pidx, page in enumerate(pages):
                rel = fp.relative_to(source_dir)
                rel_hash = hashlib.sha1(str(rel).encode("utf-8")).hexdigest()[:12]
                out_img = pdf_image_dir / f"{rel_hash}_{fp.stem}_page_{pidx + 1}.png"
                page.save(out_img)
                items.append(
                    KBItem(
                        item_id=item_id,
                        source_path=str(fp),
                        modality="pdf_page_image",
                        chunk_index=None,
                        page_index=pidx + 1,
                        content={"image": str(out_img)},
                        preview=f"{fp.name}#page{pidx + 1}",
                    )
                )
                item_id += 1

    return items


def batched(seq: list[Any], batch_size: int) -> list[list[Any]]:
    return [seq[i : i + batch_size] for i in range(0, len(seq), batch_size)]


def normalize_attn_impl(attn_impl: str) -> str | None:
    name = (attn_impl or "").strip().lower()
    if name in {"", "none", "null"}:
        return None
    return attn_impl


def resolve_model_init_kwargs(attn_impl: str) -> dict[str, Any]:
    attn = normalize_attn_impl(attn_impl)
    if attn == "flash_attention_2":
        return {
            "attn_implementation": "flash_attention_2",
            "dtype": torch.bfloat16,
        }

    kwargs: dict[str, Any] = {}
    if attn is not None:
        kwargs["attn_implementation"] = attn

    print("[INFO] flash_attention_2 未开启，输入不控制dtype")
    return kwargs


def build_kb(args: argparse.Namespace) -> None:
    source_dir = Path(args.source_dir).resolve()
    if not source_dir.exists():
        raise FileNotFoundError(f"source-dir not found: {source_dir}")

    kb_root = Path(args.kb_root).resolve()
    kb_root.mkdir(parents=True, exist_ok=True)

    kb_name = args.kb_name or source_dir.name
    kb_dir = kb_root / kb_name
    kb_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Building KB in: {kb_dir}")
    items = build_items(
        source_dir=source_dir,
        kb_dir=kb_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    if not items:
        raise RuntimeError("No supported content found to build KB")

    model_init_kwargs = resolve_model_init_kwargs(
        attn_impl=args.attn_implementation,
    )
    embedder = Qwen3VLEmbedder(
        model_name_or_path=args.embedding_model, **model_init_kwargs
    )

    all_embeds: list[torch.Tensor] = []
    for batch in batched([it.content for it in items], args.batch_size):
        emb = cast(torch.Tensor, embedder.process(batch, normalize=True))
        all_embeds.append(emb.detach().cpu())
    embeddings = torch.cat(all_embeds, dim=0).contiguous()

    metadata = {
        "kb_name": kb_name,
        "created_at": datetime.now().isoformat(),
        "source_dir": str(source_dir),
        "embedding_model": args.embedding_model,
        "reranker_model": args.reranker_model,
        "instruction": args.instruction,
        "item_count": len(items),
        "items": [asdict(it) for it in items],
    }

    meta_path = kb_dir / "metadata.json"
    emb_path = kb_dir / "embeddings.pt"
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    torch.save(embeddings, emb_path)

    print(f"[OK] KB built: {kb_dir}")
    print(f"[OK] items: {len(items)}")
    print(f"[OK] metadata: {meta_path}")
    print(f"[OK] embeddings: {emb_path}")


def query_kb(args: argparse.Namespace) -> None:
    kb_dir = Path(args.kb_dir).resolve()
    meta_path = kb_dir / "metadata.json"
    emb_path = kb_dir / "embeddings.pt"
    if not meta_path.exists() or not emb_path.exists():
        raise FileNotFoundError(f"Not a valid KB directory: {kb_dir}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    items = metadata["items"]
    embeddings = torch.load(emb_path, map_location="cpu").float()

    query_obj: dict[str, Any] = {}
    if args.query_text:
        query_obj["text"] = args.query_text
    if args.query_image:
        query_obj["image"] = str(Path(args.query_image).resolve())
    if not query_obj:
        raise ValueError(
            "At least one of --query-text or --query-image must be provided"
        )

    model_init_kwargs = resolve_model_init_kwargs(
        attn_impl=args.attn_implementation,
    )
    embedder = Qwen3VLEmbedder(
        model_name_or_path=args.embedding_model, **model_init_kwargs
    )
    query_input = [
        {
            **query_obj,
            "instruction": args.instruction,
        }
    ]
    query_embedding = (
        cast(torch.Tensor, embedder.process(query_input, normalize=True))
        .detach()
        .cpu()
        .float()
    )

    sim_scores = torch.mm(query_embedding, embeddings.T).squeeze(0)
    topk = min(args.top_k_retrieve, sim_scores.shape[0])
    retrieve_scores, retrieve_indices = torch.topk(sim_scores, k=topk)

    candidate_indices = retrieve_indices.tolist()
    candidate_docs = [items[idx]["content"] for idx in candidate_indices]

    reranker = Qwen3VLReranker(
        model_name_or_path=args.reranker_model, **model_init_kwargs
    )
    reranker_payload = {
        "instruction": args.rerank_instruction,
        "query": query_obj,
        "documents": candidate_docs,
        "fps": 1.0,
        "max_frames": 64,
    }
    rerank_scores = reranker.process(reranker_payload)
    ranked = sorted(
        list(enumerate(rerank_scores)),
        key=lambda x: float(x[1]),
        reverse=True,
    )

    rerank_top = min(args.top_k_rerank, len(ranked))
    reranked_results: list[dict[str, Any]] = []
    for rank, (local_idx, score) in enumerate(ranked[:rerank_top], start=1):
        global_idx = candidate_indices[local_idx]
        item = items[global_idx]
        reranked_results.append(
            {
                "rank": rank,
                "global_index": global_idx,
                "rerank_score": float(score),
                "retrieve_score": float(sim_scores[global_idx].item()),
                "source_path": item["source_path"],
                "modality": item["modality"],
                "chunk_index": item["chunk_index"],
                "page_index": item["page_index"],
                "preview": item["preview"],
                "content": item["content"],
            }
        )

    print("=" * 80)
    print("RAG Query Results")
    print("=" * 80)
    print(f"KB: {kb_dir}")
    if args.query_text:
        print(f"Query(text): {args.query_text}")
    if args.query_image:
        print(f"Query(image): {Path(args.query_image).resolve()}")
    print("\nTop reranked:")
    for r in reranked_results:
        loc = (
            f"chunk={r['chunk_index']}"
            if r["chunk_index"] is not None
            else f"page={r['page_index']}"
        )
        print(
            f"  {r['rank']}. score={r['rerank_score']:.4f} retrieve={r['retrieve_score']:.4f} "
            f"[{r['modality']}] {r['source_path']} ({loc})"
        )
        print(f"     {r['preview']}")

    output = {
        "kb_dir": str(kb_dir),
        "query": query_obj,
        "top_k_retrieve": args.top_k_retrieve,
        "top_k_rerank": args.top_k_rerank,
        "results": reranked_results,
    }

    if args.json_output:
        out_path = Path(args.json_output).resolve()
    else:
        history_dir = Path(args.query_history_dir).resolve()
        history_dir.mkdir(parents=True, exist_ok=True)
        if args.query_topic:
            topic = args.query_topic.strip().replace(" ", "-")
            topic = topic.replace(".json", "")
            file_name = f"{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}-{topic}.json"
        else:
            file_name = f"{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}.json"
        out_path = history_dir / file_name

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[OK] JSON saved to: {out_path}")


def sample_text_queries(args: argparse.Namespace) -> None:
    source_dir = Path(args.source_dir).resolve()
    txt_files = [p for p in source_dir.glob("*.txt") if p.is_file()]
    if len(txt_files) < args.file_count:
        raise ValueError("Not enough text files for sampling")

    rng = random.Random(args.seed)
    picked_files = rng.sample(txt_files, args.file_count)

    samples: list[dict[str, Any]] = []
    for fp in picked_files:
        text = fp.read_text(encoding="utf-8", errors="ignore")
        chunks = chunk_text(text, args.chunk_size, args.chunk_overlap)
        if not chunks:
            continue
        picked_chunk = rng.choice(chunks)
        query = picked_chunk[: args.query_chars].replace("\n", " ")
        samples.append(
            {
                "source_path": str(fp.resolve()),
                "query_text": query,
                "chunk_preview": picked_chunk[:220].replace("\n", " "),
            }
        )

    print(json.dumps(samples, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Local multimodal RAG with Qwen3 embedding + reranker"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build local KB")
    p_build.add_argument("--source-dir", required=True)
    p_build.add_argument(
        "--kb-root", default=str(REPO_ROOT / "RAG" / "02_rag_retrieved")
    )
    p_build.add_argument("--kb-name", default="")
    p_build.add_argument(
        "--embedding-model", default=str(REPO_ROOT / "models" / "Qwen3-VL-Embedding-2B")
    )
    p_build.add_argument(
        "--reranker-model", default=str(REPO_ROOT / "models" / "Qwen3-VL-Reranker-2B")
    )
    p_build.add_argument("--attn-implementation", default="flash_attention_2")
    p_build.add_argument("--instruction", default="Represent the user's input")
    p_build.add_argument("--chunk-size", type=int, default=400)
    p_build.add_argument("--chunk-overlap", type=int, default=80)
    p_build.add_argument("--batch-size", type=int, default=8)
    p_build.set_defaults(func=build_kb)

    p_query = sub.add_parser("query", help="Query local KB")
    p_query.add_argument("--kb-dir", required=True)
    p_query.add_argument("--query-text", default="")
    p_query.add_argument("--query-image", default="")
    p_query.add_argument(
        "--embedding-model", default=str(REPO_ROOT / "models" / "Qwen3-VL-Embedding-2B")
    )
    p_query.add_argument(
        "--reranker-model", default=str(REPO_ROOT / "models" / "Qwen3-VL-Reranker-2B")
    )
    p_query.add_argument("--attn-implementation", default="flash_attention_2")
    p_query.add_argument(
        "--instruction", default="Retrieve information relevant to the query"
    )
    p_query.add_argument(
        "--rerank-instruction",
        default="Given a query, retrieve candidates that are relevant to the query.",
    )
    p_query.add_argument("--top-k-retrieve", type=int, default=20)
    p_query.add_argument("--top-k-rerank", type=int, default=5)
    p_query.add_argument("--json-output", default="")
    p_query.add_argument(
        "--query-history-dir",
        default=str(REPO_ROOT / "RAG" / "03_query_history"),
    )
    p_query.add_argument("--query-topic", default="")
    p_query.set_defaults(func=query_kb)

    p_sample = sub.add_parser(
        "sample-queries", help="Sample random text snippets as queries"
    )
    p_sample.add_argument("--source-dir", required=True)
    p_sample.add_argument("--file-count", type=int, default=3)
    p_sample.add_argument("--seed", type=int, default=20260222)
    p_sample.add_argument("--chunk-size", type=int, default=400)
    p_sample.add_argument("--chunk-overlap", type=int, default=80)
    p_sample.add_argument("--query-chars", type=int, default=80)
    p_sample.set_defaults(func=sample_text_queries)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
