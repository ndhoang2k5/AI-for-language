import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import requests
from tqdm import tqdm


CACHE_DIR = Path(".cache")
FALLBACK_ANSWER = "Tôi không có đủ dữ liệu để trả lời"


def read_lines(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def write_lines(path: Path, lines: list[str]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def post_json_with_retries(
    url: str,
    payload: dict[str, Any],
    timeout: int,
    retries: int,
    backoff: list[int] | None = None,
) -> dict[str, Any]:
    backoff = backoff or [10, 30, 60]
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last_error = exc
            if attempt >= retries:
                break
            wait_s = backoff[min(attempt, len(backoff) - 1)]
            print(
                f"Request failed for {url} "
                f"(attempt {attempt + 1}/{retries + 1}): {exc}. "
                f"Retrying in {wait_s}s..."
            )
            time.sleep(wait_s)
    raise RuntimeError(f"Request failed after {retries + 1} attempts: {url}") from last_error


def normalize_text(text: str) -> str:
    cleaned = text.replace("\n", " ").strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def enforce_answer(answer: str, context: str) -> str:
    if not answer:
        return FALLBACK_ANSWER

    norm_ctx = normalize_text(context)

    for raw_line in answer.splitlines():
        line = raw_line.strip().strip("\"'")
        if not line:
            continue
        if FALLBACK_ANSWER in line:
            return FALLBACK_ANSWER

        norm_line = normalize_text(line)

        if norm_line in norm_ctx:
            return line

        words = norm_line.split()
        if words:
            ctx_words = set(norm_ctx.split())
            matched = sum(1 for w in words if w in ctx_words)
            if matched / len(words) >= 0.6:
                return line

    first_line = answer.splitlines()[0].strip().strip("\"'")
    if first_line and FALLBACK_ANSWER not in first_line:
        return first_line

    return FALLBACK_ANSWER


def call_embed_documents(
    base_url: str,
    documents: list[dict[str, Any]],
    max_tokens: int,
    overlap: int,
    batch_size: int,
    timeout: int,
    retries: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    url = base_url.rstrip("/") + "/embed_documents"
    payload = {
        "documents": documents,
        "max_tokens": max_tokens,
        "overlap": overlap,
        "batch_size": batch_size,
    }
    data = post_json_with_retries(url, payload, timeout=timeout, retries=retries)
    embeddings = np.array(data.get("embeddings", []), dtype=np.float32)
    passages = data.get("passages", [])
    return embeddings, passages


def call_embed_query(
    base_url: str,
    query: str,
    max_tokens: int,
    timeout: int,
    retries: int,
) -> np.ndarray:
    url = base_url.rstrip("/") + "/embed_query"
    payload = {
        "query": query,
        "max_tokens": max_tokens,
    }
    data = post_json_with_retries(url, payload, timeout=timeout, retries=retries)
    embedding = np.array(data.get("embedding", []), dtype=np.float32)
    return embedding.reshape(1, -1)


def load_or_build_index(
    knowledge_path: Path,
    embed_api_base: str,
    max_tokens: int,
    overlap: int,
    batch_size: int,
    timeout: int,
    retries: int,
    validate_api_base: bool,
) -> tuple[faiss.IndexFlatIP, list[dict[str, Any]]]:
    CACHE_DIR.mkdir(exist_ok=True)
    meta_path = CACHE_DIR / "embeddings_meta.json"
    emb_path = CACHE_DIR / "embeddings.npy"
    passages_path = CACHE_DIR / "passages.jsonl"

    cache_ok = False
    if meta_path.exists() and emb_path.exists() and passages_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        source_mtime = knowledge_path.stat().st_mtime
        source_mtime_ns = knowledge_path.stat().st_mtime_ns
        source_size = knowledge_path.stat().st_size
        api_matches = (
            meta.get("embed_api_base") == embed_api_base
            or not validate_api_base
        )
        if (
            api_matches
            and meta.get("max_tokens") == max_tokens
            and meta.get("overlap") == overlap
            and meta.get("source_mtime") == source_mtime
            and meta.get("source_mtime_ns") == source_mtime_ns
            and meta.get("source_size") == source_size
        ):
            cache_ok = True

    if cache_ok:
        if not validate_api_base and meta.get("embed_api_base") != embed_api_base:
            print(
                "Reusing embedding cache despite API URL change. "
                "This is safe only if the embedding model is unchanged."
            )
        print("Loading knowledge index from cache...")
        embeddings = np.load(emb_path)
        passages = []
        with passages_path.open("r", encoding="utf-8") as f:
            for line in f:
                passages.append(json.loads(line))
    else:
        print(f"Embedding {knowledge_path} ...")
        with knowledge_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        embeddings, passages = call_embed_documents(
            embed_api_base,
            data,
            max_tokens=max_tokens,
            overlap=overlap,
            batch_size=batch_size,
            timeout=timeout,
            retries=retries,
        )

        np.save(emb_path, embeddings)
        with passages_path.open("w", encoding="utf-8") as f:
            for p in passages:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        meta = {
            "embed_api_base": embed_api_base,
            "max_tokens": max_tokens,
            "overlap": overlap,
            "batch_size": batch_size,
            "source_mtime": knowledge_path.stat().st_mtime,
            "source_mtime_ns": knowledge_path.stat().st_mtime_ns,
            "source_size": knowledge_path.stat().st_size,
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f)
        print(f"Embedded {len(passages)} passages, index saved to cache.")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, passages


def retrieve(
    query: str,
    index: faiss.IndexFlatIP,
    passages: list[dict[str, Any]],
    top_k: int,
    max_tokens: int,
    embed_api_base: str,
    timeout: int,
    retries: int,
    score_threshold: float = 0.3,
) -> list[dict[str, Any]]:
    emb = call_embed_query(
        embed_api_base,
        query,
        max_tokens=max_tokens,
        timeout=timeout,
        retries=retries,
    )
    scores, idx = index.search(emb, top_k)

    results = []
    for score, i in zip(scores[0].tolist(), idx[0].tolist()):
        if score >= score_threshold:
            results.append({**passages[i], "score": score})

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def call_qwen_api(
    base_url: str,
    question: str,
    context: str,
    max_new_tokens: int,
    temperature: float,
    timeout: int,
    retries: int,
) -> str:
    url = base_url.rstrip("/") + "/generate"
    payload = {
        "question": question,
        "context": context,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
    }
    data = post_json_with_retries(url, payload, timeout=timeout, retries=retries)
    return data.get("answer", "").strip()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="RAG pipeline for Vietnamese QA")
    parser.add_argument("--data_dir", default="data", help="Data directory")
    parser.add_argument(
        "--knowledge_file",
        default="preprocess/knowledge_resource.json",
        help="Knowledge JSON path",
    )
    parser.add_argument("--api", required=True, help="Base URL of API server")
    parser.add_argument(
        "--split", default="test", choices=["train", "test"], help="Which split to run"
    )
    parser.add_argument("--top_k", type=int, default=5, help="Top-k passages to retrieve")
    parser.add_argument(
        "--score_threshold",
        type=float,
        default=0.3,
        help="Min cosine similarity score để giữ một passage (0.0 = không lọc)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Số câu hỏi tối đa (0 = tất cả)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Reader temperature")
    parser.add_argument("--chat", action="store_true", help="Chat mode")
    parser.add_argument("--evidence", action="store_true", help="Ghi evidence_output.txt")
    parser.add_argument(
        "--output_path",
        default="system_output.txt",
        help="Path for generated answers",
    )
    parser.add_argument(
        "--evidence_path",
        default="evidence_output.txt",
        help="Path for retrieval evidence JSONL",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output/evidence files",
    )
    parser.add_argument(
        "--embed_documents_timeout",
        type=int,
        default=1800,
        help="Timeout in seconds for the full knowledge embedding request",
    )
    parser.add_argument(
        "--embed_query_timeout",
        type=int,
        default=300,
        help="Timeout in seconds for each query embedding request",
    )
    parser.add_argument(
        "--generate_timeout",
        type=int,
        default=600,
        help="Timeout in seconds for each answer generation request",
    )
    parser.add_argument(
        "--request_retries",
        type=int,
        default=3,
        help="Number of retries after the initial API request fails",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent question workers. Start with 1; use 2 only after calibration.",
    )
    parser.add_argument(
        "--reuse_embedding_cache_across_api",
        action="store_true",
        help=(
            "Reuse the document embedding cache even if --api changed. "
            "Use only when the same embedding model is behind the new URL."
        ),
    )
    args = parser.parse_args()

    knowledge_path = Path(args.knowledge_file)
    data_dir = Path(args.data_dir)

    api_base = args.api
    max_tokens = 256
    overlap = 32
    batch_size = 16
    max_new_tokens = 256

    index, passages = load_or_build_index(
        knowledge_path,
        api_base,
        max_tokens=max_tokens,
        overlap=overlap,
        batch_size=batch_size,
        timeout=args.embed_documents_timeout,
        retries=args.request_retries,
        validate_api_base=not args.reuse_embedding_cache_across_api,
    )

    def run_one(question: str) -> tuple[str, list[dict[str, Any]]]:
        hits = retrieve(
            question,
            index,
            passages,
            top_k=args.top_k,
            max_tokens=max_tokens,
            embed_api_base=api_base,
            timeout=args.embed_query_timeout,
            retries=args.request_retries,
            score_threshold=args.score_threshold,
        )
        context = "\n\n".join([h["text"] for h in hits])

        answer = call_qwen_api(
            api_base,
            question,
            context,
            max_new_tokens=max_new_tokens,
            temperature=args.temperature,
            timeout=args.generate_timeout,
            retries=args.request_retries,
        )
        answer = enforce_answer(answer, context)
        return answer, hits

    if args.chat:
        print("Chat mode. Type 'exit' to quit.")
        while True:
            q = input("Q> ").strip()
            if not q or q.lower() == "exit":
                break
            answer, _ = run_one(q)
            print("A>", answer)
        return

    split_dir = data_dir / args.split
    questions = read_lines(split_dir / "questions.txt")
    if args.limit and args.limit > 0:
        questions = questions[: args.limit]

    output_path = Path(args.output_path)
    evidence_path = Path(args.evidence_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.evidence:
        evidence_path.parent.mkdir(parents=True, exist_ok=True)

    resume_count = 0
    if args.resume:
        resume_count = count_lines(output_path)
        if args.evidence:
            evidence_count = count_lines(evidence_path)
            if evidence_count != resume_count:
                raise ValueError(
                    f"Cannot resume: {output_path} has {resume_count} lines but "
                    f"{evidence_path} has {evidence_count} lines"
                )
        if resume_count > len(questions):
            raise ValueError(
                f"Cannot resume: {output_path} has {resume_count} lines, "
                f"but this run only has {len(questions)} questions"
            )
    elif output_path.exists():
        output_path.unlink()
        if args.evidence and evidence_path.exists():
            evidence_path.unlink()

    output_mode = "a" if args.resume and resume_count else "w"
    evidence_mode = "a" if args.resume and resume_count else "w"

    pending_questions = questions[resume_count:]
    if not pending_questions:
        print(f"{output_path} already has {len(questions)} answers; nothing to do.")
        if args.evidence:
            print(f"{evidence_path} already has {len(questions)} evidence rows.")
        return

    if resume_count:
        print(f"Resuming from question {resume_count + 1}/{len(questions)}")

    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    def build_output(question: str) -> tuple[str, str | None]:
        answer, hits = run_one(question)
        if not args.evidence:
            return answer, None
        evidence = {
            "question": question,
            "top_k": args.top_k,
            "score_threshold": args.score_threshold,
            "hits": hits,
        }
        return answer, json.dumps(evidence, ensure_ascii=False)

    with output_path.open(output_mode, encoding="utf-8", buffering=1) as out_f:
        evidence_f = (
            evidence_path.open(evidence_mode, encoding="utf-8", buffering=1)
            if args.evidence
            else None
        )
        try:
            with tqdm(
                desc="Answering",
                initial=resume_count,
                total=len(questions),
            ) as pbar:
                if args.workers == 1:
                    results = map(build_output, pending_questions)
                    for answer, evidence_line in results:
                        out_f.write(answer + "\n")
                        out_f.flush()
                        if evidence_f is not None and evidence_line is not None:
                            evidence_f.write(evidence_line + "\n")
                            evidence_f.flush()
                        pbar.update(1)
                else:
                    print(f"Using {args.workers} concurrent workers")
                    with ThreadPoolExecutor(max_workers=args.workers) as executor:
                        for answer, evidence_line in executor.map(
                            build_output,
                            pending_questions,
                        ):
                            out_f.write(answer + "\n")
                            out_f.flush()
                            if evidence_f is not None and evidence_line is not None:
                                evidence_f.write(evidence_line + "\n")
                                evidence_f.flush()
                            pbar.update(1)
        finally:
            if evidence_f is not None:
                evidence_f.close()

    print(f"Wrote {output_path}")
    if args.evidence:
        print(f"Wrote {evidence_path}")


if __name__ == "__main__":
    main()
