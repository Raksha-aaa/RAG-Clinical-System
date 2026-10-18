import os
import sys
import time
import json
import numpy as np
import faiss

# Ensure backend root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import (
    RAG_DENSE_TOP_K,
    RAG_BM25_TOP_K,
    RAG_RRF_TOP_K,
    RAG_RRF_K,
    RAG_RERANK_TOP_K,
    RAG_ENABLE_QUERY_REWRITE
)
from app.rag_pipeline import (
    get_vector_store,
    get_embedding_model,
    get_bm25_index,
    generate_mock_answer
)
from app.retrievers import (
    DenseRetriever,
    ReciprocalRankFusion,
    CrossEncoderReranker,
    EvidenceDeduplicator,
    get_cross_encoder_model
)
from app.clinical_understanding import ClinicalEntityExtractor, ClinicalQueryExpander
from app.router import MultiRAGRouter
from app.nli_validator import validate_response_with_nli

def run_latency_breakdown():
    with open("eval_benchmark.json", "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    print("Warming up models for latency measurement...")
    index, metadata, embeddings_array = get_vector_store()
    embedder = get_embedding_model()
    bm25 = get_bm25_index()
    cross_encoder = get_cross_encoder_model()

    # Warmup runs
    _ = embedder.encode(["Warmup query"])
    _ = cross_encoder.predict([("Warmup query", "Warmup premise")])
    _ = validate_response_with_nli("Warmup sentence.", metadata[:2], embedder, cross_encoder)

    candidate_all_indices = list(range(len(metadata)))

    components = [
        "Entity Extraction",
        "Dense Retrieval",
        "BM25 Retrieval",
        "RRF Fusion",
        "Cross-Encoder Reranking",
        "Evidence Deduplication",
        "LLM Generation",
        "NLI Verification"
    ]

    latencies = {c: [] for c in components}
    total_pipeline_latencies = []

    N_ITERATIONS = 5

    print(f"Profiling {len(benchmark)} queries with {N_ITERATIONS} iterations each...")

    for item in benchmark:
        query = item["query"]

        for _ in range(N_ITERATIONS):
            t_total_start = time.perf_counter()

            # 1. Entity Extraction
            t0 = time.perf_counter()
            entities = ClinicalEntityExtractor.extract_entities(query)
            query_variants = ClinicalQueryExpander.expand_query(query, entities) if RAG_ENABLE_QUERY_REWRITE else [query]
            t1 = time.perf_counter()
            latencies["Entity Extraction"].append((t1 - t0) * 1000.0)

            # Routing
            routing = MultiRAGRouter.route_query(query, entities)
            dw = routing["dense_weight"]
            bw = routing["bm25_weight"]

            # 2. Dense Retrieval
            t0 = time.perf_counter()
            q_vec = embedder.encode([query])
            q_vec = np.array(q_vec).astype("float32")
            faiss.normalize_L2(q_vec)
            d_res = DenseRetriever.search(
                query_vector=q_vec,
                faiss_index=index,
                embeddings_array=embeddings_array,
                filtered_indices=candidate_all_indices,
                top_k=RAG_DENSE_TOP_K
            )
            t1 = time.perf_counter()
            latencies["Dense Retrieval"].append((t1 - t0) * 1000.0)

            # 3. BM25 Retrieval
            t0 = time.perf_counter()
            bm25_map = {}
            for c_idx, score in bm25.search(query, candidate_indices=candidate_all_indices, top_k=RAG_BM25_TOP_K):
                bm25_map[c_idx] = max(bm25_map.get(c_idx, 0.0), score)
            for v in query_variants[1:]:
                for c_idx, score in bm25.search(v, candidate_indices=candidate_all_indices, top_k=RAG_BM25_TOP_K // 2):
                    bm25_map[c_idx] = max(bm25_map.get(c_idx, 0.0), score * 0.85)
            b_res = sorted(list(bm25_map.items()), key=lambda x: x[1], reverse=True)[:RAG_BM25_TOP_K]
            t1 = time.perf_counter()
            latencies["BM25 Retrieval"].append((t1 - t0) * 1000.0)

            # 4. RRF Fusion
            t0 = time.perf_counter()
            fused = ReciprocalRankFusion.fuse(
                dense_results=d_res,
                bm25_results=b_res,
                k=RAG_RRF_K,
                top_k=RAG_RRF_TOP_K,
                dense_weight=dw,
                bm25_weight=bw
            )
            t1 = time.perf_counter()
            latencies["RRF Fusion"].append((t1 - t0) * 1000.0)

            # 5. Cross-Encoder Reranking
            t0 = time.perf_counter()
            reranked_chunks = CrossEncoderReranker.rerank(
                query=query,
                candidates=fused,
                chunks_metadata=metadata,
                top_k=RAG_RERANK_TOP_K * 2
            )
            t1 = time.perf_counter()
            latencies["Cross-Encoder Reranking"].append((t1 - t0) * 1000.0)

            # 6. Evidence Deduplication
            t0 = time.perf_counter()
            top_chunks = EvidenceDeduplicator.deduplicate(
                chunks=reranked_chunks,
                similarity_threshold=0.82,
                max_chunks=5
            )
            t1 = time.perf_counter()
            latencies["Evidence Deduplication"].append((t1 - t0) * 1000.0)

            # 7. LLM Generation
            t0 = time.perf_counter()
            answer = generate_mock_answer(query, top_chunks)
            t1 = time.perf_counter()
            latencies["LLM Generation"].append((t1 - t0) * 1000.0)

            # 8. NLI Verification
            t0 = time.perf_counter()
            nli_res = validate_response_with_nli(
                answer=answer,
                context_chunks=top_chunks,
                embedder=embedder,
                cross_encoder=cross_encoder
            )
            t1 = time.perf_counter()
            latencies["NLI Verification"].append((t1 - t0) * 1000.0)

            t_total_end = time.perf_counter()
            total_pipeline_latencies.append((t_total_end - t_total_start) * 1000.0)

    summary = {}
    print("\n" + "="*50)
    print("TABLE 6: LATENCY BREAKDOWN (ms)")
    print("="*50)
    print(f"{'Pipeline Component':<28} | {'Latency (ms)':<15}")
    print("-" * 50)

    sum_of_means = 0.0
    for comp in components:
        mean_l = float(np.mean(latencies[comp]))
        std_l = float(np.std(latencies[comp]))
        median_l = float(np.median(latencies[comp]))
        sum_of_means += mean_l
        summary[comp] = {
            "mean_ms": round(mean_l, 2),
            "std_ms": round(std_l, 2),
            "median_ms": round(median_l, 2)
        }
        print(f"{comp:<28} | {mean_l:<6.2f} ± {std_l:<5.2f}")

    total_mean = float(np.mean(total_pipeline_latencies))
    total_std = float(np.std(total_pipeline_latencies))
    summary["Total"] = {
        "mean_ms": round(total_mean, 2),
        "std_ms": round(total_std, 2),
        "sum_of_means_ms": round(sum_of_means, 2)
    }
    print("-" * 50)
    print(f"{'Total':<28} | {total_mean:<6.2f} ± {total_std:<5.2f}")

    with open("table6_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "summary": summary,
            "raw_latencies": latencies,
            "total_latencies": total_pipeline_latencies
        }, f, indent=2)

    print("\nSaved raw Table 6 results to table6_results.json")

if __name__ == "__main__":
    run_latency_breakdown()
