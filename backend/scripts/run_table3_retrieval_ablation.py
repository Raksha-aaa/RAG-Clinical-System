import os
import sys
import time
import json
import math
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
from app.rag_pipeline import get_vector_store, get_embedding_model, get_bm25_index
from app.retrievers import (
    DenseRetriever,
    ReciprocalRankFusion,
    CrossEncoderReranker,
    EvidenceDeduplicator,
    get_cross_encoder_model
)
from app.clinical_understanding import ClinicalEntityExtractor, ClinicalQueryExpander
from app.router import MultiRAGRouter

def compute_metrics(retrieved_indices, gt_indices):
    """
    Computes Recall@5, Recall@10, Precision@5, MRR, and NDCG@10.
    """
    if not gt_indices:
        return {
            "recall@5": 0.0,
            "recall@10": 0.0,
            "precision@5": 1.0 if len(retrieved_indices) == 0 else 0.0,
            "mrr": 0.0,
            "ndcg@10": 0.0,
            "is_negative": True
        }

    gt_set = set(gt_indices)
    ret_5 = retrieved_indices[:5]
    ret_10 = retrieved_indices[:10]

    # Recall@5 and Recall@10
    hits_5 = len(gt_set.intersection(ret_5))
    hits_10 = len(gt_set.intersection(ret_10))
    recall_5 = hits_5 / len(gt_set)
    recall_10 = hits_10 / len(gt_set)

    # Precision@5
    precision_5 = hits_5 / 5.0

    # MRR (Mean Reciprocal Rank over top-10)
    mrr = 0.0
    for rank, idx in enumerate(ret_10, 1):
        if idx in gt_set:
            mrr = 1.0 / rank
            break

    # NDCG@10 (Binary relevance: 1 if in gt_set else 0)
    dcg_10 = 0.0
    for rank, idx in enumerate(ret_10, 1):
        if idx in gt_set:
            dcg_10 += 1.0 / math.log2(rank + 1)

    idcg_10 = 0.0
    ideal_hits = min(len(gt_set), 10)
    for rank in range(1, ideal_hits + 1):
        idcg_10 += 1.0 / math.log2(rank + 1)

    ndcg_10 = (dcg_10 / idcg_10) if idcg_10 > 0 else 0.0

    return {
        "recall@5": recall_5,
        "recall@10": recall_10,
        "precision@5": precision_5,
        "mrr": mrr,
        "ndcg@10": ndcg_10,
        "is_negative": False
    }

def run_retrieval_ablation():
    with open("eval_benchmark.json", "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    # Warm up models
    print("Warming up models...")
    index, metadata, embeddings_array = get_vector_store()
    embedder = get_embedding_model()
    bm25 = get_bm25_index()
    cross_encoder = get_cross_encoder_model()
    
    # Warm-up encode
    _ = embedder.encode(["Warmup clinical query"])
    _ = cross_encoder.predict([("Warmup query", "Warmup passage")])
    print(f"Index loaded: {index.ntotal} vectors, {len(metadata)} metadata entries.")

    candidate_all_indices = list(range(len(metadata)))

    configurations = [
        "Direct LLM",
        "FAISS only",
        "BM25 only",
        "Hybrid",
        "Hybrid + RRF",
        "Hybrid + Reranker",
        "Full System"
    ]

    results_by_config = {cfg: [] for cfg in configurations}
    latencies_by_config = {cfg: [] for cfg in configurations}

    N_RUNS = 3

    for q_num, item in enumerate(benchmark, 1):
        qid = item["id"]
        query = item["query"]
        gt = item["ground_truth_indices"]

        # -------------------------------------------------------------
        # Config 1: Direct LLM (No retrieval)
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        t1 = time.perf_counter()
        lat_ms = (t1 - t0) * 1000.0
        results_by_config["Direct LLM"].append(compute_metrics([], gt))
        latencies_by_config["Direct LLM"].append(lat_ms)

        # -------------------------------------------------------------
        # Config 2: FAISS only (Dense retrieval)
        # -------------------------------------------------------------
        lats = []
        for _ in range(N_RUNS):
            t0 = time.perf_counter()
            q_vec = embedder.encode([query])
            q_vec = np.array(q_vec).astype("float32")
            faiss.normalize_L2(q_vec)
            dense_res = DenseRetriever.search(
                query_vector=q_vec,
                faiss_index=index,
                embeddings_array=embeddings_array,
                filtered_indices=candidate_all_indices,
                top_k=10
            )
            t1 = time.perf_counter()
            lats.append((t1 - t0) * 1000.0)
        ret_indices = [idx for idx, sc in dense_res]
        results_by_config["FAISS only"].append(compute_metrics(ret_indices, gt))
        latencies_by_config["FAISS only"].append(float(np.mean(lats)))

        # -------------------------------------------------------------
        # Config 3: BM25 only (Lexical retrieval)
        # -------------------------------------------------------------
        lats = []
        for _ in range(N_RUNS):
            t0 = time.perf_counter()
            bm25_res = bm25.search(query, candidate_indices=candidate_all_indices, top_k=10)
            t1 = time.perf_counter()
            lats.append((t1 - t0) * 1000.0)
        ret_indices = [idx for idx, sc in bm25_res]
        results_by_config["BM25 only"].append(compute_metrics(ret_indices, gt))
        latencies_by_config["BM25 only"].append(float(np.mean(lats)))

        # -------------------------------------------------------------
        # Config 4: Hybrid (Linear Score Combination)
        # -------------------------------------------------------------
        lats = []
        for _ in range(N_RUNS):
            t0 = time.perf_counter()
            q_vec = embedder.encode([query])
            q_vec = np.array(q_vec).astype("float32")
            faiss.normalize_L2(q_vec)
            d_res = DenseRetriever.search(
                query_vector=q_vec,
                faiss_index=index,
                embeddings_array=embeddings_array,
                filtered_indices=candidate_all_indices,
                top_k=len(candidate_all_indices)
            )
            b_res = bm25.search(query, candidate_indices=candidate_all_indices, top_k=len(candidate_all_indices))
            
            d_dict = {idx: sc for idx, sc in d_res}
            b_dict = {idx: sc for idx, sc in b_res}
            
            max_d = max(d_dict.values()) if d_dict else 1.0
            min_d = min(d_dict.values()) if d_dict else 0.0
            range_d = max_d - min_d if max_d > min_d else 1.0
            
            max_b = max(b_dict.values()) if b_dict else 1.0
            min_b = min(b_dict.values()) if b_dict else 0.0
            range_b = max_b - min_b if max_b > min_b else 1.0
            
            hybrid_scores = {}
            for idx in candidate_all_indices:
                norm_d = (d_dict.get(idx, 0.0) - min_d) / range_d
                norm_b = (b_dict.get(idx, 0.0) - min_b) / range_b
                hybrid_scores[idx] = 0.5 * norm_d + 0.5 * norm_b
                
            sorted_hybrid = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:10]
            t1 = time.perf_counter()
            lats.append((t1 - t0) * 1000.0)
            
        ret_indices = [idx for idx, sc in sorted_hybrid]
        results_by_config["Hybrid"].append(compute_metrics(ret_indices, gt))
        latencies_by_config["Hybrid"].append(float(np.mean(lats)))

        # -------------------------------------------------------------
        # Config 5: Hybrid + RRF (Reciprocal Rank Fusion k=60, no reranking)
        # -------------------------------------------------------------
        lats = []
        for _ in range(N_RUNS):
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
            b_res = bm25.search(query, candidate_indices=candidate_all_indices, top_k=RAG_BM25_TOP_K)
            fused = ReciprocalRankFusion.fuse(
                dense_results=d_res,
                bm25_results=b_res,
                k=RAG_RRF_K,
                top_k=10,
                dense_weight=1.0,
                bm25_weight=1.0
            )
            t1 = time.perf_counter()
            lats.append((t1 - t0) * 1000.0)
            
        ret_indices = [c["chunk_index"] for c in fused]
        results_by_config["Hybrid + RRF"].append(compute_metrics(ret_indices, gt))
        latencies_by_config["Hybrid + RRF"].append(float(np.mean(lats)))

        # -------------------------------------------------------------
        # Config 6: Hybrid + Reranker (RRF + Cross-Encoder, without clinical boosts)
        # -------------------------------------------------------------
        lats = []
        for _ in range(N_RUNS):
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
            b_res = bm25.search(query, candidate_indices=candidate_all_indices, top_k=RAG_BM25_TOP_K)
            fused = ReciprocalRankFusion.fuse(
                dense_results=d_res,
                bm25_results=b_res,
                k=RAG_RRF_K,
                top_k=RAG_RRF_TOP_K,
                dense_weight=1.0,
                bm25_weight=1.0
            )
            pairs = [[query, metadata[c["chunk_index"]].get("contextualized_text") or metadata[c["chunk_index"]]["text"]] for c in fused]
            if pairs:
                ce_scores = cross_encoder.predict(pairs)
                cand_indices = [c["chunk_index"] for c in fused]
                ranked = sorted(zip(cand_indices, ce_scores), key=lambda x: x[1], reverse=True)[:10]
            else:
                ranked = []
            t1 = time.perf_counter()
            lats.append((t1 - t0) * 1000.0)
            
        ret_indices = [idx for idx, sc in ranked]
        results_by_config["Hybrid + Reranker"].append(compute_metrics(ret_indices, gt))
        latencies_by_config["Hybrid + Reranker"].append(float(np.mean(lats)))

        # -------------------------------------------------------------
        # Config 7: Full System (Query Understanding + Router + RRF + CE with Section Boost & Authority + Deduplication)
        # -------------------------------------------------------------
        lats = []
        for _ in range(N_RUNS):
            t0 = time.perf_counter()
            entities = ClinicalEntityExtractor.extract_entities(query)
            query_variants = ClinicalQueryExpander.expand_query(query, entities) if RAG_ENABLE_QUERY_REWRITE else [query]
            
            routing = MultiRAGRouter.route_query(query, entities)
            dw = routing["dense_weight"]
            bw = routing["bm25_weight"]
            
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
            
            bm25_map = {}
            for c_idx, score in bm25.search(query, candidate_indices=candidate_all_indices, top_k=RAG_BM25_TOP_K):
                bm25_map[c_idx] = max(bm25_map.get(c_idx, 0.0), score)
            for v in query_variants[1:]:
                for c_idx, score in bm25.search(v, candidate_indices=candidate_all_indices, top_k=RAG_BM25_TOP_K // 2):
                    bm25_map[c_idx] = max(bm25_map.get(c_idx, 0.0), score * 0.85)
            b_res = sorted(list(bm25_map.items()), key=lambda x: x[1], reverse=True)[:RAG_BM25_TOP_K]
            
            fused = ReciprocalRankFusion.fuse(
                dense_results=d_res,
                bm25_results=b_res,
                k=RAG_RRF_K,
                top_k=RAG_RRF_TOP_K,
                dense_weight=dw,
                bm25_weight=bw
            )
            
            # CrossEncoder with clinical boosts
            reranked_chunks = CrossEncoderReranker.rerank(
                query=query,
                candidates=fused,
                chunks_metadata=metadata,
                top_k=RAG_RERANK_TOP_K * 2
            )
            
            # Deduplication
            top_chunks = EvidenceDeduplicator.deduplicate(
                chunks=reranked_chunks,
                similarity_threshold=0.82,
                max_chunks=10
            )
            t1 = time.perf_counter()
            lats.append((t1 - t0) * 1000.0)
            
        ret_indices = []
        for c in top_chunks:
            # find index in metadata
            c_text = c.get("text")
            for idx_m, m in enumerate(metadata):
                if m.get("text") == c_text and m.get("document_id") == c.get("document_id"):
                    ret_indices.append(idx_m)
                    break
        results_by_config["Full System"].append(compute_metrics(ret_indices, gt))
        latencies_by_config["Full System"].append(float(np.mean(lats)))

        if q_num % 5 == 0 or q_num == len(benchmark):
            print(f"Evaluated {q_num}/{len(benchmark)} queries...")

    # Compute Table 3 Aggregates across positive queries (N=23) where ground truth exists
    table3_summary = {}
    print("\n" + "="*80)
    print("TABLE 3: RETRIEVAL PERFORMANCE ACROSS ABLATION CONFIGURATIONS (N=23 Relevant Queries)")
    print("="*80)
    print(f"{'System':<20} | {'Recall@5':<9} | {'Recall@10':<9} | {'Precision@5':<11} | {'MRR':<8} | {'NDCG@10':<8} | {'Latency (ms)':<12}")
    print("-" * 88)

    for cfg in configurations:
        m_list = results_by_config[cfg]
        lats = latencies_by_config[cfg]
        
        pos_metrics = [m for m in m_list if not m.get("is_negative")]
        
        mean_r5 = np.mean([m["recall@5"] for m in pos_metrics])
        mean_r10 = np.mean([m["recall@10"] for m in pos_metrics])
        mean_p5 = np.mean([m["precision@5"] for m in pos_metrics])
        mean_mrr = np.mean([m["mrr"] for m in pos_metrics])
        mean_ndcg10 = np.mean([m["ndcg@10"] for m in pos_metrics])
        mean_lat = np.mean(lats)
        std_lat = np.std(lats)

        table3_summary[cfg] = {
            "Recall@5": round(float(mean_r5), 4),
            "Recall@10": round(float(mean_r10), 4),
            "Precision@5": round(float(mean_p5), 4),
            "MRR": round(float(mean_mrr), 4),
            "NDCG@10": round(float(mean_ndcg10), 4),
            "Latency_mean_ms": round(float(mean_lat), 2),
            "Latency_std_ms": round(float(std_lat), 2)
        }

        print(f"{cfg:<20} | {mean_r5:<9.4f} | {mean_r10:<9.4f} | {mean_p5:<11.4f} | {mean_mrr:<8.4f} | {mean_ndcg10:<8.4f} | {mean_lat:<6.1f} ± {std_lat:<4.1f}")

    with open("table3_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "summary": table3_summary,
            "raw_results_by_config": results_by_config,
            "latencies_by_config": latencies_by_config
        }, f, indent=2)

    print("\nSaved raw Table 3 results to table3_results.json")

if __name__ == "__main__":
    run_retrieval_ablation()
