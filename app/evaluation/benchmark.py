import math
import re
import time
from typing import List, Dict, Any, Set, Optional
from collections import Counter
from app.database.connection import init_db
from app.ingestion.pipeline import IngestionPipeline
from app.vector_store.faiss_store import FaissVectorStore
from app.graph.engine import KnowledgeGraphEngine
from app.retrieval.hybrid import HybridGraphRAGRetriever
from app.core.logging import logger

class BM25Retriever:
    """Standard BM25 keyword baseline for comparison."""

    def __init__(self, corpus: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.doc_lens = [len(self._tokenize(d["text"])) for d in corpus]
        self.avg_dl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.df = Counter()
        self.doc_tfs = []

        for d in corpus:
            tokens = self._tokenize(d["text"])
            tf = Counter(tokens)
            self.doc_tfs.append(tf)
            for t in tf.keys():
                self.df[t] += 1

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        tokens = self._tokenize(query)
        scores = []
        n_docs = len(self.corpus)

        for i, doc in enumerate(self.corpus):
            score = 0.0
            tf_dict = self.doc_tfs[i]
            dl = self.doc_lens[i]

            for t in tokens:
                if t in tf_dict:
                    df = self.df[t]
                    idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                    tf = tf_dict[t]
                    term_score = idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * (dl / self.avg_dl)))
                    score += term_score

            scores.append((score, doc))

        scores.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in scores[:top_k] if score > 0]


class GraphRAGBenchmark:
    """
    Standardized, reproducible evaluation framework comparing:
    1. BM25 Baseline
    2. Vector-Only RAG
    3. Graph-Only Retrieval
    4. Hybrid GraphRAG
    """

    BENCHMARK_FACTS = [
        "Rahul collaborates with Priya.",
        "Priya works at Microsoft.",
        "Priya uses Python for machine learning.",
        "Microsoft develops Azure cloud platform."
    ]

    BENCHMARK_QUESTIONS = [
        {
            "id": "q1",
            "question": "Where does Priya work?",
            "hops": 1,
            "target_keywords": {"microsoft", "works"},
            "expected_entities": ["Priya", "Microsoft"]
        },
        {
            "id": "q2",
            "question": "Which technology does Priya use?",
            "hops": 1,
            "target_keywords": {"python"},
            "expected_entities": ["Priya", "Python"]
        },
        {
            "id": "q3",
            "question": "Who collaborates with Rahul?",
            "hops": 1,
            "target_keywords": {"priya", "collaborates"},
            "expected_entities": ["Rahul", "Priya"]
        },
        {
            "id": "q4",
            "question": "What cloud platform is associated with Priya's company?",
            "hops": 2,
            "target_keywords": {"azure", "microsoft"},
            "expected_entities": ["Priya", "Microsoft", "Azure"]
        },
        {
            "id": "q5",
            "question": "Which cloud service is linked to Rahul's collaborator?",
            "hops": 3,
            "target_keywords": {"azure", "microsoft", "priya"},
            "expected_entities": ["Rahul", "Priya", "Microsoft", "Azure"]
        }
    ]

    def __init__(self, user_id: Optional[str] = None):
        import uuid
        self.user_id = user_id or f"benchmark_{uuid.uuid4().hex[:8]}"
        init_db()
        self.pipeline = IngestionPipeline(user_id=self.user_id)
        self.vstore = FaissVectorStore(user_id=self.user_id)
        self.graph_engine = KnowledgeGraphEngine(user_id=self.user_id)
        self.hybrid = HybridGraphRAGRetriever(user_id=self.user_id)

    def setup_data(self):
        """Seeds benchmark facts."""
        for fact_text in self.BENCHMARK_FACTS:
            self.pipeline.ingest_chat(fact_text)

    def run_bm25(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        t0 = time.perf_counter()
        corpus = [{"id": str(i), "text": f} for i, f in enumerate(self.BENCHMARK_FACTS)]
        bm25 = BM25Retriever(corpus)
        hits = bm25.search(query, top_k=top_k)
        latency = (time.perf_counter() - t0) * 1000
        texts = [h["text"] for h in hits]
        return {"texts": texts, "latency_ms": latency}

    def run_vector_only(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        t0 = time.perf_counter()
        hits = self.vstore.search(query=query, top_k=top_k)
        latency = (time.perf_counter() - t0) * 1000
        texts = [h["text"] for h in hits]
        return {"texts": texts, "latency_ms": latency}

    def run_graph_only(self, query: str, max_depth: int = 2) -> Dict[str, Any]:
        from app.database.connection import get_db_session
        t0 = time.perf_counter()
        texts = []
        with get_db_session() as session:
            self.graph_engine.sync_from_db(session)
            entities = self.hybrid.extract_candidate_entities(query, session)
            if entities:
                trav = self.graph_engine.traverse([e.id for e in entities], session, max_depth=max_depth)
                texts = [f["statement"] for f in trav.get("supporting_facts", [])]
        latency = (time.perf_counter() - t0) * 1000
        return {"texts": texts, "latency_ms": latency}

    def run_hybrid(self, query: str, top_k: int = 3, max_hops: int = 2) -> Dict[str, Any]:
        t0 = time.perf_counter()
        res = self.hybrid.retrieve(query=query, top_k=top_k, max_hops=max_hops)
        latency = (time.perf_counter() - t0) * 1000
        texts = [f["statement"] for f in res["retrieved_facts"]]
        return {"texts": texts, "latency_ms": latency}

    def evaluate(self) -> Dict[str, Any]:
        """Evaluates all 4 approaches and calculates standard IR metrics."""
        self.setup_data()
        # Ensure stores are refreshed after data ingestion
        self.vstore.load()
        self.hybrid.vector_store.load()

        approaches = ["BM25", "Vector-Only", "Graph-Only", "Hybrid GraphRAG"]
        results = {a: {"latencies": [], "precisions": [], "recalls": [], "mrrs": [], "success": 0} for a in approaches}

        for q in self.BENCHMARK_QUESTIONS:
            query = q["question"]
            targets = q["target_keywords"]

            runs = {
                "BM25": self.run_bm25(query),
                "Vector-Only": self.run_vector_only(query),
                "Graph-Only": self.run_graph_only(query),
                "Hybrid GraphRAG": self.run_hybrid(query)
            }

            for name, out in runs.items():
                texts = out["texts"]
                results[name]["latencies"].append(out["latency_ms"])

                # Precision, Recall, MRR
                relevant_found = 0
                first_relevant_rank = 0

                for rank, txt in enumerate(texts, 1):
                    txt_lower = txt.lower()
                    if any(kw in txt_lower for kw in targets):
                        relevant_found += 1
                        if first_relevant_rank == 0:
                            first_relevant_rank = rank

                p = relevant_found / len(texts) if texts else 0.0
                r = relevant_found / len(targets)
                mrr = 1.0 / first_relevant_rank if first_relevant_rank > 0 else 0.0

                results[name]["precisions"].append(min(p, 1.0))
                results[name]["recalls"].append(min(r, 1.0))
                results[name]["mrrs"].append(mrr)
                if relevant_found > 0:
                    results[name]["success"] += 1

        summary = {}
        n_queries = len(self.BENCHMARK_QUESTIONS)
        for a in approaches:
            summary[a] = {
                "Avg Latency (ms)": round(sum(results[a]["latencies"]) / n_queries, 2),
                "Precision@K": round(sum(results[a]["precisions"]) / n_queries, 3),
                "Recall@K": round(sum(results[a]["recalls"]) / n_queries, 3),
                "MRR": round(sum(results[a]["mrrs"]) / n_queries, 3),
                "Success Rate": f"{int((results[a]['success'] / n_queries) * 100)}%"
            }

        return summary
