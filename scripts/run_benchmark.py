import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.benchmark import GraphRAGBenchmark

def main():
    print("=" * 80)
    print("GraphRAG Memory Engine - Reproducible IR & Multi-Hop Benchmark")
    print("=" * 80)
    print("Running evaluation across BM25, Vector-Only, Graph-Only, and Hybrid GraphRAG...\n")

    benchmark = GraphRAGBenchmark(user_id="benchmark_run_user")
    results = benchmark.evaluate()

    # Pretty print formatted table
    headers = ["Approach", "Avg Latency (ms)", "Precision@K", "Recall@K", "MRR", "Success Rate"]
    row_fmt = "{:<20} | {:<16} | {:<12} | {:<10} | {:<8} | {:<12}"
    print(row_fmt.format(*headers))
    print("-" * 90)

    for approach, metrics in results.items():
        print(row_fmt.format(
            approach,
            f"{metrics['Avg Latency (ms)']:.2f}",
            f"{metrics['Precision@K']:.3f}",
            f"{metrics['Recall@K']:.3f}",
            f"{metrics['MRR']:.3f}",
            metrics["Success Rate"]
        ))

    print("-" * 90)
    print("\nBenchmark completed successfully.")

if __name__ == "__main__":
    main()
