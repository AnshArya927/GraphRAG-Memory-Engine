import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database.connection import init_db
from app.ingestion.pipeline import IngestionPipeline

def seed():
    print("Seeding GraphRAG memory engine with demo facts...")
    init_db()
    pipeline = IngestionPipeline(user_id="default_user")

    demo_facts = [
        "Rahul works at Google as a machine learning engineer.",
        "Rahul collaborates with Priya on AI models.",
        "Priya previously worked at Microsoft.",
        "Priya uses Python and PyTorch for deep learning.",
        "Microsoft develops Azure cloud infrastructure.",
        "Google developed Gemini and TensorFlow.",
        "Alice works at OpenAI researching reasoning agents.",
        "Alice collaborates with Rahul on multi-agent protocols."
    ]

    for fact in demo_facts:
        res = pipeline.ingest_chat(fact)
        print(f"Ingested: '{fact}' -> Extracted {len(res['entities'])} entities, {len(res['relationships'])} relationships.")

    print("\nSeeding complete! You can now start the server and query.")

if __name__ == "__main__":
    seed()
