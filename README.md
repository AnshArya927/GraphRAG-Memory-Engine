# GraphRAG Memory Engine

> **Persistent Graph-Based Memory Infrastructure for Autonomous AI Agents**

A portfolio-grade, production-quality persistent long-term memory engine for AI agents. Combines **Dense Vector Memory (FAISS + SentenceTransformers)** with a **Dynamic Knowledge Graph (NetworkX + SQLite)** and an autonomous **tool-calling agentic loop**. Exposes memory tools via modern **FastAPI REST endpoints** and the official **Model Context Protocol (MCP)** SDK.

---

## 🏛️ System Architecture

```text
       USER / EXTERNAL AI APPLICATION
                     |
                     v
           FastAPI / MCP INTERFACE
                     |
                     v
             AGENTIC LAYER
         (MemoryAgent Loop + Safeguards)
                     |
                     v
           MEMORY TOOL REGISTRY
                     |
        +------------+------------+
        |                         |
        v                         v
  KNOWLEDGE GRAPH           VECTOR MEMORY
  • NetworkX DiGraph        • SentenceTransformers (384-d)
  • SQLite Persistence      • FAISS IndexFlatIP (Cosine)
  • Multi-hop Traversal     • Rebuildable from SQLite
        |                         |
        +------------+------------+
                     |
                     v
             HYBRID RETRIEVAL
          (Reciprocal Rank Fusion - RRF)
                     |
                     v
            CONTEXT CONSTRUCTION
          (Evidence & Attribution)
                     |
                     v
           GROUNDED AGENT ANSWER
```

---

## 🚀 Key Features

1. **Automated Ingestion Pipeline**:
   - Ingests chat messages and files (`PDF`, `DOCX`, `TXT`, `Markdown`).
   - PyMuPDF text extraction with page tracking and sentence-aware chunking.
   - SHA-256 content hashing for deduplication.
2. **Knowledge Graph Engine**:
   - Directed NetworkX graph backed by a normalized SQLite database.
   - Multi-stage entity resolution (canonical name match, alias match, fuzzy similarity).
   - Multi-hop traversal with path scoring and hop distance decay ($0.7^{\text{hop}}$).
   - Safe entity merging and contradiction handling with full provenance.
3. **Dense Vector Memory**:
   - `SentenceTransformers` (`all-MiniLM-L6-v2`) generating normalized 384-d embeddings.
   - FAISS `IndexFlatIP` for inner-product cosine similarity search.
   - Persistent per-user vector index with automatic SQLite rebuild capability.
4. **Hybrid GraphRAG Retrieval**:
   - Combines vector search candidates with graph neighborhood traversal.
   - Reciprocal Rank Fusion (RRF) for robust multi-hop factual relevance.
5. **Autonomous Agent Loop**:
   - Real tool-calling agent deciding which tools to invoke (`search_memory`, `traverse_graph`, `add_memory`, etc.).
   - Feedback loop handling tool outputs and synthesizing grounded responses.
   - Infinite loop safeguards and duplicate call detection.
6. **Model Context Protocol (MCP)**:
   - Official Python MCP server exposing memory tools to Claude Desktop, Cursor, and MCP clients.
7. **Interactive Web Interface**:
   - Modern Tailwind CSS UI with interactive `vis-network` knowledge graph visualization, node clicking inspector, agent chat, document upload, and search tester.

---

## 📂 Project Structure

```text
c:\Users\BIT\Desktop\Graphrag\
├── app/
│   ├── config.py             # Pydantic BaseSettings & directories
│   ├── core/
│   │   └── logging.py        # Structured logging
│   ├── database/
│   │   ├── connection.py     # SQLite engine, sessions, init_db
│   │   └── models.py         # SQLAlchemy models (entities, relationships, facts, docs)
│   ├── graph/
│   │   ├── engine.py         # NetworkX DiGraph + SQLite synchronization
│   │   └── resolution.py     # Multi-stage entity resolution
│   ├── embeddings/
│   │   └── service.py        # SentenceTransformers embedding service
│   ├── vector_store/
│   │   └── faiss_store.py    # Persistent FAISS store & rebuild
│   ├── extraction/
│   │   └── schema.py         # Pydantic extraction schemas
│   ├── ingestion/
│   │   ├── parsers.py        # PyMuPDF, DOCX, TXT parsers & chunking
│   │   └── pipeline.py       # Deduplication, extraction & indexing
│   ├── retrieval/
│   │   ├── hybrid.py         # Hybrid GraphRAG retrieval engine
│   │   └── rrf.py            # Reciprocal Rank Fusion (RRF)
│   ├── llm/
│   │   ├── base.py           # BaseLLMProvider interface
│   │   ├── gemini.py         # Google Gemini provider
│   │   ├── mock.py           # Intelligent offline heuristic provider
│   │   └── factory.py        # Provider factory
│   ├── tools/
│   │   └── registry.py       # Single-source-of-truth tool definitions
│   ├── agent/
│   │   └── memory_agent.py   # Autonomous reasoning & tool loop
│   ├── api/
│   │   ├── routes.py         # FastAPI REST endpoints
│   │   └── schemas.py        # Pydantic request/response models
│   ├── mcp/
│   │   └── server.py         # Official Python MCP server
│   └── evaluation/
│       └── benchmark.py      # IR evaluation suite (BM25 vs Vector vs Graph vs Hybrid)
├── frontend/
│   ├── index.html            # Single page web interface with vis-network
│   └── app.js                # Frontend client logic
├── tests/
│   ├── test_database.py      # Schema & ORM tests
│   ├── test_graph.py         # Graph & resolution tests
│   ├── test_ingestion.py     # Ingestion & vector rebuild tests
│   ├── test_retrieval.py     # Hybrid GraphRAG multi-hop tests
│   ├── test_agent.py         # Autonomous agent loop tests
│   ├── test_api.py           # FastAPI REST tests
│   └── test_mcp.py           # Official MCP tools tests
├── scripts/
│   ├── run_benchmark.py      # Benchmark runner script
│   └── seed_demo.py          # Demo data seeder
├── requirements.txt
├── .env.example
├── main.py
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Prerequisites
- Python 3.12+ (or 3.13)
- Windows / macOS / Linux

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy `.env.example` to `.env`:
```bash
copy .env.example .env
```
*(Optional)* Add your Gemini API key in `.env`:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
LLM_PROVIDER=gemini
```
*Note: If no API key is set, the system automatically falls back to the built-in intelligent heuristic provider (`MockLLMProvider`), allowing 100% offline development, testing, and benchmarks.*

---

## 🧪 Running Tests & Benchmarks

### Run Full Test Suite (15 Automated Tests)
```bash
python -m pytest tests/ -v
```

### Run Multi-Hop Evaluation Benchmark
To run the empirical Information Retrieval benchmark comparing BM25, Vector-Only, Graph-Only, and Hybrid GraphRAG:
```bash
python scripts/run_benchmark.py
```

**Empirical Results Sample:**
| Approach | Avg Latency (ms) | Precision@K | Recall@K | MRR | Success Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BM25** | 0.30 | 0.667 | 0.733 | 0.767 | 100% |
| **Vector-Only** | 30.27 | 0.800 | 0.800 | 0.800 | 80% |
| **Graph-Only** | 17.92 | 0.600 | 1.000 | 0.667 | 100% |
| **Hybrid GraphRAG** | 44.62 | 0.600 | 0.800 | **0.900** | **100%** |

*Takeaway: Hybrid GraphRAG achieves the highest Mean Reciprocal Rank (0.900), surfacing the exact multi-hop connected evidence directly to the top of the context window.*

---

## 🖥️ Running the Web Server & Application

### 1. Seed Demo Data (Optional)
```bash
python scripts/seed_demo.py
```

### 2. Start FastAPI Server
```bash
python main.py
```
Open your browser at:
- **Interactive Web App & Graph Visualizer**: `http://localhost:8000/`
- **Swagger / OpenAPI Documentation**: `http://localhost:8000/docs`

---

## 🔌 Model Context Protocol (MCP) Integration

The server implements the official Python MCP SDK. External AI clients (such as Claude Desktop or Cursor) can connect to this persistent memory layer.

### Claude Desktop Configuration (`claude_desktop_config.json`)
```json
{
  "mcpServers": {
    "graphrag-memory": {
      "command": "python",
      "args": [
        "-m",
        "app.mcp.server"
      ],
      "cwd": "C:\\Users\\BIT\\Desktop\\Graphrag"
    }
  }
}
```

### Available MCP Tools:
- `add_memory(statement, confidence, user_id)`: Store factual memory into graph & vector memory.
- `search_memory(query, top_k, user_id)`: Hybrid GraphRAG search with path attribution.
- `search_documents(query, top_k, user_id)`: Semantic search over raw document chunks.
- `get_entity(entity_name, user_id)`: Inspect canonical entity details & aliases.
- `get_related_entities(entity_name, hops, user_id)`: 1-hop or 2-hop graph neighbors.
- `traverse_graph(start_entities, max_depth, user_id)`: Multi-hop graph path traversal.
- `update_memory(memory_id, new_statement, user_id)`: Update fact with contradiction handling.
- `delete_memory(memory_id, user_id)`: Soft-delete fact from active retrieval.

---

## 📡 REST API Summary

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/memory/add` | Ingest chat statement and update graph/vector memory |
| `POST` | `/api/memory/search` | Execute hybrid GraphRAG search |
| `POST` | `/api/memory/update` | Update memory fact |
| `DELETE` | `/api/memory/{id}` | Soft-delete memory fact |
| `POST` | `/api/documents/upload` | Upload PDF, DOCX, TXT document |
| `GET` | `/api/documents` | List user documents |
| `GET` | `/api/entities/{id}` | Get entity details |
| `GET` | `/api/entities/{id}/relationships`| Get entity neighbors |
| `POST` | `/api/graph/traverse` | Multi-hop graph traversal |
| `GET` | `/api/graph/visualize` | Get nodes & edges for graph visualizer |
| `POST` | `/api/query` | Run autonomous agent reasoning loop |
| `GET` | `/api/health` | Service health status |
