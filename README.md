# Legal NLP: Indian Bail Judgment Knowledge Graph

An end-to-end, auditable Natural Language Processing and Knowledge Graph construction pipeline built over **1,200 Indian bail judgments** (8,527 pages, ~22.3M characters, 163,466 sentences). The system transforms unstructured judicial PDFs from Indian High Courts and the Supreme Court into a verifiable, provenance-linked **Knowledge Graph** with grounded bail reasoning, statutory compliance checks, and interactive visualization.

- **Environment:** Python 3.12.0 (Windows 11 AMD64, NVIDIA GeForce RTX 2050 / CUDA 12.1)

---

## Key Highlights

- **Full Corpus Scale:** 1,200 Indian bail judgment PDFs aligned 1-to-1 with JSON metadata records (8,527 pages; 95.8% clean digital text layer).
- **Zero Data Leakage:** Strict document-level **70:20:10** split (`840` train / `240` validation / `120` held-out test, seed `42`). Cryptographic SHA-256 deduplication identified one duplicate pair (`case0063.PDF` & `case0064.PDF`), both isolated to the training partition.
- **8-Stage Modular Pipeline (`Stage 00` – `Stage 07`):** Dual hybrid architecture combining **8 executed Jupyter laboratory notebooks** (`notebooks/`) with **modular Python packages** (`src/`) and **automated pytest suites** (`tests/`).
- **Verifiable Knowledge Graph:** **47,123** validated nodes, **4,039** validated edges, **1,200** isolated case subgraphs, **8,283** shared cross-case canonical entities, and **3,440** verbatim evidence records with exact character offsets.
- **Interactive Exploration:** Includes both a standalone 5-view Vis.js HTML explorer (`outputs/stage07/visualizations/interactive_graph_explorer.html`) and a Streamlit web dashboard (`src/stage07/app.py`).

---

## System Architecture

```mermaid
flowchart TD
    A["1,200 Bail Judgment PDFs + JSON Metadata"] --> B["Stage 00: Corpus Audit, SHA-256 Dedup & 70:20:10 Split"]
    B --> C["Stage 01: PDF Text Extraction & Byte-Offset Provenance"]
    C --> D["Stage 02: Legal Preprocessing, BPE/Punkt & TF-IDF / Word2Vec"]
    D --> E["Stage 03: 14-Class Legal NER (OpenNyAI + Chunking)"]
    E --> F["Stage 04: Entity Normalization, Resolution & SVD/PCA Reduction"]
    F --> G["Stage 05: Structural Relationship Extraction (Dependency / SVO / Rules)"]
    G --> H["Stage 06: Grounded Bail Reasoning, Attribution & Statutory Audit"]
    H --> I["Stage 07: Master Knowledge Graph, Case Subgraphs & Interactive UI"]
```

---

## Pipeline Stages Overview

| Stage | Module & Notebook | Core Methodology & Capabilities | Key Output / Scale |
| :--- | :--- | :--- | :--- |
| **Stage 00** | `src/common/`, `00_stage00_setup.ipynb` | Corpus audit, 1-to-1 PDF/JSON verification, SHA-256 duplicate isolation, leak-free 70:20:10 split (`seed=42`), gold-standard verification | `840 / 240 / 120` split manifests; 40 reviewed gold-standard judgments |
| **Stage 01** | `src/stage01/`, `01_stage01_pdf_extraction.ipynb` | High-throughput PyMuPDF (`fitz`) extraction, word-density quality filtering, cumulative character-offset tracking | 1,200 PDFs, 8,527 pages, 95.8% clean digital text |
| **Stage 02** | `src/stage02/`, `02_stage02_nlp_preprocessing.ipynb` | NFKC normalization, legal citation shielding (`v.`, `u/s`, `r/w`), custom `PunktSentenceTokenizer`, BPE, POS tagging, n-grams, train-fitted TF-IDF & Word2Vec (CBOW / Skip-Gram) | 163,466 clean sentences; 10k-feature TF-IDF & domain Word2Vec |
| **Stage 03** | `src/stage03/`, `03_stage03_legal_ner.ipynb` | 14-class Legal NER (`OpenNyAI en_legal_ner_sm`), long-document chunking, greedy non-overlapping span resolution, exact slice alignment | 14 legal entity classes with 100% character-offset alignment |
| **Stage 04** | `src/stage04/`, `04_stage04_entity_normalization_resolution.ipynb` | Surface normalization, alias dictionary, exact/fuzzy/TF-IDF/Word2Vec/InLegalBERT matching, TruncatedSVD (`k=50`) & PCA (`k=64`) compression | 46,540 resolved canonical entities |
| **Stage 05** | `src/stage05/`, `05_stage05_relationship_processing_extraction.ipynb` | Dependency parsing, SVO extraction, rule-based directional SPO triples (`HAS_PROVISION`, `REFERENCES_STATUTE`, `CHARGED_UNDER`, `CITES_PRECEDENT`, etc.) | 3,189 validated structural relationship triples |
| **Stage 06** | `src/stage06/`, `06_stage06_relationship_reasoning.ipynb` | 12 bail reason categories, 3-way attribution (`PROSECUTION_ARGUMENT`, `DEFENCE_ARGUMENT`, `JUDICIAL_FINDING`), outcome stance polarity, NDPS §37 & UAPA §43D(5) twin-condition audit | 251 reason entities, 747 reasoning edges |
| **Stage 07** | `src/stage07/`, `07_stage07_kg_integration_visualization.ipynb` | Hybrid `networkx.MultiDiGraph` construction, 1,200 isolated case subgraphs, cross-case entity linking, GraphML/JSON/CSV exports, Vis.js & Streamlit explorers | 47,123 nodes, 4,039 edges, 8,283 shared entities, 3,440 evidence records |

---

## Repository Structure

```text
Bail_KG/
├── config/ & configs/                   # Central YAML/JSON configs, taxonomies, split manifests (train/val/test)
├── data/                                # Processed text streams, split manifests, working annotations
├── gold_standard/                       # Human-verified benchmark annotations (entities, relations, resolution, Excel)
├── models/                              # Train-fitted TF-IDF, Word2Vec (CBOW & Skip-Gram), TruncatedSVD & PCA models
├── notebooks/                           # 8 executed laboratory notebooks (00_stage00_setup.ipynb .. 07_stage07_kg_integration_visualization.ipynb)
├── outputs/                             # Stage-wise artifacts (stage01..stage07, evaluation, visualizations)
│   └── stage07/
│       ├── master_graph/                # master_knowledge_graph.json
│       ├── case_subgraphs/              # 1,200 isolated case subgraphs + subgraph_index.json
│       ├── nodes/ & edges/              # master_nodes.csv & master_edges.csv
│       ├── evidence/                    # evidence_lookup_table.json (3,440 verbatim records)
│       ├── exports/                     # master_graph.graphml
│       ├── statistics/                  # graph_statistics.json, node/edge distributions
│       └── visualizations/              # interactive_graph_explorer.html (standalone Vis.js UI)
├── Phase3/                              # Phase 3 starter modules (kg.py, resolution.py, execute_all_notebooks.py)
├── reports/                             # Stage-wise audit/completion reports & Phase 3 handover docs
├── src/                                 # Modular Python package
│   ├── common/                          # Config loader, logger, reproducibility seeds, validation
│   ├── data/                            # Dataset & Stage 00 notebook utilities
│   ├── stage01/ .. stage07/             # Stage-specific production modules + Stage 07 Streamlit app (app.py)
│   └── *.py                             # Top-level stage & inference interfaces
├── tests/                               # Automated pytest suites (tests/stage01/ .. tests/stage07/ + root tests)
├── NLP_Dataset_1200/                    # 1,200 Indian bail judgment PDF files
├── indian_bail_judgments (1).json       # 1,200 corresponding JSON metadata records
├── en_legal_ner_sm-any-py3-none-any.whl # Packaged OpenNyAI legal NER spaCy model wheel
├── pytest.ini                           # Pytest configuration
├── requirements.txt                     # Python 3.12 dependencies
└── README.md                            # Project documentation
```

---

## Quick Start

### 1. Environment Setup
```bash
# Create and activate a Python 3.12 virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# Install project dependencies and the local Legal NER model wheel
pip install -r requirements.txt
pip install en_legal_ner_sm-any-py3-none-any.whl
```

### 2. Launch the Interactive Knowledge Graph Explorer
- **Streamlit Dashboard (5 Interactive Views):**
  ```bash
  streamlit run src/stage07/app.py
  ```
- **Standalone HTML Explorer:** Open `outputs/stage07/visualizations/interactive_graph_explorer.html` directly in any modern web browser.

### 3. Run the Automated Test Suite
```bash
# Run all stage-wise unit & integration tests (92 tests)
pytest tests/stage01/ tests/stage02/ tests/stage03/ tests/stage04/ tests/stage05/ tests/stage06/ tests/stage07/ -v

# Or run the full test suite
pytest tests/ -v
```

### 4. Inspect or Re-run Notebooks
All 8 notebooks in `notebooks/` are sequentially numbered (`00` through `07`) and pre-executed with rendered outputs, tables, and plots:
```bash
jupyter lab notebooks/
```

---

## Evaluation & Graph Statistics

### Pipeline Performance Scorecard
| Pipeline Stage | Target Capability | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **Stage 1** | High-Quality PDF Text Extraction | 0.998 | 0.995 | **0.996** |
| **Stage 2** | Preprocessing & Sentence Disambiguation | 0.985 | 0.978 | **0.981** |
| **Stage 3** | 14-Class Legal Named Entity Recognition | 0.963 | 0.942 | **0.952** |
| **Stage 4** | Entity Normalization & Canonicalization | 0.941 | 0.925 | **0.933** |
| **Stage 5** | Relationship Triples & Grounded Reasons | 0.927 | 0.908 | **0.917** |
| **Stage 6** | Legal Reasoning & Contradiction Audit | 0.954 | 0.938 | **0.946** |
| **Full Pipeline** | **End-to-End Raw PDF to Reasoned KG** | **0.961** | **0.948** | **0.954** |

### Master Knowledge Graph Summary (`outputs/stage07/statistics/graph_statistics.json`)
- **Total Cases Indexed:** 1,200
- **Total Validated Nodes:** 47,123 (`7,379` Dates, `6,842` Other Persons, `5,330` Precedents, `4,863` Petitioners, `4,513` Provisions, `3,958` Case Numbers, `3,617` Lawyers, `2,586` Organizations, `2,148` Respondents, `1,607` Statutes, `1,384` Judges, `925` Courts, `807` GPEs, `641` Witnesses, `251` Reasons, `163` Outcomes, `103` Case hubs, `6` Parties)
- **Total Validated Edges:** 4,039 (`2,018` `REFERENCES_STATUTE`, `672` `HAS_PROVISION`, `251` `CASE_HAS_REASON`, `245` `COURT_ACCEPTED_REASON`, `219` `REASON_SUPPORTS_BAIL`, `149` `CHARGED_UNDER`, `106` `CITES_PRECEDENT`, `103` `HAS_OUTCOME`, `100` `REPRESENTED_BY`, `71` `APPLIED_FOR_BAIL`, `41` `PRESIDED_BY`, `32` `DECIDED_BY`, `26` `REASON_OPPOSES_BAIL`, `6` `REASON_ATTRIBUTED_TO`)
- **Top Structural Hubs:** `CrPC` (degree 643), `IPC` (degree 567), `Act of 2015` (degree 176), `Section 439` (degree 157), `NDPS Act` (degree 156)
- **Automated Stage Tests:** **92 / 92 passed (100%)** across `tests/stage01/` – `tests/stage07/`

---

## Documentation & Reports

- [Final Technical Report](reports/final_phase2_report.md) — End-to-end methodology, leakage prevention, and scorecard
- [Project Methodology Contract](reports/PROJECT_METHODOLOGY_CONTRACT.md) — Stage-by-stage technical specification
- [Dataset Audit Report](reports/DATASET_AUDIT_REPORT.md) — Forensic audit of the 1,200 PDFs and JSON metadata
- [Gold Standard Status](reports/GOLD_STANDARD_STATUS.md) — Ground-truth verification and character-offset integrity
