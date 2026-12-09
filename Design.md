# Multi-Agent Multimodal Meme Classification System

**Version:** 1.2 — Simplified solution and technical design  
**Current status:** Data engineering completed; feature extraction is next.

## 1. Project Overview

The goal is to build an AI system that analyzes a meme's image and text, predicts whether it is hateful or non-hateful, and provides a short explanation.

The same caption can be harmless in one image and hateful in another. This is why we need to understand both the image and the text rather than relying on either alone.

The main experiment is to determine whether combining NLP, computer vision and specialized agents improves classification compared with simpler ML baselines. The system is designed to work without dedicated GPU compute.

## 2. Dataset and Exploratory Data Analysis (EDA)

We use the [Hateful Memes dataset](https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data). Each JSONL record contains a meme ID, image path, caption and label (0 = non-hateful, 1 = hateful).

We first explored the dataset in `notebooks/01_data_exploration.ipynb` to understand its structure, check data quality and decide how to preprocess it.

| Split | Records | Valid images |
|---|---:|---:|
| train | 8,500 | 8,500 |
| dev_seen | 500 | 500 |
| dev_unseen | 540 | 400 |
| test_seen | 1,000 | 1,000 |
| test_unseen | 2,000 | 0 |
| **Total split memberships** | **12,540** | **10,400** |

Key findings:

- There are 12,140 unique memes and 10,000 valid image files; 2,140 images are missing.
- Training contains 5,481 non-hateful and 3,019 hateful records.
- There are 636 distinct training captions associated with both labels. We retain repeated captions because visual context matters.
- Both development splits share 400 records. There is no training-to-evaluation ID or image-path overlap.
- No empty, corrupted or byte-identical duplicate image files were found among the downloaded images.

All original metadata is retained, including records with missing images. Similar visual templates are intentionally preserved; near-duplicate detection was not performed.

## 3. Current State — Data Engineering Pipeline

After EDA, we converted the notebook's data preparation logic into reusable Python modules and added validation and reliability checks. The ETL pipeline runs directly from raw files, independently of Jupyter.

```mermaid
flowchart TD
    A[Raw JSONL files and images] --> B[EDA notebook]
    B -. Informs preprocessing decisions .-> C[ETL pipeline]
    A --> C
    C --> D[Extract: load annotations and locate images]
    D --> E[Validate and transform: quality checks and metadata]
    E --> F[Load: insert into staged SQLite database]
    F --> G[Verify and publish]
    G --> H[(SQLite database)]
    G --> I[Dataset manifest]
```

| Stage | What happens |
|---|---|
| Extract | Load the five JSONL files and locate referenced images. |
| Validate | Check missing values, duplicate keys, labels, split overlap and image integrity. Use SHA-256 to detect exact file duplicates. |
| Transform | Calculate caption lengths, extract image dimensions and other properties, and prepare three relational tables. |
| Load | Create the schema and insert records using SQLAlchemy transactions. |
| Verify | Check row counts, foreign keys and database integrity before publishing the database. |

## 4. Database Design

We use SQLite because our dataset is small enough to store locally without a separate database server. SQLAlchemy handles the schema, connections and insertion. Images remain on disk; the database stores their paths and metadata.

```mermaid
erDiagram
    IMAGES ||--o{ MEMES : referenced_by
    MEMES ||--|{ DATASET_SPLITS : belongs_to
    IMAGES {
        text image_path PK
        int width
        int height
        float aspect_ratio
        float file_size_kb
        text format
        text color_mode
        text sha256
        boolean is_available
        boolean is_valid
    }
    MEMES {
        int meme_id PK
        text image_path FK
        text original_text
        int char_count
        int word_count
    }
    DATASET_SPLITS {
        int meme_id PK, FK
        text split PK
        int label
    }
```

| Table | Purpose | Rows |
|---|---|---:|
| `images` | Image properties, hashes and availability flags. | 12,140 |
| `memes` | Original caption and text lengths for each unique meme. | 12,140 |
| `dataset_splits` | Dataset membership and correct classification label. | 12,540 |

We use separate tables to avoid duplicating meme information. The composite key `(meme_id, split)` allows the same meme to belong to multiple splits. Missing images have false availability and validity flags and null image characteristics.

## 5. Reliability and Data Access

- **Database constraints:** Primary keys, foreign keys, value and type checks prevent invalid records. Indexes help with split and image-path lookups. The current schema version is 1.
- **Safe ingestion:** Build and verify a staged database before publishing it. Normal ingestion refuses to overwrite an existing database; an explicit rebuild preserves a verified backup.
- **Dataset manifest:** Records the source revision, input checksums, snapshot ID, coverage and database checksum so the original build can be verified later. Future feature writes must not invalidate this base-snapshot verification without a new provenance strategy.
- **Label isolation:** `ClassifierRepository` returns label-free meme inputs in bounded, split-scoped queries. `GroundTruthRepository` provides labels separately for authorized training and evaluation. This prevents accidental label exposure; agents must not have direct access to the labeled database or unrestricted SQL.

The rebuilt database matched the previous database row for row. SQLite integrity checks passed, there were zero foreign-key violations, and all 15 automated tests passed.

To create a new local database, run `python -m src.database.ingestion` from the project root. For rebuilding, restoring and other commands, see [README.md](README.md).

## 6. Future State — Classification System (Planned)

| Component | Responsibility |
|---|---|
| NLP Agent | Extract sentiment, keywords and other meaningful text features. |
| Vision Agent | Generate image descriptions and identify relevant visual context. |
| Feature storage | Save extracted features for reuse and avoid repeated computation. |
| Retrieval Agent | Retrieve relevant label-free inputs and features. |
| Classifier | Combine visual and textual evidence to predict a label and explain the decision. |
| Evaluator | Compare stored predictions against ground-truth labels. |

We will start with lightweight CPU-friendly feature extraction and traditional ML baselines. LLM-based reasoning and agent orchestration will be added later, subject to compute, cost and applicable data-use permissions.

## 7. Evaluation and Success Criteria

We will fit models and learned preprocessing on `train`, tune using `dev_seen`, and reserve `test_seen` for final multimodal evaluation. We will compare text-only, multimodal and agent-assisted approaches using accuracy, precision, recall, F1-score and ROC-AUC (where scores are available), along with explanation quality.

The unseen splits are incomplete: `dev_unseen` is missing 140 non-hateful images, and `test_unseen` has no local images. We cannot claim full unseen multimodal benchmark results. The two dev splits are not independent, and exact caption overlap with training should be reported during evaluation. Held-out labels are joined only after predictions are stored.

## 8. Technology Stack and Roadmap

**Implemented:** Python 3.11, Jupyter, Pandas, Pillow, SHA-256, SQLite, SQLAlchemy and automated tests.

**Planned:** Lightweight NLP and vision models, Scikit-learn, agent orchestration and an LLM API (Gemini or Grok are candidates; not finalized).

| Phase | Status |
|---|---|
| EDA, ETL and database creation | Completed |
| Architecture hardening and testing | Completed |
| NLP feature extraction | Next |
| Vision feature extraction | Planned |
| ML baselines, agents and LLM classification | Planned |
| Comparative evaluation | Planned |

This is a living design document. We will update it as new components are implemented and verified.
