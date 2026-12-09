# Solution and Technical Design Document – Multi-Agent Multimodal Meme Classification System

## Version History

| Version | Description |
|---|---|
| v1.0 | Initial project design and proposed multimodal classification approach |
| v1.1 | Consolidated solution and technical design; incorporates the completed data engineering pipeline, database schema version 1, provenance, retrieval interfaces, and evaluation safeguards |

## Executive Summary

The goal of this project is to build an AI system that classifies memes as hateful or non-hateful and provides a short explanation for each prediction. A meme cannot always be understood by reading its caption or looking at its image independently. The same caption can have a harmless meaning in one image and a hateful meaning in another. The system therefore aims to combine information from both modalities before making a decision.

The proposed solution uses lightweight natural language processing (NLP), computer vision, a relational database, specialized agents, and a large language model (LLM) as a possible final reasoning component. It will also include traditional machine learning baselines to measure whether the additional features and agent-based workflow actually improve classification.

The data engineering phase is complete according to the implementation and verification reports. The local dataset has been explored, validated, and converted into a versioned SQLite database containing 12,140 unique memes and 12,540 dataset split memberships. Of the 12,140 referenced images, 10,000 are available and valid. The database has been independently checked against the source data, and all 15 automated tests passed following the architecture improvements. NLP, vision, classification, and agent orchestration are planned phases, not completed functionality.

## Purpose of Solution Design Document

This document combines the solution design and technical design in one place. It explains the problem, project scope, requirements, architecture, data pipeline, database design, evaluation approach, and implementation status. It also records why important design decisions were made, so that the system can be understood, reproduced, and extended without relying on the original exploratory notebook or previous project discussions.

The document will be updated as each development phase is completed. Proposed components are distinguished from implemented components throughout.

## Project Background

Hateful content in memes can be implicit. A caption that appears neutral in isolation may become hateful when combined with an image, while a caption containing profanity or identity-related language may be non-hateful in a different context. Conventional text-only and image-only classifiers can therefore miss the relationship between the two modalities.

The project uses the [Hateful Memes dataset](https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data), a local mirror of the dataset originally introduced by Meta AI. Each annotation provides a meme identifier, image path, transcribed caption, and binary ground-truth label. The dataset deliberately includes examples that make unimodal classification difficult.

The exploratory analysis supports this motivation: the training split contains 636 distinct captions associated with both classification labels. A text-only model receiving the same caption cannot distinguish these examples using text alone. This creates a concrete reason to investigate visual context and multimodal reasoning.

The project is being developed as a research and learning system, with an emphasis on practical experience in data engineering, NLP, computer vision, machine learning, databases, and agentic AI. There is no dedicated GPU compute, so the architecture prioritizes CPU-friendly processing, cached features, and limited use of external inference services where feasible.

## Project Team

| Role | Responsibility |
|---|---|
| Project developer / researcher | Requirements, design, data engineering, feature extraction, model development, testing, evaluation, and documentation |
| Project mentor / reviewer | Technical feedback and milestone review, where applicable |

Individual assignments beyond the project developer have not been formally established in this document.

## Point of Contact

The project developer is the primary point of contact for implementation and documentation. A formal mentor or reviewer contact has not been specified.

## Business Requirements

For this research project, business requirements represent the desired capabilities and outcomes rather than commitments to a commercial client.

- Automatically analyze meme images and captions and predict whether they contain hateful content.
- Use both visual and textual information to understand context, rather than relying on isolated words or image objects.
- Produce a short explanation describing the evidence behind each classification.
- Maintain a reusable, validated data layer for feature extraction, training, retrieval, and evaluation.
- Compare the proposed system with simpler baselines to determine whether additional modalities and agents provide measurable value.
- Support reproducible experiments within limited computing resources.
- Prevent ground-truth labels from being exposed to classifiers during held-out inference.

## Scope

**In scope:** dataset acquisition and exploration; data cleaning and validation; image metadata extraction; relational database creation; lightweight NLP and vision features; baseline models; specialized agents; structured classification and explanation; comparative evaluation; testing and documentation.

**Out of scope for the current project:** training a large vision-language model from scratch, GPU-intensive fine-tuning, production-scale moderation deployment, real-time social media ingestion, and automated enforcement decisions. Perceptual hashing and near-duplicate image removal are deliberately excluded because repeated visual templates are expected in the dataset.

Initial multimodal experiments will use the complete `train`, `dev_seen`, and `test_seen` splits. All original unseen-split metadata is retained, but the incomplete image coverage prevents full unseen multimodal evaluation at present.

## Success Criteria

| Area | Success criterion | Status |
|---|---|---|
| Data integrity | Source records and split memberships preserved; database integrity check passes; no foreign-key violations | Verified |
| Reproducibility | Repeatable ingestion, identifiable dataset snapshot, versioned schema, and recorded validation results | Implemented and reported verified |
| Classification | Report accuracy, precision, recall, F1-score, and ROC-AUC where valid scores are available | Planned |
| Multimodal contribution | Compare text-only and multimodal methods on the same eligible evaluation examples | Planned |
| Agent contribution | Compare equivalent features with and without agent orchestration to isolate its contribution | Planned |
| Explainability | Assess whether explanations are grounded in the supplied image/text evidence and relevant to the prediction | Planned |
| Leakage prevention | Held-out labels absent from classifier inputs and joined only by the evaluator after inference | Retrieval interface implemented; end-to-end verification planned |
| Resource efficiency | Record runtime, memory usage and API usage/cost where applicable | Planned |

No classification performance target or improvement percentage has been established. The first baseline will provide a reference point for subsequent experiments. A more complex system will not automatically be considered successful unless the evaluation demonstrates a benefit or a useful trade-off.

## Solution Overview

### Overall architecture

The system is divided into four logical layers: data engineering, feature extraction, classification, and evaluation. The data engineering layer provides clean and consistent inputs. The feature extraction layer derives useful information from the caption and image. The classification layer combines the evidence and generates a prediction. The evaluation layer independently compares predictions against the dataset's ground-truth labels.

```mermaid
flowchart TD
    A[Local JSONL annotations and PNG images] --> B[Data engineering pipeline]
    B --> C[(SQLite database - schema v1)]
    B --> D[Dataset manifest]
    C --> E[Label-free input repository]
    E --> F[Planned NLP feature extraction]
    E --> G[Planned vision feature extraction]
    F --> H[Planned feature storage]
    G --> H
    H --> I[Planned retrieval and agent orchestration]
    I --> J[Planned LLM classifier]
    E --> K[Planned traditional ML baseline]
    J --> L[Stored predictions and explanations]
    K --> L
    C --> M[Authorized ground-truth repository]
    M --> N[Independent evaluator]
    L --> N
    N --> O[Metrics and experiment comparison]
```

Only the source ingestion, database, manifest, and repository interfaces are implemented at the current milestone. The downstream components are proposed.

### Component responsibilities

| Component | Responsibility | Status |
|---|---|---|
| Data engineering pipeline | Load and validate source files, extract image properties, normalize metadata, and populate the database | Implemented |
| SQLite data layer | Store meme entities, image metadata, and split-specific annotations | Implemented |
| Input repository | Provide bounded, split-scoped, label-free data retrieval | Implemented |
| Ground-truth repository | Provide explicitly scoped label access for training and evaluation | Implemented |
| NLP component | Extract sentiment, keywords, negation indicators, and other useful text features | Planned |
| Vision component | Produce image descriptions and useful visual context; optionally investigate OCR | Planned |
| Retrieval Agent | Fetch relevant meme information and previously extracted features through controlled interfaces | Planned |
| Agent orchestration | Coordinate specialized components and assemble their structured outputs | Planned |
| Classification | Train CPU-friendly baselines and investigate LLM-based contextual reasoning | Planned |
| Evaluation | Compare predictions, explanations, and costs using consistent experiment rules | Planned |

The distinction between feature extractors and agents is intentional. Feature extraction can be implemented as deterministic reusable functions. Agents may invoke those functions, request missing information, or coordinate their results. Simply wrapping a function in an agent does not establish that agentic reasoning improves performance; that is something the project will test.

## Automation Flow

The intended automated workflow starts with a validated dataset snapshot, processes each eligible meme, stores reusable features, retrieves the evidence needed for classification, and saves predictions before evaluation. The original data engineering stage can already run independently of Jupyter. The downstream automation steps remain planned.

```mermaid
flowchart TD
    A[Run local ingestion] --> B{Input validation passed?}
    B -->|No| C[Stop and report validation error]
    B -->|Yes| D[Publish verified database and manifest]
    D --> E[Select permitted split and retrieve inputs]
    E --> F[Extract or reuse versioned features]
    F --> G[Run selected classifier or agent workflow]
    G --> H[Validate and store predictions]
    H --> I[Authorized evaluator joins ground truth]
    I --> J[Generate metrics and experiment report]
```

For individual missing or unreadable images, ingestion retains the metadata and marks the image status instead of discarding the meme. An entirely missing image directory or a snapshot with no usable referenced images causes the current multimodal ingestion command to fail. Later multimodal processing will select valid images explicitly, while text-only processing can use caption records regardless of image availability.

## Implementation Timeline

The project follows milestones rather than fixed calendar deadlines.

| Phase | Deliverable | Status |
|---|---|---|
| 1. Data acquisition and EDA | Dataset statistics, image checks, and documented preprocessing decisions | Complete |
| 2. Data engineering | Reusable ETL pipeline, normalized database, provenance, controlled retrieval, and automated tests | Complete; reported verified |
| 3. NLP feature extraction | Versioned text features and CPU-friendly text baseline | Planned |
| 4. Vision feature extraction | Visual descriptions and image-context features, cached locally | Planned |
| 5. Classification baselines | Text-only and combined-feature machine learning experiments | Planned |
| 6. Agent and LLM integration | Specialized agents, structured evidence, predictions and explanations | Planned |
| 7. Evaluation | Held-out testing, ablation studies, error analysis, and final documentation | Planned |

The order may be adjusted based on resource availability and experimental findings. The text-only baseline can be developed as soon as the NLP pipeline is ready, without waiting for the vision pipeline.

## Technology Stack

| Layer | Technology | Status / purpose |
|---|---|---|
| Development environment | Python 3.11, WSL2 Ubuntu, Conda | Current local environment |
| Data analysis | Pandas, NumPy, Matplotlib, Jupyter | Dataset exploration and metadata processing |
| Image validation | Pillow | Implemented file verification, decoding, and image properties |
| Database | SQLite, SQLAlchemy Core | Implemented normalized storage and queries |
| Data integrity | Python hashlib, SHA-256, JSON manifests | Implemented exact-file hashing and provenance |
| Testing | Python unittest | Implemented synthetic pipeline tests |
| Version control | Git, GitHub | Source code and documentation |
| NLP | Scikit-learn, NLTK/VADER or comparable lightweight tools | Proposed; feature choices to be evaluated |
| Computer vision | OpenCV, Hugging Face Transformers, BLIP or a lighter alternative | Candidates; not yet selected or implemented |
| Agent orchestration | Python; optionally LangGraph | Proposed; start with simple orchestration |
| LLM reasoning | Gemini or Grok API | Candidates; subject to feasibility and applicable data-use permissions |

## Current State Process Flow

The current system is a complete local ETL (Extract, Transform, Load) pipeline. It reads the dataset directly, validates it, builds relational records, writes them to a staged SQLite database, and verifies the database before publishing it. The exploratory notebook documents findings but is not required to run the pipeline.

```mermaid
flowchart TD
    A[Five raw JSONL files] --> B[Load and combine annotations]
    B --> C[Validate metadata and split consistency]
    D[Local PNG files] --> E[Validate files, decode and hash]
    C --> F[Prepare normalized DataFrames]
    E --> F
    F --> G[Create staged SQLite database]
    G --> H[Insert images, memes, split memberships]
    H --> I[Verify counts, foreign keys and coverage]
    I --> J[Publish manifest and database]
    J --> K[Label-free input repository]
    J --> L[Authorized ground-truth repository]
```

The active database has schema version 1. It was rebuilt with stronger constraints, and an independent SQL comparison confirmed that every row in all three data tables matched the original backup. SQLite integrity and foreign-key checks passed. The revised test suite passed 15 of 15 tests according to the implementation report.

## Future State Process Flow

The planned system will use the existing database to retrieve a meme's caption and image. Separate NLP and vision components will extract information from each modality. Their outputs will be stored and retrieved as structured evidence. A classifier can then use this evidence to produce a binary prediction and a short explanation.

```mermaid
flowchart TD
    A[Select meme ID and permitted split] --> B[Label-free input repository]
    B --> C[Vision Agent]
    B --> D[NLP Agent]
    C --> E[Image description and visual context]
    D --> F[Sentiment, keywords and text signals]
    E --> G[(Versioned feature storage)]
    F --> G
    G --> H[Retrieval Agent]
    H --> I[Structured evidence]
    I --> J[Classification component]
    J --> K[Predicted label and explanation]
    K --> L[Persist prediction by run and split]
    L --> M[Independent evaluator]
    N[Authorized held-out ground truth] --> M
    M --> O[Metrics, error analysis and comparison]
```

The proposed LLM input will contain readable evidence such as the original caption, image description, and relevant NLP features. Raw embedding vectors are more useful for numerical classifiers or similarity retrieval than as text sent to an LLM. If embeddings are introduced, they will be used where they add demonstrable value.

## Functional Requirements

| ID | Requirement | Status |
|---|---|---|
| FR-01 | Load all five dataset splits and preserve their source annotations | Implemented |
| FR-02 | Validate metadata and image files, and retain records for unavailable images | Implemented |
| FR-03 | Store normalized data with primary keys, foreign keys, and split-specific labels | Implemented |
| FR-04 | Record dataset provenance and support safe database creation and rebuilding | Implemented |
| FR-05 | Retrieve memes by ID or split with bounded batches and image-status filters | Implemented |
| FR-06 | Return classifier inputs without ground-truth labels | Implemented at the application interface |
| FR-07 | Extract and store reusable textual and visual features | Planned |
| FR-08 | Coordinate specialized agents to assemble relevant evidence | Planned |
| FR-09 | Return a predicted binary label and concise explanation | Planned |
| FR-10 | Store predictions and compare them with ground truth using standard metrics | Planned |
| FR-11 | Compare baseline, multimodal, and agent-assisted configurations | Planned |

## Technical Requirements

### Dataset and exploratory analysis

The dataset is stored locally under `data/raw/`. Its five JSONL annotation files contain `id`, `img`, `text`, and `label`. The provided text is already transcribed from the meme, so OCR is not required to obtain the initial caption. OCR may later be useful as an additional visual signal, but its value should be tested.

| Split | Metadata records | Non-hateful | Hateful | Valid local images | Image coverage | Distinct captions also in train |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 8,500 | 5,481 | 3,019 | 8,500 | 100% | — |
| `dev_seen` | 500 | 253 | 247 | 500 | 100% | 103 |
| `dev_unseen` | 540 | 340 | 200 | 400 | 74.07% | 83 |
| `test_seen` | 1,000 | 510 | 490 | 1,000 | 100% | 168 |
| `test_unseen` | 2,000 | 1,250 | 750 | 0 | 0% | 164 |
| **Total split memberships** | **12,540** | **7,834** | **4,706** | **10,400** | — | — |

These totals count split memberships, not unique memes. The two validation splits share 400 identical records. As a result, 12,540 memberships represent 12,140 unique meme IDs and image paths. Similarly, 10,400 memberships with valid images reference only 10,000 distinct available files.

| Data quality check | Result |
|---|---:|
| Expected unique image paths | 12,140 |
| Available and valid image files | 10,000 |
| Missing image files | 2,140 |
| Empty image files | 0 |
| Corrupted image files | 0 |
| Duplicate SHA-256 hashes at distinct paths | 0 |
| Training repeated caption occurrences | 1,428 |
| Distinct training captions associated with both labels | 636 |
| Training/evaluation ID overlap | 0 |
| Training/evaluation image-path overlap | 0 |

The training data is moderately imbalanced: 64.48% non-hateful and 35.52% hateful. A majority-class predictor would achieve 64.48% accuracy on the training data without learning useful patterns. This is why evaluation will include precision, recall, F1-score, and ROC-AUC, not accuracy alone.

The exploratory text analysis found broadly overlapping, right-skewed caption-length distributions. Word-frequency analysis normalized for class size and preserved contractions and meaningful negations. Identity-related terms and profanity occur in both classes; they should not be treated as proof of hateful intent. These observations support preserving the original captions and using contextual features rather than destructive cleaning.

### Data engineering pipeline (ETL)

ETL means extracting data from its source, transforming it into a consistent structure, and loading it into a destination. In this project, validation is an explicit part of the workflow because source annotations and physical image files can be incomplete or inconsistent.

| Stage | What happens | Why it matters |
|---|---|---|
| Extract | Read all five JSONL files, normalize decimal ID strings to integers, and retain split names and original captions | Preserves source information and makes ingestion reproducible |
| Validate metadata | Check required fields, nulls, types, empty captions, duplicate keys, shared-ID consistency, relative paths, and training/evaluation overlap | Prevents inconsistent records and unintended leakage |
| Validate images | Inspect each distinct referenced path; check existence, file size, structural integrity, and pixel decoding | Distinguishes usable files from missing or damaged files |
| Enrich | Extract dimensions, aspect ratio, file size, format, color mode, SHA-256 hash, and caption lengths | Provides reusable metadata for later processing |
| Transform | Build normalized DataFrames for images, memes, and split memberships | Avoids duplicating shared meme data while retaining annotations |
| Load | Bulk-insert rows into staged SQLite in foreign-key dependency order | Ensures parent records exist before child records |
| Verify and publish | Check row counts, joined coverage, foreign keys and SQLite integrity; publish the manifest and database | Prevents an incomplete or unverified database from becoming the active snapshot |

The image validation loop processes one referenced file at a time. Pillow verification and decoding are separate operations because an image may have a recognizable structure but still fail pixel decoding. SHA-256 is computed in chunks to avoid holding full file contents in memory. The pipeline does not require GPU compute or a remote service.

Missing images remain represented by database records with availability and validity flags. Their unavailable characteristics are stored as SQL `NULL` rather than invented values. Similar-looking memes and repeated captions are retained because their differences may be meaningful to classification.

### Repository organization

The design separates exploratory work from reusable implementation. The notebook is used to explain findings, while Python modules provide a repeatable execution path.

```text
hateful-memes-classification/
├── Design.md
├── README.md
├── requirements.txt
├── .gitignore
├── data/                          # Local, ignored by Git
│   ├── raw/
│   │   ├── train.jsonl
│   │   ├── dev_seen.jsonl
│   │   ├── dev_unseen.jsonl
│   │   ├── test_seen.jsonl
│   │   ├── test_unseen.jsonl
│   │   ├── LICENSE.txt
│   │   └── img/
│   ├── hateful_memes.db
│   └── manifests/
├── notebooks/
│   └── 01_data_exploration.ipynb
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── loader.py
│   │   ├── validator.py
│   │   └── preprocessor.py
│   └── database/
│       ├── connection.py
│       ├── schema.py
│       └── ingestion.py
└── tests/
    └── test_pipeline.py
```

The tree shows the established core modules; package initializers, backup files and any additional modules introduced for provenance, rebuilding or repository access are omitted for readability. The supplied design identifies the repository classes but does not establish their exact module paths.

| Module | Responsibility |
|---|---|
| `config.py` | Central project-relative paths, expected fields, and supported splits |
| `loader.py` | Read annotations, check source structure, and combine splits |
| `validator.py` | Validate metadata and images, extract image properties, and calculate exact hashes |
| `preprocessor.py` | Prepare normalized relational records and validate key relationships |
| `connection.py` | Create SQLite connections and enable foreign-key enforcement |
| `schema.py` | Define tables, constraints, indexes, and schema version |
| `ingestion.py` | Coordinate loading, validation, database population, verification, and publication |
| Repository interfaces | Retrieve label-free inputs or authorized ground truth through separate interfaces |
| `test_pipeline.py` | Synthetic tests for data quality, constraints, retrieval and failure handling |

### Relational database design

SQLite was chosen because the dataset is small enough to manage locally without a separate database server. SQLAlchemy Core provides explicit table definitions, parameterized queries, and transactions. Image binaries remain on disk instead of being stored as database BLOBs; the database keeps relative paths and image metadata. This keeps the database compact, although the raw image directory must remain available for actual image processing.

A single flat table would repeat the caption and image metadata whenever a meme belongs to multiple splits. It could also encourage storing a single label per meme even though annotations may differ by split. The normalized design separates the image asset, meme entity, and split-specific annotation.

```mermaid
erDiagram
    IMAGES ||--o{ MEMES : "referenced by"
    MEMES ||--o{ DATASET_SPLITS : "belongs to"
    IMAGES {
        TEXT image_path PK
        INTEGER width
        INTEGER height
        REAL aspect_ratio
        REAL file_size_kb
        TEXT format
        TEXT color_mode
        TEXT sha256
        BOOLEAN is_available
        BOOLEAN is_valid
    }
    MEMES {
        INTEGER meme_id PK
        TEXT image_path FK
        TEXT original_text
        INTEGER char_count
        INTEGER word_count
    }
    DATASET_SPLITS {
        INTEGER meme_id PK, FK
        TEXT split PK
        INTEGER label
    }
```

#### Table 1: `images` — 12,140 rows

One record per expected image path, including unavailable images.

| Column | Type | Meaning / constraint |
|---|---|---|
| `image_path` | TEXT | Primary key; relative source image path |
| `width`, `height` | INTEGER | Positive integer dimensions when present |
| `aspect_ratio` | REAL | Width divided by height; positive when present |
| `file_size_kb` | REAL | File size in KiB (1,024 bytes); nonnegative when present |
| `format` | TEXT | Image format reported by Pillow |
| `color_mode` | TEXT | Pixel representation, such as RGB |
| `sha256` | TEXT | Exact-file digest; 64 hexadecimal characters when present |
| `is_available` | BOOLEAN | Required binary flag indicating file presence |
| `is_valid` | BOOLEAN | Required binary flag indicating successful validation |

A valid image must be available and have complete image metadata. Missing images have null image characteristics. Available but invalid images are distinguishable from missing ones.

#### Table 2: `memes` — 12,140 rows

One record per unique meme ID. Caption text and derived lengths are stored once even when the meme occurs in several splits.

| Column | Type | Meaning / constraint |
|---|---|---|
| `meme_id` | INTEGER | Primary key |
| `image_path` | TEXT | Required foreign key to `images.image_path` |
| `original_text` | TEXT | Required, unchanged source caption |
| `char_count` | INTEGER | Required nonnegative character count |
| `word_count` | INTEGER | Required nonnegative whitespace-delimited word count |

Multiple meme entities may reference the same image path at the schema level, although the verified current dataset has one unique path per unique meme.

#### Table 3: `dataset_splits` — 12,540 rows

One record per meme and split. The ground-truth label belongs here rather than in `memes`, so that different annotation versions can be represented without overwriting the underlying meme.

| Column | Type | Meaning / constraint |
|---|---|---|
| `meme_id` | INTEGER | Foreign key to `memes.meme_id`; part of composite primary key |
| `split` | TEXT | One of the five supported split names; part of composite primary key |
| `label` | INTEGER | Required binary label: 0 = non-hateful, 1 = hateful |

The composite primary key is `(meme_id, split)`. For example, a meme shared by `dev_seen` and `dev_unseen` has one row in `memes` but two membership rows. A primary key on `meme_id` alone in the membership table would incorrectly reject the second membership.

#### Constraints, indexing and schema version

The database uses primary and foreign keys, required fields, binary-label checks, enumerated split names, numeric storage-class checks, positive dimensions, nonnegative counts and file sizes, and hash-format checks. SQLite affinity may losslessly convert a numeric value to an integer before storage-class checks apply. Foreign keys are enabled by the SQLAlchemy connection setup; other SQLite clients that perform writes must enable them independently.

The secondary indexes `ix_dataset_splits_split` and `ix_memes_image_path` support split-based retrieval and image-path lookup. The schema version is stored using `PRAGMA user_version`, currently 1.

A typical verification query joins all three tables:

```sql
SELECT ds.split,
       COUNT(*) AS records,
       SUM(i.is_available) AS available_images,
       SUM(i.is_valid) AS valid_images
FROM dataset_splits AS ds
JOIN memes AS m ON m.meme_id = ds.meme_id
JOIN images AS i ON i.image_path = m.image_path
GROUP BY ds.split;
```

This query is intended for trusted validation or evaluation code, not an unrestricted classifier tool.

### Dataset provenance and safe publication

A dataset manifest is a small JSON record explaining exactly which input snapshot produced a database. Without it, two database builds with the same row counts could still contain different annotations or image files.

The implemented manifest records the source repository, locally verified revision when available, checksums of the five JSONL files, referenced image inventory digest, snapshot identifier, schema version, database SHA-256, expected and observed statistics, per-split coverage, validation outcomes, and UTC validation time.

The local revision is verified by matching annotation Git blob IDs and available image LFS hashes against cached Hub tree information. If the evidence is missing or fails verification, the revision is recorded as null rather than guessed. The snapshot identifier derives from source information and a deterministic inventory of referenced paths with their observed hashes or missing markers; it does not depend on the validation timestamp.

The database is built in a staging location. After transactional insertion and verification, the manifest is published under `data/manifests/<database-sha256>.json`, and the database is published with a no-overwrite hard link. This binds the manifest to the actual database bytes and prevents normal ingestion from replacing an existing database. An unused manifest left after an interrupted publication cannot be confused with a different database's digest.

For an intentional schema rebuild, clients must be closed first. The rebuild checks the current schema, creates and validates a candidate database, compares the three tables row for row, and refuses replacement if unexpected schema objects or changed rows are detected. The original database is preserved in a verified local backup before atomic replacement. This workflow requires a filesystem supporting hard links and same-filesystem atomic replacement. See [README.md](README.md) for the actual rebuild and restore commands.

The database checksum describes the published base snapshot. Future feature and prediction writes would change the database bytes if stored in that same file. Before introducing those writes, define a separate feature/experiment store or an explicit manifest/versioning strategy so that the original snapshot remains verifiable.

### Retrieval and ground-truth isolation

The database contains correct labels as well as input data. If a classifier or autonomous agent can access the labels directly, it can appear to perform well without learning or reasoning about the meme. A read-only connection does not solve this problem because it can still read labels.

The implemented application uses two separate interfaces:

| Interface | Purpose | Access |
|---|---|---|
| `ClassifierRepository` | Retrieve meme inputs, caption, relative image path, and image metadata | Explicit split allowlist; no labels in query or response |
| `GroundTruthRepository` | Retrieve split-specific labels for authorized training or evaluation | Explicitly permitted splits only |

`ClassifierRepository` requires a split for individual retrieval and uses bounded batches with an exclusive meme-ID cursor for batch retrieval. Queries can require available or valid images. Its `MemeInput` response contains only the relevant input fields. Both repository interfaces use SQLAlchemy queries and read-only SQLite connections.

```mermaid
flowchart LR
    A[(Labeled SQLite database)] --> B[ClassifierRepository]
    A --> C[GroundTruthRepository]
    B -->|Caption, image and metadata only| D[Classifier or agents]
    D --> E[Persist predictions]
    E --> F[Authorized evaluator]
    C -->|Held-out labels| F
    F --> G[Metrics]
    C -->|Train labels only| H[Supervised training code]
```

This is an application-level boundary, **not a security sandbox**. The trusted host must choose split permissions and expose only the allowed retrieval operations. Future autonomous agents must not receive direct filesystem access to the labeled database or unrestricted SQL execution. Any stronger isolation must be implemented outside the classifier's trust boundary.

### Planned NLP, vision and agent components

The initial NLP component will use original captions and lightweight features such as sentiment polarity, keywords, negation, and text length. TF-IDF and a simple classifier will provide a CPU-friendly text baseline. Sentiment is not equivalent to hateful intent; the value of each feature must be measured rather than assumed. Learned transformations such as TF-IDF vocabulary and scaling must be fitted using training data only.

The vision component will investigate an appropriate lightweight image-description model, potentially BLIP or an alternative. Model selection will depend on CPU feasibility and description quality. The initial experiment should use a small sample to measure inference time before processing the full dataset. Original images will not be resized or overwritten; model-specific resizing and color conversion will occur during feature extraction. Descriptions and other expensive features should be cached and reused.

The planned Vision Agent and NLP Agent will provide structured evidence from their respective modalities. The Retrieval Agent will obtain existing data and features through controlled database interfaces. An orchestration layer will assemble these results for classification and handle errors or missing features explicitly. Python-based orchestration is sufficient initially; LangGraph is optional if the workflow requires more complex state or routing.

#### Proposed feature and experiment storage

The following entities are future extensions, not tables present in the active schema version 1.

| Proposed entity | Purpose | Suggested identity |
|---|---|---|
| NLP features | Sentiment, keywords and other text features | Meme ID + extractor/configuration version |
| Vision features | Image descriptions, OCR or other image-context features | Image path + content identity + model/preprocessing version |
| Experiment runs | Dataset snapshot, model/configuration, selected features and run details | Run ID |
| Predictions | Predicted label, optional score, explanation and processing status | Run ID + meme ID + split |

Feature versioning avoids overwriting results from earlier methods. Image-level storage allows shared validation images to reuse the same computation. Run and split identifiers allow the evaluator to reproduce comparisons and preserve split-specific annotations. The final storage design will be decided before feature persistence is implemented.

### Classification and evaluation strategy

The main research question is whether adding visual context and specialized agent-based reasoning improves hateful meme classification compared with simpler methods. To answer it fairly, experiments must distinguish the effect of additional information from the effect of changing the classifier or adding orchestration.

| Experiment | Proposed input / method | Question answered |
|---|---|---|
| E0 | Majority-class baseline, fitted on train | Is the learned system better than a trivial predictor? |
| E1 | Text TF-IDF + Logistic Regression | How useful is caption text alone? |
| E2 | Text and lightweight NLP features with a comparable classifier | Do engineered text features add value? |
| E3 | Caption + image descriptions with a comparable classifier | Does visual context improve performance? |
| E4 | Structured text and vision evidence with a direct LLM call | How useful is LLM reasoning without agents? |
| E5 | Same evidence and LLM with agent-based orchestration | Does orchestration itself add measurable value? |

Experiments E4 and E5 are conditional on resource feasibility and applicable data-use permissions. Model details and hyperparameters will be finalized during implementation. Where possible, comparisons will use the same evaluation records, feature inputs, classifier settings, and thresholds so that the effect of each change can be isolated.

**Split protocol:** Fit supervised models and learned preprocessing only on `train`. Any labeled retrieval corpus used during development must be restricted to training records. Use `dev_seen` for validation, prompt selection, threshold tuning, and model selection. Reserve `test_seen` for final held-out multimodal evaluation; do not tune using its results. Store predictions before the evaluator joins ground truth using meme ID and split.

Both unseen splits are retained. The 400 available `dev_unseen` examples form a balanced subset with 200 non-hateful and 200 hateful records, whereas the full split has 340 non-hateful and 200 hateful records. All 140 missing images are non-hateful. The available subset must therefore not be presented as the full benchmark. `test_unseen` has no local images but may support future text-only experiments. The two dev splits share 400 records, so their metrics are not independent.

Report exact caption overlap with the training set when assessing generalization, and consider separate results for seen and unseen captions and conflicting-caption examples. The available image hashes show no exact train-to-evaluation matches. Unexpected exact hash overlap should be investigated before results are reported. SHA-256 does not establish that resized or visually similar content is absent.

| Metric | Interpretation |
|---|---|
| Accuracy | Overall fraction of correct predictions |
| Precision | Among memes predicted hateful, the fraction actually labeled hateful |
| Recall | Among hateful memes, the fraction correctly identified |
| F1-score | Harmonic mean of precision and recall for the hateful class |
| ROC-AUC | Ranking quality across decision thresholds; requires meaningful continuous scores |
| Confusion matrix | Counts of correct and incorrect predictions by class |
| Explanation quality | Whether the explanation is relevant, grounded in evidence and free of unsupported claims |

A hard-label-only classifier should not report a meaningful threshold-ranking ROC-AUC without suitable scores. If the LLM produces a confidence score, its interpretation and calibration must be assessed separately. Explanation quality should be reviewed using a defined rubric on a sample; the dataset provides classification labels, not reference explanations.

### Testing, verification and operations

The synthetic test suite covers metadata validation, shared split membership, image status, schema constraints, manifest generation, pagination and filtering, label isolation, competing publication, and rebuild recovery. All 15 tests passed according to the post-rebuild implementation report.

| Verification | Reported result |
|---|---|
| `images` row count | 12,140 |
| `memes` row count | 12,140 |
| `dataset_splits` row count | 12,540 |
| Valid unique images | 10,000 |
| Missing unique images | 2,140 |
| Split memberships with valid images | 10,400 |
| Original/rebuilt table comparison | Exact row parity across all three tables |
| `PRAGMA integrity_check` | `ok` |
| `PRAGMA foreign_key_check` | Zero violations |
| Active schema version | 1 |
| Accidental overwrite protection | Normal ingestion refuses to replace the active database |
| Automated tests | 15/15 passed |

Normal ingestion can be run from the project root with the configured environment:

```bash
conda activate hateful-memes
python -m src.database.ingestion
```

This command creates a new database when no active output exists. If one already exists, use the documented rebuild procedure rather than deleting it or expecting normal ingestion to overwrite it. The original backup should be retained locally as needed for recovery.

Run the test suite independently with:

```bash
python -m unittest discover -s tests -v
```

The implementation should continue to use bounded retrieval, parameterized queries, transactional writes, local ignored data artifacts, and focused synthetic tests as later modules are added.

## Assumptions and Considerations

- The project is a research prototype, not a production moderation service. The developer's local dataset is the current source of truth for ingestion.
- Original captions, image files, labels, and split membership must be preserved. Repeated captions and similar visual templates may be intentional confounders rather than defects.
- The 10,000 available images are sufficient for initial multimodal development on the three complete splits, but not for full extended benchmark evaluation.
- CPU processing is the default. Expensive feature extraction should be benchmarked on small samples and cached before large batch runs.
- SQLite is appropriate for the present data volume and local workflow. Migration to a server database is not required unless later concurrency or deployment needs justify it.
- Classification and agent performance are not established yet. More features, larger models, or more agents do not guarantee better results.
- Any remote model use is conditional on feasibility and applicable data-use permissions. The project should retain a local development path.
- Dataset and meme content must be handled as untrusted input. Captions or OCR text should be treated as data, not instructions to agents or LLMs.

## Risks and Dependencies

| Risk / dependency | Impact | Mitigation or decision |
|---|---|---|
| Limited compute | Slow CPU vision inference or inability to run large models | Choose lightweight candidates, benchmark on samples, cache features |
| Incomplete unseen images | Full extended multimodal benchmark cannot be reproduced | Use complete splits initially; preserve unseen metadata and report coverage |
| Label-dependent missingness | Available `dev_unseen` subset has altered class distribution | Report subset results separately; do not present as full benchmark |
| Repeated captions and shared dev records | Memorization and correlated validation results | Retain records, document overlap and evaluate generalization slices |
| Visually similar memes | Possible visual-template overlap not captured by exact hashes | Keep as expected dataset characteristic; state limitation of SHA-256 checks |
| Ground-truth leakage | Artificially inflated model performance | Separate label-free inputs and evaluator access; restrict agent tools and filesystem access |
| Dataset bias and ambiguous language | False positives or negatives, especially around identity terms | Evaluate class-specific metrics and errors; avoid treating identity words as automatic hate indicators |
| Inaccurate image descriptions | Missing or misleading visual context can affect classification | Sample-check descriptions and test their contribution with ablations |
| LLM reasoning and explanation errors | Unsupported predictions, hallucinated context, inconsistent explanations | Structured outputs, evidence-grounded prompts and explanation review |
| External API availability, cost and data-use conditions | May limit LLM experiments | Keep APIs optional and compare with local baselines |
| Dataset or image changes | Previously extracted features may no longer match inputs | Use snapshot identifiers, content hashes and feature versioning |
| Database and filesystem dependencies | Missing image files, unsupported publication behavior, or stale snapshot checksum | Keep matching local paths, use supported filesystem, follow verified rebuild workflow and plan feature storage before writes |

### Current milestone and next steps

The data engineering phase has been implemented, audited, hardened, rebuilt, and reported verified. The next milestone is NLP feature extraction and a text-only baseline. The existing data layer should be reused instead of redesigned. Before downstream feature persistence, finalize feature versioning and its relationship to the immutable base snapshot. Before held-out inference, test the complete label-isolation workflow, not just the repository response.

### References

- [Hateful Memes Challenge – DrivenData](https://www.drivendata.org/competitions/64/hateful-memes/)
- [Local dataset mirror source – Hugging Face](https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data)
- Kiela et al. (2020), *The Hateful Memes Challenge: Detecting Hate Speech in Multimodal Memes*, NeurIPS.
- [Project README](README.md) for local execution, rebuild and restore procedures.
- `notebooks/01_data_exploration.ipynb` for exploratory analysis and data quality findings.
