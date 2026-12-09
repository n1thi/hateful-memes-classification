# Hateful Memes data pipeline

This repository builds a local SQLite database from the Hateful Memes JSONL
annotations and image files. The exploratory notebook is in
`notebooks/01_data_exploration.ipynb`.

## Run the pipeline

Use Python 3.11. Place the five split JSONL files (`train`, `dev_seen`,
`dev_unseen`, `test_seen`, `test_unseen`) in `data/raw/` and the associated
images in `data/raw/img/`. Keep the dataset license with the local data.

From the project root:

```bash
conda activate hateful-memes
python -m pip install -r requirements.txt
python -m src.database.ingestion
python -m unittest discover -s tests -v
```

The pipeline creates `data/hateful_memes.db` and reports table counts,
split coverage, checksum overlaps, and SQLite integrity results. A successful
run publishes the verified database from a temporary directory on the same
filesystem. If a database already exists, move it aside before rebuilding.
The image directory must contain at least one usable referenced image.
Keep source data and generated databases local.

### Rebuild an existing database

Close all database clients before running the offline rebuild:

```bash
python -m src.database.rebuild --replace
```

The rebuild checks the existing schema, validates a staged candidate, and
compares all rows before replacing the active database. It saves the original
as `data/hateful_memes.backup-<UTC timestamp>.db`. Restore it by moving the
active database aside and copying the backup back to `data/hateful_memes.db`
while clients are closed.

Find the active database's manifest with:

```bash
python -c 'from src.config import DATABASE_PATH; from src.data.manifest import manifest_path; print(manifest_path(DATABASE_PATH))'
```

The manifest under `data/manifests/` records checksums, schema version, source
revision when verified from local cache, and expected and observed coverage.
Its filename is the SHA-256 digest of the published database.

## Pipeline modules

| Module | Responsibility |
|---|---|
| `src.config` | Project-relative paths, required fields, and supported splits |
| `src.data.loader` | JSONL parsing and combined pandas DataFrame, with decimal IDs converted to integers |
| `src.data.validator` | Annotation checks, Pillow verification and decoding, and chunked SHA-256 hashing |
| `src.data.preprocessor` | Normalized DataFrames, caption counts, and key validation |
| `src.database.connection` | SQLite engine with foreign keys enabled for each connection |
| `src.database.schema` | SQLAlchemy Core tables, constraints, and indexes |
| `src.data.manifest` | Source and image fingerprints, local revision verification, and database-bound provenance |
| `src.database.ingestion` | Transactional bulk inserts, SQL verification, and atomic publication |
| `src.database.rebuild` | Offline verification, backup, and safe replacement |
| `src.database.repository` | Split-scoped label-free retrieval and separate ground-truth retrieval |

## Database schema

| Table | Key | Contents |
|---|---|---|
| `images` | `image_path` | One row per referenced path, with availability and validity flags, nullable image characteristics, and SHA-256 |
| `memes` | `meme_id` | One row per meme ID, a foreign key to `images`, original caption, and character and whitespace-delimited word counts |
| `dataset_splits` | `(meme_id, split)` | One row per split membership, with a foreign key to `memes` and the original binary label |

The pipeline retains repeated captions and all split memberships. The 400 memes
shared by both dev splits have two membership rows each. Image hashes identify
exact file-content matches. Cross-split hash counts include shared image paths.

## Dataset coverage

The local mirror provides 10,000 images for 12,140 referenced paths.
`train` (8,500), `dev_seen` (500), and `test_seen` (1,000) have full image
coverage. `dev_unseen` has 400 of 540 images, and all 140 missing images
belong to label 0. `test_unseen` has none of its 2,000 images. The database
retains all 12,540 annotations, including both unseen splits.


## Retrieval and evaluation

Configure `ClassifierRepository` with an explicit set of allowed splits. Its
`get_meme` and `list_memes` methods return structured inputs with captions,
image paths, and metadata. Authorized training and evaluation code use
`GroundTruthRepository` separately. Future agents should receive only
structured tool responses and have no direct access to the database or
arbitrary SQL. This interface is an application-level boundary.

Use `train` for fitting, `dev_seen` for model selection, and `test_seen`
for final multimodal evaluation. See the [data engineering design](Design.md)
for schema details, provenance, and the evaluation protocol.
