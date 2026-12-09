# Hateful Memes data engineering design

The completed data engineering phase converts the local Hateful Memes annotations and images into a verified, versioned SQLite snapshot. It supports repeatable local ingestion, controlled retrieval, and evaluation that keeps held-out labels outside classifier inputs. Feature extraction, classifiers, and agent orchestration are future phases.

## Solution design

The source is the local mirror of `cs5242-hateful-memes/hateful-memes-data`. The five JSONL files define split membership and ground truth. Images remain under `data/raw/img/`, and SQLite stores relative paths and measured properties. The pipeline is CPU-only. It retains original captions and images, repeated captions, all split memberships, and metadata for missing images. It uses exact SHA-256 comparisons for image content. Visually similar images remain in the corpus.

```text
JSONL files → annotation loading and validation
                                   ↓
Local image files → file checks and image metadata
                                   ↓
                     normalized DataFrames
                                   ↓
                 staged SQLite and verification
                                   ↓
                  published database and manifest
```

The notebook records exploratory analysis. The executable pipeline reads the raw inputs directly. The CLI rejects a missing image directory or a snapshot with zero usable referenced images. Missing and invalid individual images remain represented by status flags.

### Dataset findings

| Split | Metadata records | Available and valid images | Exact captions also in train |
|---|---:|---:|---:|
| `train` | 8,500 | 8,500 | — |
| `dev_seen` | 500 | 500 | 103 |
| `dev_unseen` | 540 | 400 | 83 |
| `test_seen` | 1,000 | 1,000 | 168 |
| `test_unseen` | 2,000 | 0 | 164 |

There are 12,540 split memberships, 12,140 distinct meme IDs and image paths, and 10,000 valid local images. The 400 identical records shared by both dev splits yield 10,400 memberships with valid images. There are 2,140 missing images and zero empty files, corrupted files, or byte-identical files at distinct paths. Training contains 5,481 non-hateful and 3,019 hateful records. It has 1,428 repeated caption occurrences and 636 distinct captions associated with both labels.

### Experiment protocol

- Fit learned preprocessing and supervised models on `train` only. Restrict any labeled retrieval corpus used during classifier development to training records.
- Use `dev_seen` for initial validation and model selection. Reserve `test_seen` for final held-out multimodal evaluation and keep its results out of tuning.
- Preserve both unseen splits for future experiments. Label an evaluation on the available `dev_unseen` images as a subset result. All 140 missing images are non-hateful, so the available subset is 200 non-hateful and 200 hateful records, compared with 340 non-hateful and 200 hateful in the full split.
- Interpret metrics on the two dev splits as related because they share 400 records. Report exact caption overlap with training when assessing generalization. The available image hashes show no exact train-to-evaluation matches. Treat any unexpected exact hash overlap as a potential evaluation blocker and investigate before reporting results.
- Store held-out predictions with their split and meme ID before the evaluator joins ground truth. Keep held-out labels out of prompts, retrieval responses, tool inputs, and classifier context.

## Technical design

### Database and validation

| Table | Key and relationships | Fields and invariants |
|---|---|---|
| `images` | `image_path` primary key | Nullable dimensions, aspect ratio, size in KiB, format, color mode, and SHA-256. Integer dimensions are positive when present. The ratio is positive and the size nonnegative when present. Hashes use 64 hexadecimal characters. Availability and validity are binary. Missing images have null characteristics and valid images have complete metadata. |
| `memes` | Integer `meme_id` primary key. `image_path` references `images`. | Original caption and nonnegative integer character and whitespace-delimited word counts. |
| `dataset_splits` | Composite primary key `(meme_id, split)`. `meme_id` references `memes`. | One membership per meme and split. Labels are binary integers and split names are enumerated. Labels can differ across memberships. |

The SQLite engine enables foreign keys on each connection it opens. Other clients performing writes must enable enforcement on their own connections. Storage-class checks are applied after SQLite affinity conversion, so numeric literals that SQLite losslessly normalizes to integers are stored as integers. Secondary indexes support split filtering and image-path lookup. Schema version 1 is recorded with `PRAGMA user_version`.

The loader preserves captions and normalizes source decimal ID strings to integers. Metadata validation checks nulls, types, duplicate keys, shared entity consistency, relative image paths, and train/evaluation ID and path overlap. Image validation checks presence, size, structural integrity, and decoding. It hashes each distinct referenced file in chunks and reports exact-content overlap between splits. One image is decoded at a time. Counts distinguish unavailable images from available files that fail validation.

### Provenance and publication

A local JSON manifest records the repository, locally verifiable revision, five JSONL checksums, referenced image inventory digest, snapshot identifier, database digest, schema version, expected and actual counts, validation outcomes, per-split coverage, and UTC validation time. Local revision verification matches annotation Git blob IDs and available image LFS hashes against the cached Hub tree. The revision is null when that evidence is unavailable or fails verification.

The snapshot ID derives from source information and a deterministic digest of referenced image paths with their observed hashes or missing markers. It is independent of the UTC validation time. Expected counts describe the audited mirror revision. General validation checks relationships, data quality, usable images, and database integrity for the inputs actually present.

The database and its manifest are staged locally. Bulk inserts run in dependency order within a transaction. SQLite integrity, foreign keys, counts, and joined split coverage are checked before commit. The manifest is published first at `data/manifests/<database-sha256>.json`. A no-overwrite hard link then publishes the database. If publication stops between those operations, the unused manifest cannot be mistaken for provenance of different active database bytes.

For a schema rebuild, close all clients before running the explicit replacement command. The rebuild checks the existing schema and integrity, ingests a separate candidate, and compares all three tables row for row. Unknown schema objects or changed rows stop replacement. The original is copied to a verified local backup before atomic replacement. The filesystem must support hard links and same-filesystem atomic replacement. Schema changes are handled by this rebuild workflow.

### Retrieval and ground-truth isolation

`ClassifierRepository` requires a caller-supplied split allowlist. Single-record retrieval requires an explicit split. Batch retrieval uses an exclusive meme-ID cursor and a bounded batch size. Queries can require an available image or a valid decoded image. Returned `MemeInput` records contain the original caption, relative image path, and image metadata. The query and response omit labels.

`GroundTruthRepository` is a separate interface for authorized training and evaluation code. It returns labels scoped to explicitly allowed splits. Both interfaces use SQLAlchemy queries and read-only SQLite connections. The trusted host chooses the allowlists and exposes only bounded operations to future agents.

This is an **application-level boundary, not a security sandbox**. Future autonomous agents must receive structured label-free records through a host-controlled interface and have no direct filesystem access to the labeled database or unrestricted SQL execution. Run any component that needs stronger isolation outside the classifier trust boundary.

### Verification and operations

The synthetic suite covers source validation, image failures, schema constraints, provenance, pagination and filtering, label isolation, competing publication, and rebuild recovery. The rebuild command requires exact row parity with the original database. Run the test suite and use the manifest and SQL checks to verify a deployed local snapshot. See [README.md](README.md) for commands.
