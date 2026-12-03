## Initial EDA Findings

- Successfully loaded all five dataset splits, containing 12,540 records.
- The training dataset contains 8,500 records.
- Training class distribution: 64.48% non-hateful and 35.52% hateful.
- No missing values, duplicate IDs, duplicate image paths, or duplicate rows were identified within the splits.
- The training dataset contains 1,428 repeated text occurrences.
- Identified 636 unique captions associated with conflicting classification labels.
- Repeated captions will be retained because visual context may influence classification.

### Next Steps

- Investigate cross-split overlap and potential data leakage.
- Analyze text length and word frequency.
- Download and validate meme images.
- Design the SQL database schema.
- Implement the data ingestion pipeline.
