# User Decisions Required

No decision was needed to complete this read-only inventory. The following choices should be made before any future data movement, training, activation, or historical-record cleanup.

1. **YOLO data source and scope:** Identify an approved project-local dataset source and confirm how existing annotations may be eligible for a separately versioned YOLO export. Do not treat the sample-video folder or the old README counts as training data.
2. **Action data source:** Choose between collecting new provenance-bearing managed Action crops and explicitly approving an existing legacy ImageFolder if one is later identified. Keep Action experimental until crop equivalence and held-out semantic quality are established.
3. **Test-set policy:** The inspected training paths use train/validation; agree on a model-owned, source-separated held-out test split and evaluation criteria before any training. Do not manufacture test examples.
4. **Asset model disposition:** Decide whether Asset is intentionally retired/unused or has a separately approved source for its missing checkpoint, class map, and training dataset. No external model should be restored by assumption.
5. **Historical database provenance:** Decide whether old Girl Packer checkpoint strings in the existing suggestion/proposal records must remain immutable historical provenance or whether a future, explicitly approved migration is desired. Current project-local registry resolution is distinct from these stored strings; this audit did not modify them.
6. **Documentation discrepancy:** The root README describes a YOLO dataset no longer present in the scanned project. Decide separately whether to refresh that documentation after confirming the historical source and intended workflow.

No training, model activation, dataset creation/copy, checkpoint substitution, database edit, or protected-project access occurred during this audit.
