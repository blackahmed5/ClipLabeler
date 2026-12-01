# Clip Labeler & Dataset Builder

This package is an independent Qt application. It does not launch or modify the
legacy Girl Packer GUI.

From the repository root, launch with:

```powershell
.\run_app.ps1
```

From another working directory, invoke the absolute path to the root-level script.
The launcher uses the project's `.venv_clip_labeler`, verifies PySide6, and
starts the visible Qt application. `run_clip_labeler.ps1` remains a compatibility
alias. Video import opens the project `samples/` directory by default and still
allows selecting a video elsewhere. Video import, frame decoding, and WebM
export require FFmpeg, FFprobe, and OpenCV; configure FFmpeg tools on `PATH`
when they are not discoverable.

Persistent application state is project-local: the database is
`data/clip_labeler.sqlite3`, settings are in `config/settings.ini`, logs are in
`logs/`, and temporary files are in `temp/`. These paths resolve from the
repository root and ignore `CLIP_LABELER_HOME`, `LOCALAPPDATA`, XDG settings,
and the current working directory. Model checkpoints, class maps, candidate
artifacts, manifests, and managed training datasets resolve under the
project-local `models/` directory.
Temporary frames, thumbnails, inference inputs, and export-processing files are
cleaned up after their operation or at application shutdown. The database was
copied from the protected source into the project-local `data/` directory; the
source remains unchanged and is not used at runtime. A short-lived
destination-side staging file/directory may be
used when an export crosses volumes so publication remains atomic.

The permanent dataset root defaults to `<project>/models/datasets`; the
Settings page can select a dataset root, persisted in the per-user Clip Labeler
project-local settings file. Changing the active root does not move existing files. Dataset
versions are isolated by model task:
`datasets/yolo_action_event/vN/` and
`datasets/action_group_classifier/vN/`. Per-task size, sample-count, warning,
and minimum-free-space quotas are configured independently in
`dataset_quotas` (both storage limits default to 5 GiB). YOLO export requires
approval before creating a later version; the reviewed Action collector rotates
automatically when its current version reaches a quota. Existing versions are
never overwritten.

Developer Mode has exactly two top-level dataset workspaces. **CNN Dataset**
contains in-workspace sections for managed samples, legacy samples, Action
suggestions, and candidate audit/training/activation/restore controls. Its
managed browser preserves the selected version and sample when they remain
available after a refresh, and previews the saved crop beside its provenance.
Action CNN predictions are produced only for crops found by YOLO Clip
inference; there is no standalone CNN inference or managed-sample editing
screen. The legacy `action_classifier_data` ImageFolder is separately browsable
and read-only. Its Train/Validation folders and canonical nine-class labels are
audited in place; it can be selected explicitly as a candidate-training source
without copying or merging it into the managed pool. Training is blocked for
invalid images, unknown classes, class-map mismatches, missing classes, or
exact train/validation duplicates. Legacy source-video provenance is absent
and is not inferred. Its audit also reports dimensions, lightweight image-quality
indicators, exact duplicates, and difference-hash near-duplicate candidates;
these metrics are review signals, not semantic label validation. Human review
decisions are appended to a separate SQLite review table and never modify legacy
images or labels. **YOLO Dataset** contains separate in-workspace sections for
the managed Inspector, Clip-based detection review and correction, and managed
dataset export. Its browser previews each source frame with boxes rendered from
that sample's stored YOLO label file, beside its class, review, and provenance
details. Successful managed exports report the persisted frame-sample count and
destination; expandable details include version and manifest identity. Export
prepares data only. YOLO model status displays registry version/class metadata
and registered checkpoint file presence; it does not load or validate weights.
The read-only training-data audit uses `yolo_data/data_classes.yaml` under the
configured dataset root, separate from managed exports. It found 402 train and
251 validation images with the exact 32-class mapping, no missing/orphan labels,
unreadable images, or exact cross-split duplicates. Training is blocked by one
zero-width box at `dataset/labels/train/81585669_003_f6de.txt:8` and no
`location_bar` examples in the train split. A nested archived YAML starts with
notebook magic and is not the trainer configuration. Developer Mode runs this
audit in a background worker and displays the blockers without editing the
dataset or starting training.

The standalone `YOLOModel.train` accepts a YAML path and caller-supplied output
checkpoint, so it can be called without `TrainerManager`; a separate output
path avoids replacing the active checkpoint. The function does not protect
against a caller selecting the active path, overwrites its chosen output, and
only returns a boolean. The legacy `TrainerManager.train_all_models` always
attempts its CNN stage first and reads the YOLO pool from `assets/yolo_data_pool`.
The workspace therefore audits the configured legacy dataset but does not
expose training without a guarded background progress/result flow. YOLO
activation and application-managed training history are unavailable. Historical
Ultralytics run artifacts, including a `results.csv` and `best.pt`/`last.pt`,
exist under the legacy dataset directory, but are not integrated as verified
model status or training history. Inspector sample previews are read-only and do not edit managed
files. In-place Action sample edits are not
supported: even a `collecting` version accepts new complete groups only, and
each crop label is tied to verified Clip/frame annotation provenance. Correct
the source annotation in Workspace and collect a new group. In-place edits to
YOLO snapshots are also unavailable: `validated` exports are immutable, and
the generic YOLO builder supports appends but has no sample-update operation.
Correct source frame annotations through the existing suggestion workflow and
export an approved later version; prior versions remain unchanged.

The reviewed Action collector (`action_group_classifier`) records `collecting`
and `finalized` lifecycle states in its manifests. Only the collecting version
accepts new samples; finalized versions are immutable. Automatic quota rotation
uses an Action-only journal and same-task staging directory; a pending transaction
is recovered before the next Action mutation. If recovery cannot verify the
transaction, mutations stop and the journal and data are preserved for review.
Legacy Action manifests without a state are reported as `legacy_unknown` and
remain read-only; validation does not migrate or rewrite them.

YOLO has a separate version and approval policy. Creating a later YOLO version
requires explicit approval; Action's collecting/finalized states, rotation
journal, and automatic rotation do not apply. A managed YOLO export is published
as a validated snapshot (`state: validated`) in the trainer-compatible format.

## Clip workspace

The application opens directly to one annotation workspace: a status-filtered
Clip Browser on the left, a Qt Multimedia preview and interactive timeline in
the center, and a tagging inspector on the right. Main Tags, per-tag content
attributes, optional classification modifiers, and General Sub Tags are visible
in that inspector. Main Tags are selected from collapsible UI-only semantic
groups. Related clothing, oral/contact, and manual sections are nested beneath
their own expandable parents; `sex` and `student` remain in Other / General.
The UI grouping does not rewrite canonical identifiers or assign model classes;
the current owner-supplied Action mappings are described below. Historical Ignore Tag
values are shown as preserved migration evidence rather than new General Sub Tag
choices; dataset management, suggestions, Training & Exports, and Settings are in
**More tools**. Startup maximizes to the available display geometry. The compact
workspace is designed for 1366×768 and supports a 960×600 minimum window; the
tagging inspector scrolls independently so its sections remain accessible while
the preview keeps the largest practical central area. The preview has transport,
seeking, frame stepping, and playback speed controls. The clip browser uses
decoded midpoint frames in a per-run temporary directory. Video metadata/hash
import, thumbnail decoding, and model inference run on background workers;
playback continues through Qt Multimedia rather than frame-by-frame OpenCV
refreshes. The timeline supports zoom and horizontal scrolling, with a
rejected-interval visibility toggle. With the Clip Browser focused, Up/Down
selects the previous/next clip in the current filter.

Each launch starts a clean normal-user workspace: the Default Annotation Dataset
is selected when it exists (otherwise the active or first dataset is selected),
but no source video or clip is automatically reopened. Existing datasets, clips,
annotation revisions, exports, and settings remain stored; users can select
their source and clip when ready. Unsaved annotation edits continue to use the
existing save/discard/cancel protections.

Select clips for batch export with each clip's **Export** checkbox in the
browser. The workspace shows the selection count and **Batch Export Selected**
exports only those checked clips. Both single-Clip and batch export ask for an
output root; the application creates a `feeds/` subdirectory inside it and
writes each exported WebM file, its existing provenance sidecar, and the batch
manifest there. Export runs in the background and reports per-clip progress,
completion, per-clip failures, and the manifest path; individual failures do
not stop the remaining clips from exporting. Existing exports are not
overwritten. Batch-export filenames use the canonical final classification
derived from Main Tags and General Sub Tags, followed by a per-classification
sequence such as `female_lick_pussy-bedroom_1.webm` and
`female_lick_pussy-bedroom_2.webm`. Numbering is scoped to the selected
destination's `feeds/` directory, continues around existing video or sidecar
collisions, and does not use clip IDs, timestamps, or source filenames. The
`only` and `ignore` modifiers remain annotation metadata; `not` retains its
existing canonical-tag behavior.

Clips created from manually selected boundaries are saved as proposals and can
be adjusted, accepted, or rejected. **Generate AI Proposals** runs the shipped
YOLO checkpoint in a background worker, groups sampled `action_event`
detections, and refines candidate boundaries with targeted frame samples.
Generated intervals remain unclassified Proposed clips: checkpoint, source,
sampling, confidence, and detection provenance are retained, and estimated
boundaries carry explicit uncertainty. Generation can be cancelled; duplicate
runs are blocked unless regeneration is explicitly confirmed. No Main Tags or
human annotations are assigned automatically. This is review-oriented temporal
grouping, not semantic segmentation. Older clips that have no workflow record
appear as Existing with review history explicitly unrecorded. The v4 migration
adds workflow status without assigning an acceptance state to those clips.
**Add Clip** captures the player's current position, proposes a 10-second
interval, and clamps it to the source end and configured maximum. The maximum
defaults to 14 seconds and is selectable from 8 to 14 seconds in Settings; the
preference is stored in the application's settings file. Shorter clips remain
valid. The Inspector's manual proposal boundaries default to a 10-second
interval from the source start, clamped to the source duration.

Developers can opt into aggregate analysis timings by calling
`Pipeline.action_video_frame_results(..., collect_performance=True)`. The result
includes video-open/metadata, sample selection, frame seeking/decoding, frame
identity hashing, total YOLO detection, optional Action crop/CNN, grouping, and
progress-callback emission durations with sample/inference counts. A rejected
seek, in-range read failure, or decoded-frame identity mismatch is returned as
a structured diagnostic and makes the overall analysis fail rather than
returning a successful result from only the remaining samples. Diagnostics
include decoder backend, requested and reported frame positions, video
metadata, worker thread, and whether later samples recovered. No automatic
retry is performed. A failed in-range sample is not classified as normal EOF.
The Qt preview displays non-empty `QMediaPlayer` playback errors through its
error signal; it is separate from the OpenCV readers used for analysis and
frame extraction. This does not enable per-frame logging. The current pipeline
does not persist analysis results to SQLite; progress callback timing measures
signal emission, not the GUI's refresh time, and YOLO's internal
resize/preprocess/inference/postprocess stages are not independently
attributable through the current wrapper.

## Annotation feedback

The application imports videos by reference, stores source hashes and media
metadata, versions clip boundaries, and saves append-only annotation revisions.
Main Tags have optional per-tag content attributes and an optional mutually
exclusive `not`/`only`/`ignore` classification modifier; General Sub Tags remain separate.
Legacy Sub Tag `only` and Ignore Tag values are preserved with source information
and migrated only when their Main Tag association is unambiguous. Human
creation/correction, AI acceptance, review state, actor, taxonomy version, and
suggestion provenance are persisted independently.
The Annotation Dataset tab previews the selected Clip's source video with
playback and seeking controls, its temporal boundaries, and the latest
annotation context. Missing media is shown as a preview error rather than
replaced with unrelated content. The preview reuses the Video & Clips Qt
Multimedia component; the inactive preview is paused to avoid concurrent
playback.

The **YOLO Dataset** workspace can run the shipped detector on the selected
Clip's midpoint or at the current Workspace preview position. It records
checkpoint, class mapping, confidence, timestamp, source-frame identity, and
box. Available Action CNN output remains `experimental_unvalidated`; its
suggestions appear separately in **CNN Dataset** and are never mapped to a
Main Tag. Accept/reject/correct decisions are append-only. Inference runs in a
worker with its own SQLite connection so it does not block the interface or
share a thread-bound connection. AI proposal generation runs in an isolated
subprocess so a native video/inference crash is reported without terminating
the UI. Model and OpenCV CPU thread counts are bounded in that subprocess. Main
Tag attributes and categorized General Sub Tags use compact, scrollable
multi-selection lists. The taxonomy's ordering, cardinality, mutually-exclusive
attribute pair, and per-Main-Tag association remain intact. Feedback summaries
report review decisions, not model accuracy.

## Export boundaries and model limits

Normal clip WebM export is independent of Training Datasets and writes a
provenance sidecar. Multi-Clip WebM batch export writes per-Clip sidecars and a
batch manifest containing successful exports and per-Clip failures. These
user-facing files stay under the selected output root's `feeds/` directory;
normal export neither creates nor updates managed training manifests and never
copies Action crops into the export folder. The application separately attempts
managed CNN Action collection after a successful clip export; collection is
reported independently and requires a verified Action annotation plus a complete
set of reviewed `action_event` crops. The export result dialog distinguishes
added, already-present, waiting, ineligible, failed, and quota-limited outcomes.
Action samples are reported as collected only after the managed manifest, SQLite
sample receipt, per-sample provenance record, and image file/hash agree.
YOLO collection is not triggered by WebM export: it remains a separate explicit
dataset-export action consuming reviewed frame annotations and their stored
bounding boxes. Corruption State has no automatic collection because the current
annotation schema does not associate state labels with a person/face/crop.
Clip and
Training Dataset exports run in background workers
with their own SQLite connections, keeping long media work off the UI thread.
Closing the application requests proposal and Action-training cancellation and
waits for active workers before closing the database. YOLO detection Dataset
Export is a separate, versioned operation containing real decoded frames, the
unchanged 32-class YOLO mapping, source-group splits, and a manifest. Managed
YOLO exports enforce their task-specific quotas and require approval before
publishing a later version; reviewed Action collection rotates automatically by
complete three-crop group. The incremental task builder stages and validates
sample files before publishing them and records file hashes, sample
provenance, split assignments, class-map contract, version metadata, and quota
state in each version's manifest. This provenance store is not itself a
trainer-compatible export; only the managed YOLO exporter materializes the
existing `images/{train,val}` / `labels/{train,val}` / `data.yaml` contract.
Manifest validation checks files, hashes, labels, source/Clip/annotation
references, duplicate images, and source-group split leakage. Eligibility
defaults to verified annotations and can explicitly include reviewed or
unverified feedback;
excluded feedback remains in the Annotation Dataset.

## Reviewed Action training

The CNN Dataset workspace's Action training controls connect reviewed
annotations to a managed Action dataset. To collect evidence, verify at least
three distinct `action_event`
detections spanning at least one second, and verify the Clip annotation
separately. The collector selects three frames and requires an unambiguous
owner-supplied Main Tag-to-Action mapping. The crops must be non-near-duplicates,
and their source-frame index, timestamp method, dimensions, and SHA-256 must be
reproducible. All three crops are published together into one dataset version;
a failed group commit rolls back the published members, while recovery refuses
to manifest an incomplete group. Each crop remains a separate sample with its
own frame, source, Clip revision, event, annotation, and crop provenance.
Collection runs in the background after review and writes only under the
configured managed root's `action_group_classifier/vN/` version, with its
manifest and provenance. It decodes the annotated source frame, applies that
verified `action_event` box, and rejects a frame whose identity differs from
the reviewed evidence. This workflow is independent of normal export:
exporting a WebM never creates, moves, or qualifies a training sample, and
training data is never written under the user's `feeds/` destination.

The current owner decisions map `rimjob` to Licking and `fuck_thighs` to Manual
Stim; `orgasm` is an Attribute attached to an individual Main Tag. It is not a
standalone Main Tag, a General Sub Tag, or an independent CNN candidate.
`flash_*` is
temporarily mapped to Undress and marked provisional in the taxonomy file.
Unmapped or multi-class Main Tag combinations are not guessed and cannot be
collected. A revised Clip, annotation, or frame invalidates its old samples
for training without rewriting their historical manifests. Collection places
the whole group in a new Action dataset version when the current version cannot
fit it under either its configured byte or sample-count quota. If the group
cannot fit an empty version, collection fails without a partial commit.
Cross-version duplicate images and source-split leakage are rejected. The
legacy Action folders are not read or modified.

Candidate training runs in a background worker on CPU and requires every one
of the nine Action classes in both source-video train and validation splits.
The trainer uses the existing 224×224 ImageNet preprocessing and ResNet-18
architecture, trains the model weights on managed crops, and reports
per-class metrics, expected calibration error, and multiclass Brier score.
These are held-out split measurements, not an accuracy guarantee or quality
threshold. Each run writes a unique checkpoint, class map, class-map version, per-sample
provenance, and source-manifest hashes under
`<Clip Labeler home>/models/action/candidates/`;
it never overwrites the active checkpoint. Activation requires an explicit confirmation and atomically updates
`<Clip Labeler home>/models/action/action_active.json`. No model checkpoints are
included in the standalone project. The CNN Dataset workspace also provides an explicit, history-preserving
restore to the shipped model. YOLO and Asset checkpoints are unaffected. The
ordinary Action inference safety gate remains unchanged.

The YOLO Dataset export controls remain preparation/export tools for their
existing YOLO target; the Action target is intentionally omitted because Action
training consumes reviewed crops through the CNN Dataset workspace.
These controls do not activate or overwrite classifier checkpoints.

SQLite migrations run only on the independent Clip Labeler database.
Automated tests explicitly inject isolated temporary database paths and never
use the original project's application database. Repository samples and legacy
datasets are not migrated or modified.

## Read-only validation

The opt-in validator checks an explicitly supplied SQLite database in
read-only mode, validates its stored taxonomy snapshots and annotation/training
label records, and can inspect managed or external datasets when their paths
are explicitly supplied. It never runs migrations or creates a default dataset
scan. For example, from the repository root:

```powershell
& .\.venv_clip_labeler\Scripts\python.exe -m clip_labeler.read_only_audit `
  --database <explicit-database-path>
```

Add `--dataset-root`, `--yolo-config`, `--asset-cnn-root`, or
`--action-cnn-root` only for paths that should be audited. Near-duplicate
candidates are informational and still require human review.
