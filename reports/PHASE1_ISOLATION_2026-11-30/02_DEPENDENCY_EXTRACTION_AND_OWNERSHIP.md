# 02 - Dependency Extraction and Ownership

| Original dependency | Extracted destination | Ownership |
|---|---|---|
| `ai.model_registry` | `clip_labeler/support/model_registry.py` | Clip Labeler-owned |
| `ai.pipeline` | `clip_labeler/support/pipeline.py` | Clip Labeler-owned |
| `ai.action_review` | `clip_labeler/support/action_review.py` | Clip Labeler-owned |
| `ai.action_tag_taxonomy` | `clip_labeler/support/action_tag_taxonomy.py` | Clip Labeler-owned |
| `ai.temporal_segments` | `clip_labeler/support/temporal_segments.py` | Clip Labeler-owned |
| `ai.dataset_audit` | `clip_labeler/support/dataset_audit.py` | Clip Labeler-owned |
| `ai.taxonomy_fusion` | `clip_labeler/support/taxonomy_fusion.py` | Clip Labeler-owned |
| `ai.yolo/*` | `clip_labeler/support/yolo/` | Clip Labeler-owned |
| `ai.cnn/cnn_model.py` | `clip_labeler/support/cnn/cnn_model.py` | Clip Labeler-owned |
| `utils.executable_resolver` | `clip_labeler/support/executable_resolver.py` | Clip Labeler-owned |
| `utils.video_tag_names` | `clip_labeler/support/video_tag_names.py` | Clip Labeler-owned |
| `tools.logger` | `clip_labeler/support/logging_adapter.py` | Clip Labeler-owned |

The export/audit/dataset modules use only copied Clip Labeler support. External packages remain third-party dependencies documented in the requirements files.
