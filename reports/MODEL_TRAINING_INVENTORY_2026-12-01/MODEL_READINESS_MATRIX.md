# Model Readiness Matrix

Readiness is separated into technical availability, application wiring, and training-data readiness. Technical compatibility does not establish semantic accuracy.

| Model | Registered | Local artifacts | Application usage | Existing DB evidence | Data readiness | Overall assessment |
|---|---|---|---|---|---|---|
| YOLO | Yes | Checkpoint and class map present; hashes match manifest. Prior manifest records technical load/synthetic inference verification. | On-demand detection for Developer Mode suggestions and AI proposals. | 6 historical detection suggestions; proposal-run records exist. Stored rows point at historical Girl Packer paths, not the current runtime resolution. | Not ready for training from current project contents: one draft DB record, zero versions/labels/examples, and no local image/label/YAML dataset. | **Technically available for current review workflows; semantic quality not established; no current training dataset.** |
| Action CNN | Yes | Checkpoint and class map present; hashes match manifest. Prior manifest records strict state-dict load/synthetic inference verification. | Conditional `action_event`-crop inference only; experimental mode currently enabled. | 1 historical Action suggestion with `experimental_unvalidated`; current status is corrected. | Not ready for training: empty managed owner; legacy ImageFolder absent; zero managed samples/review rows. | **Conditionally wired, not validated or activated; do not treat as production-ready.** |
| Asset CNN | Yes, as a registry entry | Checkpoint and class map missing. | Generic loader and helper code exist, but no current app workflow invocation was found. | No Asset suggestions found. | No associated dataset found. | **Unavailable and unused in the current workflow; no basis to load or train.** |

## Safety and interpretation

- Action remains `inference_state=experimental_unvalidated` and `crop_input_format_confirmed=false` in the manifest/configuration.
- The Action nine-class map and ResNet-18 architecture are unchanged; no candidate/activation state was found.
- YOLO's manifest says semantic validation was not performed. `verified_contract` describes its input/output contract, not model accuracy.
- User decisions recorded against predictions are not a held-out accuracy evaluation.
- The old README's YOLO image counts are not current filesystem evidence.

## Readiness blockers

1. No versioned, provenance-bearing YOLO training export exists in the project.
2. No managed or legacy Action training samples exist in the project.
3. There is no currently identified held-out test set or completed semantic evaluation for either available model.
4. Historical DB checkpoint references need an explicit policy if the stored rows are ever to be rewritten; they were preserved in this audit.
