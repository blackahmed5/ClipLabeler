# 03 — Project-Local Storage Structure

Authoritative root: `<Clip Labeler repository>\models\`, resolved from `REPOSITORY_ROOT` in `clip_labeler/runtime_paths.py`.

Current layout:

```text
models/
  registry/
    model_manifest.json
  yolo/
    checkpoints/
      best.pt
    class_maps/
      yolo_class_map.json
  action/
    checkpoints/
      action_classifier.pth
    class_maps/
      action_class_map.json
    candidates/                 # reserved by existing candidate workflow
  datasets/
    yolo_action_event/          # YOLO-owned versioned dataset task root
    action_group_classifier/    # Action-owned versioned dataset task root
```

The established dataset builder stores each dataset task in a separate versioned task directory with split, provenance, class-map, and content-hash metadata. This existing contract was retained instead of introducing a duplicate `train/val/test` layout. Both task roots are currently empty: no dataset contents or samples were manufactured or migrated.

The root is based on the package/repository location, not the current working directory, `CLIP_LABELER_HOME`, `LOCALAPPDATA`, or an external project.
