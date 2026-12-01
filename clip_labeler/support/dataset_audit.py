"""Read-only audits for YOLO and ImageFolder CNN datasets."""

import hashlib
from pathlib import Path
import ast

from .model_registry import ACTION_CLASSES, ASSET_CLASSES, YOLO_CLASSES

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def validate_split_class_maps(train_dataset, val_dataset):
    """Reject ImageFolder splits whose labels refer to different classes."""
    train_map = getattr(train_dataset, "class_to_idx", None)
    val_map = getattr(val_dataset, "class_to_idx", None)
    if not isinstance(train_map, dict) or not isinstance(val_map, dict):
        raise ValueError("Train and validation datasets must expose class_to_idx mappings")
    if train_map != val_map:
        train_only = sorted(set(train_map) - set(val_map))
        val_only = sorted(set(val_map) - set(train_map))
        remapped = sorted(name for name in set(train_map) & set(val_map)
                          if train_map[name] != val_map[name])
        raise ValueError(
            "Train/validation ImageFolder class mappings differ; "
            f"train_only={train_only}, val_only={val_only}, remapped={remapped}. "
            "Correct the dataset folders explicitly before training."
        )
    return dict(train_map)


def _image_info(path):
    try:
        from PIL import Image
        with Image.open(path) as image:
            image.verify()
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        digest = hasher.hexdigest()
        return None, digest
    except Exception as exc:
        return str(exc), None


def _hash_segments(value, segment_count):
    base_width, remainder = divmod(64, segment_count)
    offset = 0
    for index in range(segment_count):
        width = base_width + (index < remainder)
        yield index, (value >> offset) & ((1 << width) - 1)
        offset += width


def _candidate_pairs(left_hashes, right_hashes, threshold=6):
    if threshold < 0 or not left_hashes or not right_hashes:
        return
    same_collection = left_hashes is right_hashes
    if threshold >= 64:
        for left_index, left_hash in enumerate(left_hashes):
            start_index = left_index + 1 if same_collection else 0
            for right_index in range(start_index, len(right_hashes)):
                right_hash = right_hashes[right_index]
                distance = (left_hash ^ right_hash).bit_count()
                if distance <= threshold:
                    yield left_index, right_index, distance
        return

    # Any pair within the threshold must share at least one of threshold+1 chunks.
    segment_count = int(threshold) + 1
    buckets = {}
    for right_index, value in enumerate(right_hashes):
        for segment in _hash_segments(value, segment_count):
            buckets.setdefault(segment, []).append(right_index)

    for left_index, left_hash in enumerate(left_hashes):
        candidates = set()
        for segment in _hash_segments(left_hash, segment_count):
            candidates.update(buckets.get(segment, ()))
        for right_index in sorted(candidates):
            if same_collection and right_index <= left_index:
                continue
            distance = (left_hash ^ right_hashes[right_index]).bit_count()
            if distance <= threshold:
                yield left_index, right_index, distance


def _difference_hash(path):
    from PIL import Image
    with Image.open(path) as image:
        pixels = list(image.convert("L").resize((9, 8)).getdata())
    bits = 0
    for row in range(8):
        for column in range(8):
            bits = (bits << 1) | int(pixels[row * 9 + column] > pixels[row * 9 + column + 1])
    return bits


def audit_sample_overlap(samples_root, dataset_roots, *, near_duplicate_distance=6):
    """Compare sample images with themselves and available training images."""
    samples_root = Path(samples_root)
    sample_paths = [path for path in sorted(samples_root.rglob("*"))
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    datasets = []
    for dataset_name, root in dataset_roots.items():
        root = Path(root)
        paths = [path for path in sorted(root.rglob("*"))
                 if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES] if root.is_dir() else []
        datasets.append((dataset_name, root, paths))

    sample_info = []
    corrupt_samples = []
    for path in sample_paths:
        error, digest = _image_info(path)
        if error:
            corrupt_samples.append({"path": str(path), "error": error})
            continue
        sample_info.append((path, digest, _difference_hash(path)))

    sample_duplicates = {}
    for path, digest, _ in sample_info:
        sample_duplicates.setdefault(digest, []).append(str(path))
    exact_sample_duplicates = [paths for paths in sample_duplicates.values() if len(paths) > 1]
    near_sample_duplicates = []
    sample_hashes = [item[2] for item in sample_info]
    for left_index, right_index, distance in _candidate_pairs(
        sample_hashes, sample_hashes, near_duplicate_distance
    ):
        left_path, left_digest, _ = sample_info[left_index]
        right_path, right_digest, _ = sample_info[right_index]
        if left_digest != right_digest:
            near_sample_duplicates.append({
                "left": str(left_path),
                "right": str(right_path),
                "difference_hash_distance": distance,
            })

    dataset_results = {}
    for dataset_name, root, paths in datasets:
        exact_matches = []
        near_matches = []
        dataset_hashes = {}
        for path in paths:
            error, digest = _image_info(path)
            if error:
                continue
            perceptual_hash = _difference_hash(path)
            dataset_hashes[digest] = (path, perceptual_hash)
        dataset_items = list(dataset_hashes.items())
        dataset_perceptual_hashes = [
            value[1] for _, value in dataset_items
        ]
        for sample_path, sample_digest, _ in sample_info:
            if sample_digest in dataset_hashes:
                exact_matches.append({"sample": str(sample_path),
                                      "dataset_image": str(dataset_hashes[sample_digest][0]),
                                      "sha256": sample_digest})
        for sample_index, dataset_index, distance in _candidate_pairs(
            sample_hashes, dataset_perceptual_hashes, near_duplicate_distance
        ):
            sample_path, sample_digest, _ = sample_info[sample_index]
            dataset_digest, (dataset_path, _) = dataset_items[dataset_index]
            if sample_digest != dataset_digest:
                near_matches.append({
                    "sample": str(sample_path),
                    "dataset_image": str(dataset_path),
                    "difference_hash_distance": distance,
                })
        dataset_results[dataset_name] = {
            "root": str(root), "image_count": len(paths),
            "exact_matches": exact_matches, "near_duplicate_candidates": near_matches,
        }
    return {
        "sample_root": str(samples_root), "sample_image_count": len(sample_paths),
        "sample_exact_duplicate_groups": exact_sample_duplicates,
        "sample_near_duplicate_candidates": near_sample_duplicates,
        "corrupt_samples": corrupt_samples,
        "near_duplicate_method": "64-bit difference hash of 9x8 grayscale resize",
        "near_duplicate_distance_threshold": near_duplicate_distance,
        "interpretation": "Near-duplicate candidates require human review; this hash is not a semantic image matcher.",
        "training_dataset_comparisons": dataset_results,
    }


def _imbalance(counts):
    nonzero = [int(value) for value in counts.values() if value]
    return (max(nonzero) / min(nonzero)) if nonzero else None


def _cross_split_near_duplicates(train_hashes, val_hashes, train_digests, val_digests,
                                 threshold=6):
    candidates = []
    train_items = list(train_hashes.items())
    val_items = list(val_hashes.items())
    for train_index, val_index, distance in _candidate_pairs(
        [value for _, value in train_items],
        [value for _, value in val_items],
        threshold,
    ):
        train_path = train_items[train_index][0]
        val_path = val_items[val_index][0]
        if train_digests.get(train_path) == val_digests.get(val_path):
            continue
        candidates.append({
            "train_image": str(train_path),
            "validation_image": str(val_path),
            "difference_hash_distance": distance,
        })
    return candidates


def _cnn_split_audit(root, expected_map, model_name):
    root = Path(root)
    if not root.is_dir():
        return {"dataset": model_name, "status": "not_found", "root": str(root)}
    counts = {"train": {}, "val": {}}
    hashes = {"train": {}, "val": {}}
    difference_hashes = {"train": {}, "val": {}}
    digests_by_path = {"train": {}, "val": {}}
    corrupt, missing_classes, labels_seen = [], [], set()
    for split in ("train", "val"):
        split_root = root / split
        if not split_root.is_dir():
            missing_classes.append(f"missing {split} directory")
            continue
        for class_dir in sorted(split_root.iterdir()):
            if not class_dir.is_dir():
                continue
            name = class_dir.name
            labels_seen.add(name)
            counts[split][name] = 0
            for path in sorted(class_dir.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                error, digest = _image_info(path)
                if error:
                    corrupt.append({"path": str(path), "error": error})
                    continue
                counts[split][name] += 1
                hashes[split].setdefault(digest, []).append(str(path))
                difference_hashes[split][path] = _difference_hash(path)
                digests_by_path[split][path] = digest
    expected_names = set(expected_map)
    duplicates = [{"sha256": digest, "train": train_paths, "val": hashes["val"][digest]}
                  for digest, train_paths in hashes["train"].items() if digest in hashes["val"]]
    within_split_duplicates = {
        split: [paths for paths in digest_map.values() if len(paths) > 1]
        for split, digest_map in hashes.items()
    }
    empty_class_splits = {split: sorted(name for name, count in values.items() if count == 0)
                          for split, values in counts.items()}
    return {
        "dataset": model_name, "status": "audited", "root": str(root),
        "counts": counts,
        "expected_classes": sorted(expected_names),
        "observed_classes": sorted(labels_seen),
        "missing_expected_classes": sorted(expected_names - labels_seen),
        "unexpected_classes": sorted(labels_seen - expected_names),
        "empty_class_splits": empty_class_splits,
        "imbalance_ratio": {split: _imbalance(values) for split, values in counts.items()},
        "corrupt_images": corrupt,
        "train_validation_duplicates": duplicates,
        "near_duplicate_cross_split_candidates": _cross_split_near_duplicates(
            difference_hashes["train"], difference_hashes["val"],
            digests_by_path["train"], digests_by_path["val"]),
        "near_duplicate_method": "64-bit difference hash of 9x8 grayscale resize; candidates at Hamming distance <= 6 require human review",
        "near_duplicate_distance_threshold": 6,
        "within_split_duplicates": within_split_duplicates,
        "issues": missing_classes,
    }


def audit_cnn_dataset(root, model="asset"):
    if model not in ("asset", "action"):
        raise ValueError("model must be 'asset' or 'action'")
    expected = ASSET_CLASSES if model == "asset" else ACTION_CLASSES
    return _cnn_split_audit(root, expected, model)


def _parse_simple_yaml(path):
    """Read path/train/val/nc/names from common Ultralytics YAML variants."""
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        import yaml
        value = yaml.safe_load(text)
        return value if isinstance(value, dict) else {}
    except ImportError:
        result, names, in_names = {}, {}, False
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            if not line.startswith((" ", "\t")) and ":" in line:
                key, value = line.split(":", 1)
                key, value = key.strip(), value.strip().strip("'\"")
                in_names = key == "names"
                if key == "names":
                    if value.startswith(("[", "{")):
                        try:
                            names_value = ast.literal_eval(value)
                            if isinstance(names_value, list):
                                result["names"] = names_value
                            elif isinstance(names_value, dict):
                                result["names"] = [names_value.get(index, names_value.get(str(index)))
                                                   for index in range(len(names_value))]
                        except (ValueError, SyntaxError):
                            result["names_parse_error"] = "inline names value is not a Python/YAML literal"
                    continue
                result[key] = value
            elif in_names and ":" in line:
                key, value = line.strip().split(":", 1)
                names[int(key.strip())] = value.strip().strip("'\"")
        if names:
            result["names"] = [names[index] for index in sorted(names)]
        if "nc" in result:
            try:
                result["nc"] = int(result["nc"])
            except ValueError:
                pass
        return result


def _resolve_dataset_path(config_path, config, value):
    configured_root = Path(config.get("path") or ".")
    if not configured_root.is_absolute():
        configured_root = Path(config_path).parent / configured_root
    candidate = Path(value)
    return candidate if candidate.is_absolute() else configured_root / candidate


def audit_yolo_dataset(config_path, expected_classes=None):
    config_path = Path(config_path)
    if not config_path.is_file():
        return {"dataset": "yolo", "status": "not_found", "config": str(config_path)}
    expected_classes = expected_classes or YOLO_CLASSES
    try:
        config = _parse_simple_yaml(config_path)
    except Exception as exc:
        return {"dataset": "yolo", "status": "invalid_config", "config": str(config_path), "error": str(exc)}
    class_names = config.get("names")
    if isinstance(class_names, dict):
        try:
            class_names = [class_names[i] if i in class_names else class_names[str(i)]
                           for i in range(len(class_names))]
        except (KeyError, TypeError):
            class_names = None
    config_errors = []
    try:
        nc = int(config["nc"]) if config.get("nc") is not None else None
    except (TypeError, ValueError):
        nc = None
        config_errors.append("nc is not a valid integer")
    if nc is not None and nc != len(expected_classes):
        config_errors.append(f"nc={nc} expected {len(expected_classes)}")
    if class_names is not None and list(class_names) != [expected_classes[i] for i in range(len(expected_classes))]:
        config_errors.append("dataset names/order differ from the expected class mapping")
    if class_names is not None and nc is not None and len(class_names) != nc:
        config_errors.append("names length does not match nc")

    distribution, corrupt, missing_labels, orphan_labels, malformed = {}, [], [], [], []
    digests_by_split, split_images, perceptual_hashes = {}, {}, {}
    for split in ("train", "val"):
        image_value = config.get(split)
        if not image_value:
            distribution[split] = {}
            config_errors.append(f"missing {split} path")
            continue
        image_dir = _resolve_dataset_path(config_path, config, image_value)
        label_dir_value = str(image_value).replace("images", "labels")
        label_dir = _resolve_dataset_path(config_path, config, label_dir_value)
        if not image_dir.is_dir():
            distribution[split] = {}
            config_errors.append(f"{split} image directory not found: {image_dir}")
            continue
        images = [p for p in sorted(image_dir.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        split_images[split] = images
        digests_by_split[split] = {}
        perceptual_hashes[split] = {}
        counts = {index: 0 for index in expected_classes}
        image_stems = {p.relative_to(image_dir).with_suffix("").as_posix() for p in images}
        label_files = list(label_dir.rglob("*.txt")) if label_dir.is_dir() else []
        label_stems = {p.relative_to(label_dir).with_suffix("").as_posix(): p for p in label_files}
        for image_path in images:
            rel_stem = image_path.relative_to(image_dir).with_suffix("").as_posix()
            if rel_stem not in label_stems:
                missing_labels.append(str(image_path))
            error, digest = _image_info(image_path)
            if error:
                corrupt.append({"path": str(image_path), "error": error})
            elif digest:
                digests_by_split[split].setdefault(digest, []).append(str(image_path))
                perceptual_hashes[split][image_path] = _difference_hash(image_path)
        for rel_stem in sorted(set(label_stems) - image_stems):
            orphan_labels.append(str(label_stems[rel_stem]))
        for label_path in label_files:
            try:
                for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
                    parts = line.split()
                    if not parts:
                        continue
                    if len(parts) != 5:
                        malformed.append({"path": str(label_path), "line": line_number, "reason": "expected 5 YOLO fields"})
                        continue
                    class_value = int(parts[0])
                    coords = [float(item) for item in parts[1:]]
                    if class_value not in expected_classes:
                        malformed.append({"path": str(label_path), "line": line_number, "reason": f"class id {class_value} outside 0..{len(expected_classes)-1}"})
                        continue
                    x, y, width, height = coords
                    if (not all(0 <= value <= 1 for value in coords) or width <= 0 or height <= 0
                            or x - width / 2 < 0 or y - height / 2 < 0
                            or x + width / 2 > 1 or y + height / 2 > 1):
                        malformed.append({"path": str(label_path), "line": line_number, "reason": "invalid normalized box"})
                        continue
                    counts[class_value] += 1
            except Exception as exc:
                malformed.append({"path": str(label_path), "reason": str(exc)})
        distribution[split] = {f"{index}:{expected_classes[index]}": count for index, count in counts.items()}

    leakage = [{"sha256": digest, "train": paths, "val": digests_by_split.get("val", {}).get(digest, [])}
               for digest, paths in digests_by_split.get("train", {}).items()
               if digest in digests_by_split.get("val", {})]
    digests_by_path = {split: {Path(path): digest for digest, paths in values.items() for path in paths}
                       for split, values in digests_by_split.items()}
    within_split_duplicates = {
        split: [paths for paths in digest_map.values() if len(paths) > 1]
        for split, digest_map in digests_by_split.items()
    }
    return {
        "dataset": "yolo", "status": "audited", "config": str(config_path),
        "parsed_config": config, "config_errors": config_errors,
        "class_distribution": distribution, "missing_annotations": missing_labels,
        "orphan_annotations": orphan_labels, "malformed_annotations": malformed,
        "corrupt_images": corrupt, "train_validation_duplicates": leakage,
        "near_duplicate_cross_split_candidates": _cross_split_near_duplicates(
            perceptual_hashes.get("train", {}), perceptual_hashes.get("val", {}),
            digests_by_path.get("train", {}), digests_by_path.get("val", {})),
        "near_duplicate_method": "64-bit difference hash of 9x8 grayscale resize; candidates at Hamming distance <= 6 require human review",
        "near_duplicate_distance_threshold": 6,
        "within_split_duplicates": within_split_duplicates,
        "train_validation_image_counts": {key: len(value) for key, value in split_images.items()},
    }


def audit_all_datasets(root=None):
    root = Path(root or Path(__file__).resolve().parents[1])
    assets = root / "assets"
    return {
        "root": str(root),
        "yolo": audit_yolo_dataset(assets / "yolo_training_data" / "data.yaml"),
        "asset_cnn": audit_cnn_dataset(assets / "cnn_training_data", "asset"),
        "action_cnn": audit_cnn_dataset(assets / "action_training_data", "action"),
    }
