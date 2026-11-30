"""Load the fixed extraction corpus and the V* test set."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/extraction/manifest.jsonl"
VSTAR = ROOT / "data/vstar"
CATEGORIES = {"direct_attributes": 115, "relative_position": 76}


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def extraction_samples(manifest, image_root):
    rows = read_jsonl(manifest)
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"Empty manifest or duplicate sample IDs: {manifest}")
    for row in rows:
        path = image_root / row["image_path"]
        if not path.is_file():
            raise FileNotFoundError(f"{path}. Run prepare_data.py --dataset extraction.")
        row["image"] = str(path)
    return rows


def vstar_samples(root):
    rows = []
    for category, expected in CATEGORIES.items():
        folder = root / category
        annotations = sorted(folder.glob("*.json"))
        if len(annotations) != expected:
            raise ValueError(f"{folder}: expected {expected} annotations, found {len(annotations)}")
        for annotation in annotations:
            item = json.loads(annotation.read_text(encoding="utf-8"))
            image = folder / f"{annotation.stem}.jpg"
            if not image.is_file():
                raise FileNotFoundError(image)
            rows.append({
                "sample_id": f"{category}/{annotation.stem}",
                "category": category,
                "question": item["question"],
                "options": item["options"],
                "answer_text": item["options"][0],
                "gt_bbox": item.get("bbox", []),
                "image": str(image),
            })
    return rows
