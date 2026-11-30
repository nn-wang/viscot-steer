"""V* tool-use inference, interruption-safe predictions, and evaluation."""

import argparse
import hashlib
import json
import math
import re
from contextlib import nullcontext
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from . import prompts
from .data import CATEGORIES, ROOT, VSTAR, read_jsonl, vstar_samples
from .judge import score_directory
from .model import TARGET_MODEL, VisionModel


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", default=TARGET_MODEL, help="Qwen3-VL-4B-Instruct model ID or checkpoint")
    parser.add_argument("--vstar-root", type=Path, default=VSTAR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int, help="Smoke test only")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-turns", type=int, default=4, help="Maximum number of zoom tool rounds")
    return parser


def box_from_response(response):
    action = None
    if "<tool>" in response and "</tool>" in response:
        text = response.split("<tool>", 1)[1].split("</tool>", 1)[0]
        action = {"bbox_2d": text}
    else:
        tagged = re.search(r"<tool_call>(.*?)</tool_call>", response, re.S)
        for candidate in ([tagged.group(1), response] if tagged else [response]):
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                action = parsed
                break
        if action is None:
            match = re.search(r'"?bbox_2d"?\s*:\s*(\[[^\]]+\])', response, re.I)
            if match:
                action = {"bbox_2d": match.group(1)}
    if action is None:
        return False, None
    arguments = action.get("arguments")
    sources = [arguments, action] if isinstance(arguments, dict) else [action]
    for source in sources:
        for key in ("bbox_2d", "bbox"):
            if key in source:
                numbers = re.findall(r"-?\d+(?:\.\d+)?", str(source[key]))
                if len(numbers) >= 4:
                    return True, [float(number) for number in numbers[:4]]
    return True, None


def pixel_box(raw, size):
    if raw is None:
        return None
    width, height = size
    x1, y1, x2, y2 = (max(0.0, min(value * bound / 1000, bound))
                      for value, bound in zip(raw, (width, height, width, height)))
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    return [left, top, right, bottom] if left < right and top < bottom else None


def crop_image(image, box):
    left, top, right, bottom = box
    width, height = max(1, int(right - left)), max(1, int(bottom - top))
    w, h = max(28, round(width / 28) * 28), max(28, round(height / 28) * 28)
    min_pixels, max_pixels = 4 * 28**2, 16384 * 28**2
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (width * height))
        w, h = max(28, math.floor(width * scale / 28) * 28), max(28, math.floor(height * scale / 28) * 28)
    elif w * h < min_pixels:
        scale = math.sqrt(min_pixels / (width * height))
        w, h = math.ceil(width * scale / 28) * 28, math.ceil(height * scale / 28) * 28
    return image.crop(box).resize((w, h), Image.Resampling.BICUBIC)


def first_box_iou(box, annotations, size):
    def iou(annotation):
        x, y, w, h = annotation
        a, b, c, d = (max(0, min(value, bound))
                      for value, bound in zip((x, y, x + w, y + h), size * 2))
        x1, y1, x2, y2 = box
        intersection = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
        union = (x2 - x1) * (y2 - y1) + (c - a) * (d - b) - intersection
        return intersection / union if union > 0 else 0.0

    return max((iou(a) for a in annotations if len(a) == 4), default=0.0) if box else 0.0


def evaluate(model, sample, args, steering):
    prompt = prompts.build_deepeyes_prompt(sample["question"], sample["options"])
    messages = prompts.build_messages(sample["image"], prompt, True)
    with Image.open(sample["image"]) as image:
        original = image.convert("RGB")
    turns = []
    first_box = None
    saw_tool = False
    zooms = 0
    if steering:
        steering.applied.clear()
    for turn in range(args.max_turns + 1):
        response = model.generate(messages, args.max_new_tokens, steering)
        turns.append(response)
        has_tool, raw = box_from_response(response)
        box = pixel_box(raw, original.size)
        if has_tool and not saw_tool:
            saw_tool, first_box = True, box
        if "<answer>" in response and "</answer>" in response:
            break
        if box is None:
            break
        zooms += 1
        if turn < args.max_turns:
            prompts.add_tool_response(messages, response, crop_image(original, box))
    return {
        **{key: sample[key] for key in ("sample_id", "category", "question", "options", "answer_text")},
        "prediction_raw": response, "turns": turns, "num_tool_calls": zooms,
        "has_tool_call": saw_tool, "first_bbox": first_box,
        "bbox_iou": first_box_iou(first_box, sample["gt_bbox"], original.size)
        if saw_tool and sample["gt_bbox"] else None,
        "steering_steps": dict(steering.applied) if steering else {},
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, name, settings, build_steering=None):
    if args.max_turns < 0 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Require non-negative max-turns and positive max-new-tokens/limit")
    rows = vstar_samples(args.vstar_root)[:args.limit]
    suffix = f"-limit{args.limit}" if args.limit is not None else ""
    output = args.output_dir or ROOT / "runs" / (name + suffix)
    output.mkdir(parents=True, exist_ok=True)
    config = dict(benchmark="vstar", experiment=name, model=args.model, vstar_root=str(args.vstar_root.resolve()),
                  max_new_tokens=args.max_new_tokens, max_turns=args.max_turns, limit=args.limit, **settings)
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Settings differ from existing run: {config_path}. Use a new --output-dir.")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    predictions = output / "predictions.jsonl"
    existing = read_jsonl(predictions) if predictions.exists() else []
    completed = {row["sample_id"] for row in existing}
    if len(completed) != len(existing) or not completed <= {row["sample_id"] for row in rows}:
        raise ValueError(f"Unexpected or duplicate sample IDs in {predictions}")
    if len(completed) < len(rows):
        model = VisionModel(args.model)
        steering = build_steering(model) if build_steering else None
        context = steering.attach(model) if steering else nullcontext()
        with context, predictions.open("a", encoding="utf-8", buffering=1) as handle:
            for sample in tqdm(rows, desc=name):
                if sample["sample_id"] not in completed:
                    row = evaluate(model, sample, args, steering)
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    score_directory(output)
