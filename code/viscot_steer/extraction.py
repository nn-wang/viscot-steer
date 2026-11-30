"""Paired prompt contrasts computed from the same fixed corpus."""

import argparse
import hashlib
from pathlib import Path

import torch
from tqdm import tqdm

from . import prompts
from .data import MANIFEST, ROOT, extraction_samples
from .model import SOURCE_MODEL, VisionModel

REFERENCES = {
    "grounding": (prompts.build_nozoom_prompt, False),
    "reasoning": (prompts.build_zoom_answer_no_think_prompt, True),
    "unified": (prompts.build_direct_prompt, False),
}


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", default=SOURCE_MODEL, help="DeepEyes-7B model ID or checkpoint")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--image-root", type=Path, help="Directory containing the manifest's images/ folder")
    parser.add_argument("--vector-dir", type=Path, default=ROOT / "vectors")
    parser.add_argument("--limit", type=int, help="Smoke test only")
    return parser


def save_atomic(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def extract(args, layers_by_kind):
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    rows = extraction_samples(args.manifest, args.image_root or args.manifest.parent)[:args.limit]
    all_layers = sorted(set().union(*layers_by_kind.values()))
    args.vector_dir.mkdir(parents=True, exist_ok=True)
    contract = {
        "model": args.model,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "num_samples": len(rows),
        "pooling": "last_prompt_token_delta_mean",
    }
    pending = {}
    for kind, layers in layers_by_kind.items():
        for layer in layers:
            path = args.vector_dir / f"{kind}_layer{layer}.pt"
            metadata = dict(contract, kind=kind, source_layer=layer)
            if path.exists():
                if torch.load(path, map_location="cpu", weights_only=True)["metadata"] != metadata:
                    raise ValueError(f"Existing vector has different provenance: {path}")
            else:
                pending[(kind, layer)] = (path, metadata)
    if not pending:
        print("Requested source vectors already exist.", flush=True)
        return
    checkpoint = args.vector_dir / ("." + "-".join(f"{k}{l}" for k, l in pending) + ".partial.pt")
    state = {"contract": contract, "count": 0, "sums": {}}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["contract"] != contract:
            raise ValueError(f"Existing checkpoint has different provenance: {checkpoint}")
    count, sums = state["count"], state["sums"]
    if count < len(rows):
        model = VisionModel(args.model)
        model.check_layers(all_layers)
        for row in tqdm(rows[count:], initial=count, total=len(rows), desc="Extracting vectors"):
            question, options, image = row["question"], row["options"], row["image"]
            full = prompts.build_messages(image, prompts.build_deepeyes_prompt(question, options), True)
            positive = model.activations(full, all_layers)
            for kind, (prompt, use_tools) in REFERENCES.items():
                layers = [layer for name, layer in pending if name == kind]
                if not layers:
                    continue
                reference = model.activations(prompts.build_messages(image, prompt(question, options), use_tools), layers)
                for layer in layers:
                    delta = positive[layer] - reference[layer]
                    key = f"{kind}:{layer}"
                    sums[key] = sums[key] + delta if key in sums else delta
            count += 1
            if count % 10 == 0 or count == len(rows):
                save_atomic(dict(contract=contract, count=count, sums=sums), checkpoint)
    for (kind, layer), (path, metadata) in pending.items():
        vector = sums[f"{kind}:{layer}"] / count
        if not torch.isfinite(vector).all():
            raise ValueError(f"Non-finite vector: {kind} layer {layer}")
        save_atomic({"vectors": {str(layer): vector}, "metadata": metadata}, path)
        print(f"{path}: {count} pairs, norm={vector.norm().item():.6f}", flush=True)
    checkpoint.unlink(missing_ok=True)
