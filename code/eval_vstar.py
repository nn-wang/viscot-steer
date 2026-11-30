"""Evaluate Qwen3-VL-4B on V*, with optional phase-routed steering."""

from pathlib import Path

from viscot_steer.data import ROOT
from viscot_steer.steering import Steering, load_vector
from viscot_steer.vstar import arguments, run, sha256


def main():
    parser = arguments(__doc__)
    parser.add_argument("--mode", choices=("base", "both", "grounding", "reasoning"), default="base")
    parser.add_argument("--vector-dir", type=Path, default=ROOT / "vectors")
    parser.add_argument("--grounding-source-layer", type=int, default=12)
    parser.add_argument("--reasoning-source-layer", type=int, default=22)
    parser.add_argument("--grounding-target-layer", type=int, default=9)
    parser.add_argument("--reasoning-target-layer", type=int, default=20)
    parser.add_argument("--beta", type=float, default=0.5)
    args = parser.parse_args()
    if args.mode == "base":
        run(args, "base", {})
        return
    specs = []
    for kind, phase in (("grounding", "tool"), ("reasoning", "think")):
        if args.mode in ("both", kind):
            source = getattr(args, f"{kind}_source_layer")
            target = getattr(args, f"{kind}_target_layer")
            path = args.vector_dir / f"{kind}_layer{source}.pt"
            specs.append(dict(kind=kind, phase=phase, source=source, target=target, sha256=sha256(path)))

    def build(model):
        return Steering([(spec["target"], spec["phase"],
                          load_vector(args.vector_dir, spec["kind"], spec["source"], model.hidden_size), args.beta)
                         for spec in specs])

    run(args, args.mode, dict(beta=args.beta, vectors=specs), build)


if __name__ == "__main__":
    main()
