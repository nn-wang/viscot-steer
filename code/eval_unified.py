"""Evaluate the unified-contrast ablation on V*."""

from pathlib import Path

from viscot_steer.data import ROOT
from viscot_steer.steering import Steering, load_vector
from viscot_steer.vstar import arguments, run, sha256


def main():
    parser = arguments(__doc__)
    parser.add_argument("--schedule", choices=("all-steps", "non-answer"), required=True)
    parser.add_argument("--vector-dir", type=Path, default=ROOT / "vectors")
    parser.add_argument("--source-layer", type=int, default=6, help="All-steps source layer")
    parser.add_argument("--target-layer", type=int, default=17, help="All-steps target layer")
    parser.add_argument("--grounding-source-layer", type=int, default=12)
    parser.add_argument("--reasoning-source-layer", type=int, default=22)
    parser.add_argument("--grounding-target-layer", type=int, default=9)
    parser.add_argument("--reasoning-target-layer", type=int, default=20)
    parser.add_argument("--beta", type=float, default=0.5)
    args = parser.parse_args()
    specs = (
        [("all", args.source_layer, args.target_layer, None)] if args.schedule == "all-steps"
        else [("tool", args.grounding_source_layer, args.grounding_target_layer, "grounding"),
              ("think", args.reasoning_source_layer, args.reasoning_target_layer, "reasoning")]
    )
    vectors = []
    for phase, source, target, reference in specs:
        spec = dict(phase=phase, source=source, target=target,
                    sha256=sha256(args.vector_dir / f"unified_layer{source}.pt"))
        if reference:
            spec["reference_sha256"] = sha256(args.vector_dir / f"{reference}_layer{source}.pt")
        vectors.append(spec)

    def build(model):
        interventions = []
        for phase, source, target, reference in specs:
            vector = load_vector(args.vector_dir, "unified", source, model.hidden_size)
            if reference:
                reference_vector = load_vector(args.vector_dir, reference, source, model.hidden_size)
                vector = vector * (reference_vector.norm() / vector.norm().clamp_min(1e-8))
            interventions.append((target, phase, vector, args.beta))
        return Steering(interventions)

    run(args, f"unified-{args.schedule}", dict(beta=args.beta, vectors=vectors), build)


if __name__ == "__main__":
    main()
