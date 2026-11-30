"""Extract DeepEyes grounding and reasoning vectors."""

from viscot_steer.extraction import arguments, extract

if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--grounding-source-layer", type=int, default=12)
    parser.add_argument("--reasoning-source-layer", type=int, default=22)
    args = parser.parse_args()
    extract(args, {"grounding": [args.grounding_source_layer], "reasoning": [args.reasoning_source_layer]})
