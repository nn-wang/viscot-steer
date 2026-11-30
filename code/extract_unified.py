"""Extract unified DeepEyes visual-CoT vectors using the direct-answer contrast."""

from viscot_steer.extraction import arguments, extract

if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=[6, 12, 22])
    args = parser.parse_args()
    extract(args, {"unified": sorted(set(args.layers))})
