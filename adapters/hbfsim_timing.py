"""Timing controls shared by the vLLM and llama.cpp runners."""

MODELS = ("reference", "comprehensive", "fast", "hybrid")


def add_hybrid_args(parser):
    parser.add_argument("--comprehensive-ratio", "--hybrid-ratio", type=float,
                        help="fraction of Hybrid timing requests sent to MQSim (0 to 1)")
    parser.add_argument("--hybrid-seed", type=int,
                        help="initial sampling phase seed for an explicit ratio (uint32)")


def validate_hybrid_args(parser, args, model):
    if model == "comprehensive":
        model = "reference"
    ratio = args.comprehensive_ratio
    if ratio is None:
        if args.hybrid_seed is not None:
            parser.error("--hybrid-seed requires --comprehensive-ratio")
        return model
    if model != "hybrid" or getattr(args, "mode", None) == "baseline":
        parser.error("--comprehensive-ratio requires hybrid timing")
    if not 0 <= ratio <= 1 or (0 < ratio < 1 and int(ratio * 1e6 + 0.5) in (0, 1_000_000)):
        parser.error("use a fraction in [0,1] with parts-per-million precision")
    if args.hybrid_seed is None:
        args.hybrid_seed = 0
    if not 0 <= args.hybrid_seed < 2**32:
        parser.error("--hybrid-seed must fit in uint32")
    return model


def configure_hybrid(args, env):
    if args.comprehensive_ratio is not None:
        env["HBFSIM_COMPREHENSIVE_RATIO"] = str(args.comprehensive_ratio)
        env["HBFSIM_HYBRID_SEED"] = str(args.hybrid_seed)
