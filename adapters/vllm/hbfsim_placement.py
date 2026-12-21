"""Public placement names shared by the adapter and evaluation tools."""
import argparse
import json
import os
from pathlib import Path

# Public names and aliases are separate from the stable on-disk profile IDs.
_OPTIONS = (
    ("daisy-chain", "daisy", "d", "a1"),
    ("side-by-side", "side", "s", "a2"),
    ("hbf-only", "hbf", "h", "a3"),
    ("interleaved", "interleave", "i", "a4-interleaved"),
    ("hbf-pool", "pool", "p", "a5-hbf-pool"),
)
STATIC = ("side-by-side", "interleaved")
PROFILES = {name: arch for name, _, _, arch in _OPTIONS}
_ALIASES = {alias: name for name, word, short, _ in _OPTIONS
            for alias in (name, word, short)}
HELP = ", ".join(f"{name} ({word}, {short})" for name, word, short, _ in _OPTIONS)
DIRECTORY = Path(__file__).resolve().parents[2] / "configs/profiles/arch"


def selected(value=None, environ=None):
    env = os.environ if environ is None else environ
    name = env.get("HBFSIM_PLACEMENT") if value is None else value
    if name is None:
        return None
    if name not in _ALIASES:
        raise ValueError(f"unknown placement {name!r}, choose {HELP}")
    return _ALIASES[name]


def add_argument(parser, *, allow_all=False):
    def canonical(value):
        if allow_all and value == "all":
            return value
        try:
            return selected(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    parser.add_argument("--placement", type=canonical, metavar="NAME",
                        default=os.environ.get("HBFSIM_PLACEMENT", "all") if allow_all else None,
                        help=HELP + (" or all (default)" if allow_all else " (default: $HBFSIM_PLACEMENT)"))


def hbm_budget_fraction(profile):
    """Fraction of selected bytes kept in HBM by static placement."""
    if not profile:
        return 0.5
    arch = json.loads(Path(profile).read_text())["hbfsim_arch"]
    fraction = arch.get("hbm_budget_fraction", 0.5)
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError("hbm_budget_fraction must be in [0, 1]")
    return fraction


def resolve_profile(name, profile=None, *, environ=None, launch=True, timing_model="fast"):
    """Explicit profiles allow the matrix to specialize the model and budget."""
    env = os.environ if environ is None else environ
    name = selected(name, env)
    arch = PROFILES[name]
    single = timing_model in ("hybrid", "reference", "comprehensive")
    if single and name != "hbf-only":
        raise ValueError(f"{name} requires fast timing")
    default = "a3-single.json" if single else f"{arch}.json"
    path = Path(profile).resolve() if profile else DIRECTORY / default
    config = json.loads(path.read_text())
    if single and config.get("pools"):
        raise ValueError("Hybrid and Comprehensive require a single-device profile without pools")
    if not single and name == "hbf-only" and not config.get("pools"):
        raise ValueError("FAST placement hbf-only requires the a3 pool profile")
    if config.get("hbfsim_arch", {}).get("id") != arch:
        raise ValueError(f"placement {name} requires a {arch} profile, got {path}")
    if launch:
        pool = env.get("HBFSIM_SHARED_POOL")
        if name == "hbf-pool" and not (pool and Path(pool).is_absolute()):
            raise ValueError("placement hbf-pool needs an absolute HBFSIM_SHARED_POOL path")
        if name != "hbf-pool" and pool:
            raise ValueError("HBFSIM_SHARED_POOL applies only to placement hbf-pool")
    return str(path)
