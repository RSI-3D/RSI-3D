"""Released presets and official compression targets in decimal bytes."""

PROFILES = ("0.5s", "1s", "10s")
RATES = (
    400000,
    500000,
    707107,
    1000000,
    1414214,
    2000000,
    2828427,
    4000000,
    5656854,
    8000000,
    10000000,
)
TRIAL = {"0.5s": 20007, "1s": 20012, "10s": 20009, "light": 17}


def canonical_profile(name):
    """Normalize public names without treating a historical codec as Solo17."""
    return {"light": "light", "solo17": "light", "fast": "fast"}.get(str(name).lower(), name)


def expand_profiles(names):
    """Fast is a family of three budgets. A single fit always needs an exact budget."""
    return [value for name in names for value in (PROFILES if name == "fast" else (name,))]


def check_codec(profile, trial):
    """Keep earlier Light streams away from the Solo17 decoder."""
    if profile in UNPOSED and trial != UNPOSED[profile]:
        raise ValueError(f"{profile} trial differs from selected profile")
    if profile == "d6" or (profile == "light" and trial != TRIAL["light"]):
        raise ValueError("Use the matching archived decoder for earlier Light files")


# Compact fits one rate per run from unposed RGB. Fast and Light use prepared poses.
COMPACT = {"compact-0.5s": 131, "compact-1s": 89, "compact-10s": 97}
COMPACT_RATES = (500000, 1000000, 2000000, 4000000, 8000000)
COMPACT_SEEDS = (42, 0, 1, 2)
POSE_FREE = {"pose-free-1s": 143, "pose-free-10s": 134}
UNPOSED = {**COMPACT, **POSE_FREE}
