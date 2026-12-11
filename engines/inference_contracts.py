"""Small inference contracts that can be checked before model imports or I/O."""
from __future__ import annotations

import math


# The pinned AudioSR DDIM implementation samples arange(0, 1000, 1000 // n)
# and adds one to the resulting timestep indices. Only these counts within
# the public 1..200 range produce exactly n in-bounds timesteps. Other values
# can either index timestep 1000 or silently execute more steps than requested.
AUDIOSR_SUPPORTED_STEPS = (1, 2, 4, 5, 8, 10, 20, 25, 40, 50, 100, 125, 200)
UNIVERSR_SUPPORTED_CUTOFFS = (4000, 6000, 8000, 12000)


def validate_audiosr_steps(steps: int) -> int:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps not in AUDIOSR_SUPPORTED_STEPS:
        supported = ", ".join(map(str, AUDIOSR_SUPPORTED_STEPS))
        raise ValueError(
            f"AudioSR steps must be one of {supported}. Its pinned DDIM scheduler "
            "cannot execute other counts exactly; use 50 for the default setting."
        )
    return steps


def validate_sr_cutoff(engine: str, cutoff: float) -> float:
    """Validate the candidate's model input bandwidth, before loading weights."""
    if engine not in ("audiosr", "universr"):
        raise ValueError(f"No SR cutoff contract is defined for {engine}.")
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not math.isfinite(cutoff):
        raise ValueError("SR cutoff must be a finite frequency in Hz.")
    if engine == "audiosr" and not 2000 <= cutoff <= 16000:
        raise ValueError("AudioSR cutoff must be 2,000–16,000 Hz, matching the published training range.")
    if engine == "universr" and cutoff not in UNIVERSR_SUPPORTED_CUTOFFS:
        raise ValueError("UniverSR requires a cutoff of exactly 4,000, 6,000, 8,000 or 12,000 Hz.")
    return float(cutoff)
