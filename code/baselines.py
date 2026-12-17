"""Seasonal-naive baselines, evaluated on the same origin grid as every other model.

History note: the first version of this script searched for `t-24` only inside the
*training* slice and fell back to `t-48, t-72, ...` whenever the timestamp was not
found. For test hours whose 24h lag lands inside the test window that produced
badly degraded predictions (MAE 113.97 instead of 46.63). The day-ahead auction
for delivery day D-1 clears on D-2, so the whole of D-1 is legitimately known at
the origin and the correct lag must be looked up in the full published history.

This module now delegates to `train.py` so there is a single implementation of
the baselines and of the evaluation protocol.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train  # noqa: E402


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--models" not in argv:
        argv += ["--models", "naive24,naive168"]
    return train.main(argv)


if __name__ == "__main__":
    sys.exit(main())
