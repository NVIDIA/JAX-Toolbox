#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compares the training log of a run after a change with the log of the run before.

Usage: compare_runs.py BEFORE_LOG AFTER_LOG [--pattern REGEX]

The step time of a run is the median of its steady steps, from step 8 to the last
step, because the first steps hold the compile. Step 0 uses the start weights, so
its loss is equal in two runs that give the same result.

The verdict is keep if the run after the change is more than 2 % faster and its
loss of step 0 is equal. In each other case the verdict is undo.

The default pattern reads the step lines of MaxText. A different log format needs
--pattern with the named groups step, seconds and loss.
"""

import argparse
import json
import re
import statistics

MAXTEXT_STEP = (
    r"completed step: (?P<step>\d+), seconds: (?P<seconds>[\d.]+).*?"
    r"\bloss: (?P<loss>[\d.eE+-]+)"
)
FIRST_STEADY_STEP = 8
SMALLEST_GAIN = 1.02


def read_run(path, pattern):
    """Returns the steady step time and the loss text of step 0 of one log."""
    steps = {}
    for match in re.finditer(pattern, open(path, errors="replace").read()):
        steps[int(match["step"])] = (float(match["seconds"]), match["loss"])
    if 0 not in steps or max(steps) < FIRST_STEADY_STEP:
        raise SystemExit(
            "%s: step 0 to step %d are necessary" % (path, FIRST_STEADY_STEP)
        )
    steady = [
        seconds for step, (seconds, _) in steps.items() if step >= FIRST_STEADY_STEP
    ]
    return statistics.median(steady), steps[0][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before_log")
    parser.add_argument("after_log")
    parser.add_argument("--pattern", default=MAXTEXT_STEP)
    arguments = parser.parse_args()
    before_seconds, before_loss = read_run(arguments.before_log, arguments.pattern)
    after_seconds, after_loss = read_run(arguments.after_log, arguments.pattern)
    speedup = before_seconds / after_seconds
    equal = float(before_loss) == float(after_loss)
    result = {
        "before_seconds": round(before_seconds, 4),
        "after_seconds": round(after_seconds, 4),
        "speedup": round(speedup, 3),
        "loss_of_step_0_before": before_loss,
        "loss_of_step_0_after": after_loss,
        "loss_of_step_0_equal": equal,
        "verdict": "keep" if speedup > SMALLEST_GAIN and equal else "undo",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
