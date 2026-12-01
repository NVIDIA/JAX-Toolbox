#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compares the training log of a run after a change with the log of the run before.

Usage: compare_runs.py BEFORE_LOG AFTER_LOG [--tolerance VALUE] [--pattern REGEX]

The step time of a run is the median of its steady steps, from step 8 to the last
step, because the first steps hold the compile. The script compares two loss
values: the loss of step 0, which uses the start weights, and the mean loss of
steps 1 to 5, which come after the first updates. A loss is equal if its
difference is not more than the tolerance. The tolerance is 0 if the user gives
no value.

The verdict is undo if the run after the change is not more than 2 % faster. It
is keep if the run is faster and the two loss values are equal. It is ask if the
run is faster and a loss value is different.

The default pattern reads the step lines of MaxText. A different log format needs
--pattern with the named groups step, seconds and loss.
"""

import argparse
import json
import re
import statistics

MAXTEXT_STEP = (
    r"completed step: (?P<step>\d+), seconds: (?P<seconds>[\d.]+).*?"
    r"\bloss: (?P<loss>[\d.eE+-]+|nan|inf)"
)
FIRST_STEADY_STEP = 8
SMALLEST_GAIN = 1.02
LATER_STEPS = range(1, 6)


def read_run(path, pattern):
    """Returns the steady step time, the loss of step 0 and the mean loss of steps 1 to 5."""
    steps = {}
    for match in re.finditer(pattern, open(path, errors="replace").read()):
        steps[int(match["step"])] = (float(match["seconds"]), float(match["loss"]))
    if any(step not in steps for step in range(6)) or max(steps) < FIRST_STEADY_STEP:
        raise SystemExit(
            "%s: step 0 to step %d are necessary" % (path, FIRST_STEADY_STEP)
        )
    steady = [
        seconds for step, (seconds, _) in steps.items() if step >= FIRST_STEADY_STEP
    ]
    later = statistics.mean(steps[step][1] for step in LATER_STEPS)
    return statistics.median(steady), steps[0][1], later


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before_log")
    parser.add_argument("after_log")
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("--pattern", default=MAXTEXT_STEP)
    arguments = parser.parse_args()
    before_seconds, before_first, before_later = read_run(
        arguments.before_log, arguments.pattern
    )
    after_seconds, after_first, after_later = read_run(
        arguments.after_log, arguments.pattern
    )
    speedup = before_seconds / after_seconds
    first_difference = round(abs(before_first - after_first), 6)
    later_difference = round(abs(before_later - after_later), 6)
    equal = (
        first_difference <= arguments.tolerance
        and later_difference <= arguments.tolerance
    )
    if speedup <= SMALLEST_GAIN:
        verdict = "undo"
    else:
        verdict = "keep" if equal else "ask"
    result = {
        "before_seconds": round(before_seconds, 4),
        "after_seconds": round(after_seconds, 4),
        "speedup": round(speedup, 3),
        "loss_difference_of_step_0": first_difference,
        "mean_loss_difference_of_steps_1_to_5": later_difference,
        "tolerance": arguments.tolerance,
        "verdict": verdict,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
