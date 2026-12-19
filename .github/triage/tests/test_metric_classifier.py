import pathlib
import random
from collections import defaultdict
from functools import partial

import pytest

from jax_toolbox_triage.logic import (
    ClassifiedTestOutcome,
    TestExecutionOutcome,
    TestResult,
)
from jax_toolbox_triage.metric_classifier import MetricClassifier

_PASS_MU = 1
_FAIL_MU = 0
_METRIC_NAME = "metric"
_MAX_RETRIES = 10
_SAMPLES_TO_TEST = 1000
_OUTCOME_MAP = {
    True: ClassifiedTestOutcome.PASS,
    False: ClassifiedTestOutcome.FAIL,
}


def wrap(metric_value: float) -> TestResult:
    return TestResult(
        build_stdouterr=None,
        host_output_directory=pathlib.Path(),
        metrics={_METRIC_NAME: metric_value},
        result=TestExecutionOutcome.TEST_YIELDED_RESULTS,
        stdouterr=None,
        time=0.0,
    )


@pytest.mark.parametrize(
    "passing_values,failing_values,expected_common_variance",
    [
        ([1.0], [0.0], True),
        ([1.0, 1.1], [0.0], True),
        ([1.0], [0.0, 0.1], True),
        ([1.0, 1.1], [0.0, 0.1], False),
    ],
)
def test_default_common_variance(
    passing_values, failing_values, expected_common_variance
):
    classifier = MetricClassifier(
        metric_name=_METRIC_NAME,
        passing_values=passing_values,
        failing_values=failing_values,
    )

    assert classifier.common_variance is expected_common_variance


@pytest.mark.parametrize(
    "passing_values,failing_values",
    [
        ([1.0], [1.0]),
        ([1.0, 1.0], [1.0, 1.0]),
        ([0.0, 2.0], [1.0, 1.0]),
    ],
)
def test_reject_zero_variance_seeds(passing_values, failing_values):
    with pytest.raises(ValueError, match="seed values.*variance"):
        MetricClassifier(
            metric_name=_METRIC_NAME,
            passing_values=passing_values,
            failing_values=failing_values,
        )


def test_equal_means_with_positive_shared_variance():
    classifier = MetricClassifier(
        metric_name=_METRIC_NAME,
        passing_values=[1.0],
        failing_values=[0.0, 2.0],
    )

    assert classifier([wrap(1.0)]) == ClassifiedTestOutcome.AMBIGUOUS


def test_multiple_seed_values_classify_failed_job_midpoint():
    classifier = MetricClassifier(
        metric_name="tflops_per_sec",
        passing_values=[754.4, 762.883, 743.832, 757.912, 700.865],
        failing_values=[671.022, 669.106, 672.826, 667.27, 666.808],
    )
    labelled_results = [
        (ClassifiedTestOutcome.FAIL, 665.573),
        (ClassifiedTestOutcome.FAIL, 674.853),
        (ClassifiedTestOutcome.PASS, 706.069),
        (ClassifiedTestOutcome.PASS, 716.882),
    ]
    for label, value in labelled_results:
        result = wrap(value)
        result.metrics = {"tflops_per_sec": value}
        outcome = classifier([result])
        if outcome == ClassifiedTestOutcome.AMBIGUOUS:
            classifier.add_data_with_label([result], label)

    midpoint = wrap(708.014)
    midpoint.metrics = {"tflops_per_sec": 708.014}
    assert classifier([midpoint]) == ClassifiedTestOutcome.PASS


@pytest.mark.parametrize("random_seed", range(4))
# How many labelled values to seed the classifier with.
@pytest.mark.parametrize("seed_values", [2, 4])
# Noise level in the good measurements.
@pytest.mark.parametrize("pass_sigma", [1e-4, 0.1, 0.2])
# Noise level in the bad measurements.
@pytest.mark.parametrize("fail_sigma", [1e-4, 0.1, 0.2])
# Effectively whether the culprit is early or late in the search range. This is
# symmetric, so no need to cover 0.75 and 1.0
@pytest.mark.parametrize("pass_probability", [0.0, 0.25, 0.5])
# Whether the pass/fail distributions should be assumed to have the same width
@pytest.mark.parametrize("common_variance", [True, False])
# How tolerant of failures to be
@pytest.mark.parametrize("threshold", [0.954, 0.997])
def test_random_data(
    random_seed,
    seed_values,
    pass_sigma,
    fail_sigma,
    pass_probability,
    common_variance,
    threshold,
):
    if pass_sigma != fail_sigma and common_variance:
        pytest.skip(
            "Expect failures when assuming common variance if the true variances "
            "differ too much."
        )
    rng = random.Random(random_seed)
    draw_pass = partial(rng.gauss, mu=_PASS_MU, sigma=pass_sigma)
    draw_fail = partial(rng.gauss, mu=_FAIL_MU, sigma=fail_sigma)
    classifier = MetricClassifier(
        metric_name=_METRIC_NAME,
        threshold=threshold,
        common_variance=common_variance,
        passing_values=[draw_pass() for _ in range(seed_values)],
        failing_values=[draw_fail() for _ in range(seed_values)],
    )
    test_stats = defaultdict(int)
    for _ in range(_SAMPLES_TO_TEST):
        is_pass = rng.random() <= pass_probability
        values = []
        for _ in range(_MAX_RETRIES):
            values.append(wrap(draw_pass() if is_pass else draw_fail()))
            outcome = classifier(values)
            if outcome != ClassifiedTestOutcome.AMBIGUOUS:
                break
        for row in classifier.text_summary():
            print(row)
        if outcome == ClassifiedTestOutcome.AMBIGUOUS:
            test_stats["ambiguous"] += 1
        elif outcome == ClassifiedTestOutcome.ERROR:
            test_stats["errors"] += 1
        elif outcome == _OUTCOME_MAP[is_pass]:
            test_stats["correct"] += 1
        else:
            assert outcome == _OUTCOME_MAP[not is_pass], outcome
            test_stats["incorrect"] += 1
    assert sum(test_stats.values()) == _SAMPLES_TO_TEST
    assert test_stats["errors"] == 0, test_stats
    hit_rate = test_stats["correct"] / (
        test_stats["incorrect"] + test_stats["correct"] + test_stats["ambiguous"]
    )
    # The misclassification rate should not significantly exceed the
    # configured threshold. If the pass/fail populations are very distinct, it's hard
    # to get wrong and the hit rate will be ~100% regardless of the threshold.
    assert hit_rate > threshold * 0.9, (hit_rate, threshold)


def test_progress_reporting():
    rng = random.Random(0)
    draw_pass = partial(rng.gauss, mu=_PASS_MU, sigma=0.1)
    draw_fail = partial(rng.gauss, mu=_FAIL_MU, sigma=0.15)
    seed_values = 2
    classifier = MetricClassifier(
        metric_name=_METRIC_NAME,
        threshold=0.954,
        common_variance=False,
        passing_values=[draw_pass() for _ in range(seed_values)],
        failing_values=[draw_fail() for _ in range(seed_values)],
    )
    initial_summary = classifier.text_summary(columns=60, rows=2)
    initial_reference = [
        "x=[-0.12, 1.12] pass=0.98+/-0.14 (n=2) fail=-0.02+/-0.10 (n=2)",
        "█       █                                                   ",
        "█       █                                                   ",
        "\\FFF|FFFF/                                                  ",
        "                                               █          █ ",
        "                                               █          █ ",
        "                                              \\PPPPPP|PPPPP/",
    ]
    assert initial_summary == initial_reference
    for _ in range(100):
        is_pass = rng.random() <= 0.25
        values = []
        for _ in range(_MAX_RETRIES):
            values.append(wrap(draw_pass() if is_pass else draw_fail()))
            outcome = classifier(values)
            if outcome != ClassifiedTestOutcome.AMBIGUOUS:
                break
    final_summary = classifier.text_summary(columns=60, rows=2)
    final_reference = [
        "x=[-0.35, 1.24] pass=1.00+/-0.13 (n=26) fail=-0.01+/-0.15 (n=81)",
        "        ▅  ▅    █                                           ",
        "▂▄▅ ▄▂▂▇██▇█▇██▇█▄▄▂▅ ▄▂ ▄ ▂                                ",
        "      \\FFFFF|FFFFF/                                         ",
        "                                                            ",
        "                                          ▄  ▄▄▇▂ ▅▂▂▄▄▄ ▄▂▂",
        "                                             \\PPPP|PPPP/    ",
    ]
    assert final_summary == final_reference
