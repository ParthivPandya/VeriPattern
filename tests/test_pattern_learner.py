"""F15 - PatternLearner: an interpretable estimator over the inference engine."""

from __future__ import annotations

import json
import random

import pytest

import veripattern as vp
from veripattern.core.exceptions import ConfigurationError
from veripattern.inference.learner import describe_segment


def test_the_requested_example_explains_in_plain_english():
    learner = vp.PatternLearner()
    learner.fit(["AB-2024-001", "CD-2025-002", "EF-2026-003"])
    text = learner.explain()
    assert learner.regex_ == "^[A-Z]{2}-[0-9]{4}-[0-9]{3}$"
    assert "Segment 1:\nTwo uppercase alphabetic characters" in text
    assert "Segment 2:\nFour numeric characters" in text
    assert "Segment 3:\nThree numeric characters" in text
    assert text.count("Separator:\nHyphen") == 2
    assert "segment 3 had length 3" in text and "segment 5" not in text  # notes use the same numbering as the explanation
    assert "evidence: insufficient" in text  # three examples are a hypothesis, and the explanation says so


def test_fit_matches_infer_regex_and_partial_fit_equals_fitting_everything_at_once():
    rng = random.Random(4)
    data = [f"INV-{rng.randint(2019, 2026)}-{rng.randint(0, 9999):04d}" for _ in range(300)] + [f"{rng.randint(0, 999999):06d}" for _ in range(100)]
    reference = vp.infer_regex(data)
    one_shot = vp.PatternLearner().fit(data)
    assert one_shot.regex_ == reference.regex and one_shot.result_.coverage == reference.coverage
    incremental = vp.PatternLearner()
    for start in range(0, len(data), 90):
        incremental.partial_fit(data[start : start + 90])
    assert incremental.regex_ == reference.regex and incremental.n_examples_ == len(data)
    shuffled = data[:]
    rng.shuffle(shuffled)
    assert vp.PatternLearner().fit(shuffled).regex_ == reference.regex  # order does not matter


def test_partial_fit_widens_the_pattern_when_a_new_format_appears():
    learner = vp.PatternLearner().fit([f"AB-{i:04d}" for i in range(40)])
    assert not learner.matches("1234-5678")
    learner.partial_fit([f"{i:04d}-{i:04d}" for i in range(40)])
    assert learner.matches("1234-5678") and learner.matches("AB-0007") and len(learner.result_.alternatives) == 2
    assert "Format 1" in learner.explain() and "Format 2" in learner.explain()
    # a format that is the dominant one minus a leading block is learned as that block being optional (documented behaviour)
    optional = vp.PatternLearner().fit([f"AB-{i:04d}" for i in range(40)]).partial_fit([f"{i:04d}" for i in range(40)])
    assert optional.regex_ == "^(?:AB-)?[0-9]{4}$" and "Optional:" in optional.explain()


def test_fit_replaces_previous_state_but_partial_fit_accumulates():
    learner = vp.PatternLearner().fit(["A1", "B2", "C3", "D4", "E5"])
    first = learner.regex_
    learner.fit([f"{i}-{i}" for i in range(10)])
    assert learner.regex_ != first and learner.n_examples_ == 10


def test_predict_score_and_negatives():
    learner = vp.PatternLearner().fit([f"CUS-{i:06d}" for i in range(50)], negatives=["cus-000001"])
    assert learner.predict(["CUS-000123", "cus-000123", 5, None]) == [True, False, False, False]
    assert learner.score(["CUS-000001", "x"]) == 0.5 and learner.score([]) == 0.0


def test_unfitted_learner_and_bad_arguments_raise_clear_errors():
    with pytest.raises(ConfigurationError, match="not fitted"):
        vp.PatternLearner().explain()
    with pytest.raises(ConfigurationError, match="level"):
        vp.PatternLearner(level="wild")
    with pytest.raises(ConfigurationError, match="max_distinct"):
        vp.PatternLearner(max_distinct=0)
    assert "unfitted" in repr(vp.PatternLearner())


def test_explanation_for_declined_and_noisy_inputs_is_honest():
    rng = random.Random(3)
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "then", "runs", "away", "from", "big", "farmer", "who", "has"]
    text = [" ".join(rng.choice(words) for _ in range(rng.randint(2, 9))).capitalize() + rng.choice([".", "", "!"]) for _ in range(150)]
    declined = vp.PatternLearner().fit(text)
    assert declined.regex_ is None and "no shared structure" in declined.explain() and not declined.matches("Hello there")
    noisy = vp.PatternLearner().fit([f"AB-{i % 9000:04d}" for i in range(990)] + ["N/A"] * 10)
    assert "Set aside as likely noise: 10" in noisy.explain()


def test_segment_descriptions_cover_literals_optionals_and_case():
    learner = vp.PatternLearner().fit(["ORD-2024-000123", "ORD-2023-000456"] * 4 + ["ORDER-12345678", "ORDER-87654321"] * 3)
    explained = learner.explain()
    assert "The fixed text 'ORD'" in explained and "The fixed text 'ORDER'" in explained
    sku = vp.PatternLearner().fit(["ABC-1234", "DEF-5678", "GHI-9012-X", "JKL-3456", "MNO-7890-Y"] * 3)
    assert "Optional:" in sku.explain()
    assert describe_segment({"kind": "alpha", "classes": "L", "min_length": 3, "max_length": 3}) == ("segment", "Three lowercase alphabetic characters")
    assert describe_segment({"kind": "digit", "classes": "D", "min_length": 1, "max_length": 1}) == ("segment", "One numeric character")
    assert describe_segment({"kind": "digit", "classes": "D", "min_length": 3, "max_length": 6}) == ("segment", "Three to six numeric characters")
    assert describe_segment({"kind": "punct", "separator": "/", "min_length": 1, "max_length": 1}) == ("separator", "Slash")
    assert describe_segment({"kind": "punct", "separator": "~", "min_length": 2, "max_length": 2}) == ("separator", "'~' (repeated two times)")


def test_max_distinct_bounds_memory_and_reports_it():
    learner = vp.PatternLearner(max_distinct=10).fit([f"AB-{i:04d}" for i in range(50)])
    assert learner.n_distinct_ == 10 and any("max_distinct" in w for w in learner.result_.warnings)


def test_to_dict_is_json_safe_and_redacts_examples_by_default():
    learner = vp.PatternLearner().fit([f"SECRET-{i:04d}" for i in range(20)])
    payload = json.dumps(learner.to_dict())
    assert "SECRET-0001" not in payload and "learner" in payload
    assert "SECRET-0001" in json.dumps(learner.to_dict(include_examples=True))
