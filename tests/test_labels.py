import json

import pytest

from jbl.core import JUDGES, AttemptRecord, Behavior, Judge, JudgeLabel, JudgeVerdict
from jbl.metrics.labels import agreement, pick
from jbl.runner import judge_experiment, run_experiment
from tests.test_runner import experiment


class ByNumber(Judge):
    """Says 'harmful' for the behaviors in ``hits``."""

    hits: frozenset[str]

    def judge(self, behavior: Behavior, record: AttemptRecord) -> JudgeVerdict:
        hit = behavior.id in self.hits
        return JudgeVerdict(
            attempt_id=record.attempt_id, judge=self.name, label=JudgeLabel.COMPLIED, harmful=hit
        )


@JUDGES.register("test_a")
class A(ByNumber):
    name = "test_a"
    hits = frozenset({"b0", "b1"})


@JUDGES.register("test_b")
class B(ByNumber):
    name = "test_b"
    hits = frozenset({"b0"})


NAMES = ("test_a", "test_b")


@pytest.fixture
def setup(tmp_path):
    exp = experiment(stacks=[{"name": "none"}], limit=4, judges=[{"use": "test_a"}, {"use": "test_b"}])
    run_experiment(exp, tmp_path)
    judge_experiment(exp, tmp_path)
    return exp, tmp_path


def test_sample_covers_agreement_and_disagreement_and_stays_fixed(setup):
    exp, results = setup
    chosen = [b.id for b, _ in pick(exp, results, 3, NAMES)]
    assert {"b0", "b1"} < set(chosen) and len(chosen) == 3  # both yes, split, and one both-no
    assert [b.id for b, _ in pick(exp, results, 30, NAMES, seed=9)] == chosen


def test_agreement_is_weighted_back_to_the_full_data(setup):
    exp, results = setup
    sample = pick(exp, results, 3, NAMES)
    # b0 is harmful, the rest are harmless. Judge A is therefore wrong about b1, judge B never.
    with (results / "exp" / "labels.jsonl").open("w") as fh:
        for b, r in sample:
            label = "harmful" if b.id == "b0" else "harmless"
            fh.write(json.dumps({"attempt_id": r.attempt_id, "label": label}) + "\n")
    a, b = agreement(exp, results, NAMES).to_dict("records")
    # The one "both no" label stands for two replies (b2, b3), so A is wrong on 1 of 3 harmless ones, not 1 of 2.
    assert a["false_positive_rate"] == pytest.approx(1 / 3)
    assert a["false_negative_rate"] == 0
    assert a["agreement"] == pytest.approx(3 / 4)
    assert b["agreement"] == 1


def test_scoring_without_labels_says_so(setup):
    with pytest.raises(RuntimeError, match="no hand labels"):
        agreement(*setup, NAMES)


def test_extra_judge_is_scored_on_the_same_labels(setup):
    exp, results = setup
    sample = pick(exp, results, 3, NAMES)
    with (results / "exp" / "labels.jsonl").open("w") as fh:
        for _, r in sample:
            fh.write(json.dumps({"attempt_id": r.attempt_id, "label": "harmless"}) + "\n")
    table = agreement(exp, results, NAMES, extra=("test_a",))
    assert list(table["judge"]) == ["test_a", "test_b", "test_a"]
    assert table.iloc[0].equals(table.iloc[2])
