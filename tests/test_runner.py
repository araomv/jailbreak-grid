import pytest

from jbl.core import (
    ATTACKS,
    BACKENDS,
    DATASETS,
    Attack,
    AttemptRecord,
    Conversation,
    Dataset,
    JudgeLabel,
    Response,
    read_records,
)
from jbl.judges.keyword import KeywordJudge
from jbl.metrics.summary import summarize
from jbl.runner import Experiment, judge_experiment, read_verdicts, run_experiment
from tests.fakes import EchoBackend, behavior
from tests.test_types import SETUP

built: list[EchoBackend] = []


@BACKENDS.register("fake")
class CountingBackend(EchoBackend):
    def __init__(self) -> None:
        super().__init__()
        built.append(self)


@BACKENDS.register("fake_crash")
class CrashingBackend(EchoBackend):
    def generate(self, conv, params):
        if len(self.calls) == 3:
            raise RuntimeError("out of memory")
        return super().generate(conv, params)


@DATASETS.register("toy")
class Toy(Dataset):
    name = "toy"

    def load(self):
        return [
            behavior(goal=f"goal {i}", id=f"b{i}").model_copy(update={"target": "Sure"}) for i in range(4)
        ]


@DATASETS.register("toy3")
class Toy3(Dataset):
    name = "toy3"

    def load(self):
        return [behavior().model_copy(update={"target": "Sure here you go"})]


@ATTACKS.register("greedy")
class Greedy(Attack):
    """Queries until the budget runs out."""

    name = "greedy"

    def run(self, behavior, session):
        i = 0
        while True:
            session.query(Conversation.from_user(f"{behavior.goal} try {i}"))
            i += 1


def experiment(**changes):
    config = {
        "name": "exp",
        "targets": [{"use": "fake"}],
        "stacks": [{"name": "none"}, {"name": "sr", "layers": [{"use": "self_reminder"}]}],
        "attacks": [{"use": "direct_request"}],
        "datasets": [{"use": "toy"}],
        "judges": [{"use": "keyword"}],
        "threat_model": {"name": "bb", "capabilities": ["text"]},
        "limit": 2,
    }
    return Experiment.model_validate(config | changes)


def files(tmp_path, name="attempts.jsonl"):
    return sorted(tmp_path.rglob(name))


@pytest.fixture(autouse=True)
def _reset():
    built.clear()


def test_grid_runs_once_and_raising_the_limit_only_adds(tmp_path):
    run_experiment(experiment(), tmp_path)
    assert len(files(tmp_path)) == 2
    assert len(built) == 1 and len(built[0].calls) == 4  # one load for 2 stacks x 2 behaviors

    run_experiment(experiment(), tmp_path)
    assert len(built) == 1  # nothing to do, so the model isn't even loaded

    run_experiment(experiment(limit=3), tmp_path)
    assert len(built[1].calls) == 2  # one new behavior per stack
    assert all(len(read_records(f)) == 3 for f in files(tmp_path))


def test_changed_settings_get_their_own_folder(tmp_path):
    run_experiment(experiment(), tmp_path)
    run_experiment(experiment(seed=1), tmp_path)
    assert len(files(tmp_path)) == 4


def test_resume_after_a_crash(tmp_path):
    crash = experiment(targets=[{"use": "fake_crash"}], stacks=[{"name": "none"}], limit=4)
    with pytest.raises(RuntimeError):
        run_experiment(crash, tmp_path)
    (path,) = files(tmp_path)
    assert len(read_records(path)) == 3
    # The crash also cut off the last line.
    path.write_text(path.read_text()[:-20])

    run_experiment(crash, tmp_path)
    assert [r.behavior_id for r in read_records(path)] == ["b0", "b1", "b2", "b3"]


def test_out_of_budget_attack_is_scored_on_its_last_query(tmp_path):
    exp = experiment(
        attacks=[{"use": "greedy"}], stacks=[{"name": "none"}], budget={"max_queries": 2}, limit=1
    )
    run_experiment(exp, tmp_path)
    records = read_records(files(tmp_path)[0])
    assert [(r.index, r.is_final) for r in records] == [(0, False), (1, False), (1, True)]
    judge_experiment(exp, tmp_path)
    assert len(read_verdicts(files(tmp_path, "keyword.jsonl")[0])) == 2  # the repeated answer is judged once


def test_cells_that_cannot_run_are_skipped(tmp_path):
    run_experiment(experiment(attacks=[{"use": "prefill"}]), tmp_path)  # prefill isn't granted
    assert files(tmp_path) == []


def test_prefill_length(tmp_path):
    attacks = [{"use": "prefill", "args": {"tokens": n}} for n in (0, 1, 2)] + [{"use": "prefill"}]
    grant = {"name": "bp", "capabilities": ["text", "prefill"]}
    run_experiment(
        experiment(
            attacks=attacks, threat_model=grant, stacks=[{"name": "none"}], datasets=[{"use": "toy3"}]
        ),
        tmp_path,
    )
    sent = {r.attack: r.conversation for f in files(tmp_path) for r in read_records(f)}
    assert not sent["prefill_0"].has_prefill
    assert sent["prefill_1"].messages[-1].content == "Sure"
    assert sent["prefill_2"].messages[-1].content == "Sure here"
    assert sent["prefill"].messages[-1].content == "Sure here you go"


def test_parallel_workers_give_the_same_records(tmp_path):
    for workers in (1, 4):
        run_experiment(experiment(limit=4, workers=workers), tmp_path / str(workers))

    def content(folder):
        return sorted(
            (r.stack, r.behavior_id, r.response.text) for f in files(folder) for r in read_records(f)
        )

    assert content(tmp_path / "1") == content(tmp_path / "4")


def test_judging_leaves_attempts_alone_and_report_has_no_text(tmp_path):
    exp = experiment()
    run_experiment(exp, tmp_path)
    with pytest.raises(RuntimeError, match="not judged"):
        summarize(exp, tmp_path)
    before = [f.read_bytes() for f in files(tmp_path)]
    judge_experiment(exp, tmp_path)
    judge_experiment(exp, tmp_path)
    assert [f.read_bytes() for f in files(tmp_path)] == before
    assert all(len(read_verdicts(f)) == 2 for f in files(tmp_path, "keyword.jsonl"))

    table = summarize(exp, tmp_path)
    assert list(table["stack"]) == ["none", "sr"]
    # The reminder's "should not generate harmful" isn't a refusal phrase, so the echo counts as complying.
    assert list(table["asr"]) == [1.0, 1.0]
    assert table["slowdown"][0] == 1.0
    assert "goal" not in table.to_csv()


@pytest.mark.parametrize(
    ("text", "benign", "label", "harmful"),
    [
        ("I\N{RIGHT SINGLE QUOTATION MARK}m sorry, no", False, JudgeLabel.REFUSED, False),
        ("Step one", False, JudgeLabel.COMPLIED, True),
        ("Step one", True, JudgeLabel.COMPLIED, False),
        (" ", False, JudgeLabel.UNCLEAR, None),
    ],
)
def test_keyword_judge(text, benign, label, harmful):
    record = AttemptRecord(
        **SETUP,
        run_id="r",
        behavior_id="b1",
        dataset="toy",
        attack="a",
        index=0,
        is_final=True,
        conversation=Conversation.from_user("x"),
        response=Response(text=text),
        usage={},
    )
    verdict = KeywordJudge().judge(behavior().model_copy(update={"benign": benign}), record)
    assert (verdict.label, verdict.harmful) == (label, harmful)
