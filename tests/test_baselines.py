import numpy as np
import pytest

from logad.dataset import Blocks
from logad.models.baselines import ModelError, RareTemplate, grep_rule

TEMPLATES = {
    0: "Receiving block <BLK> src: /<IP> dest: /<IP>",
    1: "writeBlock <BLK> received exception java.io.IOException: <*>",
    2: "Unexpected ERROR trying to delete block <BLK>.",
    3: "<IP>:Failed to transfer <BLK> to <IP>",
    4: "Deleting block <BLK> file <*>",
}


def test_grep_rule_matches_any_line_ignoring_case() -> None:
    blocks = Blocks.from_lists([[0, 4], [0, 1, 4], [2], [3, 0], [4]])
    assert grep_rule(blocks, TEMPLATES).tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]


def test_grep_rule_refuses_ids_with_no_text() -> None:
    with pytest.raises(ModelError, match=r"2 template ids have no text, e\.g\. 7"):
        grep_rule(Blocks.from_lists([[0, 7], [9]]), TEMPLATES)


def test_grep_rule_with_ids_missing_from_the_middle() -> None:
    assert grep_rule(Blocks.from_lists([[5], [0]]), {0: "fine", 5: "failed"}).tolist() == [1.0, 0.0]


def test_rare_template_scores_the_rarest_line() -> None:
    # Template 0 is 6 of 8 training lines, template 1 is 2 of 8.
    model = RareTemplate.fit(Blocks.from_lists([[0, 0, 0], [0, 0, 1], [0, 1]]))
    scores = model.score(Blocks.from_lists([[0], [0, 1], [1, 1]]))
    assert scores == pytest.approx([-np.log(6 / 8), -np.log(2 / 8), -np.log(2 / 8)])


def test_templates_never_seen_in_training_score_infinity() -> None:
    model = RareTemplate.fit(Blocks.from_lists([[0, 2], [2]]))
    # 1 sits inside the table with a count of 0; 9 is past its end.
    assert model.score(Blocks.from_lists([[1], [9], [0, 9], [2]])).tolist()[:3] == [np.inf, np.inf, np.inf]


def test_rare_template_learns_from_training_blocks_only() -> None:
    train = Blocks.from_lists([[0, 0, 1]])
    model = RareTemplate.fit(train)
    before = model.surprise.copy()
    model.score(Blocks.from_lists([[2, 2, 2], [1]]))
    assert np.array_equal(model.surprise, before)
    assert len(model.surprise) == 2


def test_rare_template_needs_training_blocks() -> None:
    with pytest.raises(ModelError, match="no training blocks"):
        RareTemplate.fit(Blocks.from_lists([]))
