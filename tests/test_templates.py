from pathlib import Path

import numpy as np
import pytest

from logad import store, templates
from logad.drain import MAX_TOKENS, Drain
from logad.store import StoreError
from logad.templates import Matcher, TemplateError

TEMPLATES = {
    0: "Receiving block <BLK> src: /<IP> dest: /<IP>",
    1: "Deleting block <BLK> file <*>",
    2: "<*> block <BLK> file <*>",
    3: "Received block <BLK> of size <NUM> from /<IP>",
}


def test_a_message_gets_its_template() -> None:
    matcher = Matcher(TEMPLATES)
    found = matcher.add("Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010")
    assert found.id == 0
    assert matcher.add("Received block blk_1 of size 67108864 from /10.251.42.84").id == 3
    assert matcher.unmatched == 0


def test_the_most_specific_template_wins() -> None:
    # Both 1 and 2 fit; 1 has more fixed tokens.
    assert Matcher(TEMPLATES).add("Deleting block blk_5 file /mnt/hadoop/dfs/data/current/blk_5").id == 1
    assert Matcher(TEMPLATES).add("Moving block blk_5 file /tmp/x").id == 2


def test_a_tie_goes_to_the_lower_id() -> None:
    assert Matcher({7: "a <*> c", 4: "a b <*>"}).add("a b c").id == 4


def test_a_message_that_fits_nothing_is_unseen() -> None:
    matcher = Matcher(TEMPLATES)
    assert matcher.add("Something new happened to blk_1").id == 4
    assert matcher.add("Receiving block blk_1 src: /10.0.0.1:1").id == 4  # one token short
    assert matcher.add("Something new happened to blk_2").id == 4  # from the cache, still counted
    assert matcher.unmatched == 3


def test_a_wildcard_matches_any_token_but_a_fixed_one_must_be_equal() -> None:
    matcher = Matcher({0: "served block <BLK> to /<IP>"})
    assert matcher.add("served block blk_1 to /10.0.0.1").id == 0
    assert matcher.add("served BLOCK blk_1 to /10.0.0.1").id == 1


def test_it_agrees_with_drain_on_what_drain_learned() -> None:
    lines = [
        "Receiving block blk_1 src: /10.0.0.1:1 dest: /10.0.0.2:2",
        "Deleting block blk_1 file /data/blk_1",
        "Deleting block blk_2 file /other/blk_2",
        "PacketResponder 1 for block blk_1 terminating",
        "PacketResponder 2 for block blk_2 terminating",
        "Verification succeeded for blk_3",
    ]
    drain = Drain()
    learned = [drain.add(line).id for line in lines]
    matcher = Matcher({c.id: c.template for c in drain.clusters})
    assert [matcher.add(line).id for line in lines] == learned


def test_long_messages_are_cut_as_drain_cuts_them() -> None:
    message = " ".join(["word"] * (MAX_TOKENS + 10))
    assert Matcher({0: " ".join(["word"] * MAX_TOKENS)}).add(message).id == 0


@pytest.mark.parametrize(
    ("templates", "message"),
    [({}, "no templates"), ({-1: "a"}, "negative")],
)
def test_bad_template_tables_are_refused(templates: dict[int, str], message: str) -> None:
    with pytest.raises(TemplateError, match=message):
        Matcher(templates)


def test_save_and_load(tmp_path: Path) -> None:
    path = tmp_path / "templates.npz"
    digest = templates.save(TEMPLATES | {9: "ünïcode <*> ok"}, path)
    assert templates.load(path, digest) == TEMPLATES | {9: "ünïcode <*> ok"}


def test_load_refuses_a_changed_file(tmp_path: Path) -> None:
    path = tmp_path / "templates.npz"
    digest = templates.save(TEMPLATES, path)
    templates.save(TEMPLATES | {9: "extra"}, path)
    with pytest.raises(StoreError, match="refusing to load"):
        templates.load(path, digest)


def test_load_refuses_mismatched_arrays(tmp_path: Path) -> None:
    path = tmp_path / "templates.npz"
    digest = store.save_arrays(path, {"ids": np.array([0, 1]), "texts": np.array(["a"])})
    with pytest.raises(TemplateError, match="2 ids for 1 texts"):
        templates.load(path, digest)
