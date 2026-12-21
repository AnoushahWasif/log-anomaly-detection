import pytest

from logad import drain
from logad.drain import WILDCARD, Drain, mask


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
            "Receiving block <BLK> src: /<IP> dest: /<IP>",
        ),
        ("Received block blk_123 of size 67108864 from /10.251.42.84", "Received block <BLK> of size <NUM> from /<IP>"),
        ("PacketResponder 2 for block blk_5 terminating", "PacketResponder <NUM> for block <BLK> terminating"),
        ("offset 0x1F00 changed", "offset <HEX> changed"),
        ("delta -42 and 7", "delta <NUM> and <NUM>"),
        # Numbers inside words and paths are left alone: they're part of a name, not a value.
        ("/mnt/hadoop/job_200811092030_0001/job.jar", "/mnt/hadoop/job_200811092030_0001/job.jar"),
        ("version 1.2.3 released", "version 1.2.3 released"),
        ("datanode10 restarted", "datanode10 restarted"),
    ],
)
def test_mask(message: str, expected: str) -> None:
    assert mask(message) == expected


def test_same_event_with_different_values_is_one_template() -> None:
    d = Drain()
    a = d.add("Receiving block blk_1 src: /10.0.0.1:1 dest: /10.0.0.2:50010")
    b = d.add("Receiving block blk_2 src: /10.0.0.3:2 dest: /10.0.0.4:50010")
    assert a is b
    assert a.template == "Receiving block <BLK> src: /<IP> dest: /<IP>"
    assert a.size == 2


def test_a_differing_word_widens_the_template() -> None:
    d = Drain()
    a = d.add("Deleting block blk_1 file /mnt/hadoop/dfs/data/current/subdir1/blk_1")
    b = d.add("Deleting block blk_2 file /mnt/hadoop/dfs/data/current/subdir7/blk_2")
    assert a is b
    assert a.template == f"Deleting block <BLK> file {WILDCARD}"


def test_different_events_stay_apart() -> None:
    d = Drain()
    events = [
        "PacketResponder 1 for block blk_1 terminating",
        "PacketResponder 1 for block blk_2 Interrupted.",
        "Verification succeeded for blk_3",
        "Served block blk_4 to /10.0.0.1",
    ]
    clusters = [d.add(e) for e in events]
    assert len({c.id for c in clusters}) == 3  # the first two differ in one token out of 6
    assert len(d.clusters) == 3
    assert clusters[0].template == f"PacketResponder <NUM> for block <BLK> {WILDCARD}"


def test_threshold_decides_whether_lines_join() -> None:
    strict, loose = Drain(similarity=0.9), Drain(similarity=0.3)
    for d in (strict, loose):
        d.add("alpha beta gamma delta")
        d.add("alpha beta zeta theta")
    assert len(strict.clusters) == 2
    assert len(loose.clusters) == 1
    assert loose.clusters[0].template == f"alpha beta {WILDCARD} {WILDCARD}"


def test_token_count_separates_events() -> None:
    d = Drain()
    d.add("Reopen Block blk_1")
    d.add("Reopen Block blk_1 now")
    assert len(d.clusters) == 2


def test_tokens_with_digits_dont_split_the_tree() -> None:
    d = Drain(similarity=0.5)
    a = d.add("node7 lost contact with master")
    b = d.add("node8 lost contact with master")
    assert a is b
    assert a.template == f"{WILDCARD} lost contact with master"


def test_wildcards_count_towards_the_best_match() -> None:
    d = Drain(similarity=0.5)
    d.add("a b c d")
    d.add("a b x y")  # widens to a b <*> <*>
    joined = d.add("a b p q")
    assert joined.template == f"a b {WILDCARD} {WILDCARD}"
    assert len(d.clusters) == 1


def test_repeats_come_from_the_cache() -> None:
    d = Drain()
    for n in range(1000):
        d.add(f"Verification succeeded for blk_{n}")
    assert len(d.clusters) == 1
    assert d.clusters[0].size == 1000
    assert len(d._cache) == 1


def test_the_cache_has_a_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(drain, "MAX_CACHE", 3)
    d = Drain()
    for word in ["a", "b", "c", "d", "e"]:
        d.add(f"stage finished with result {word}")
    assert len(d._cache) == 3
    assert d.clusters[0].size == 5  # still parsed, just not remembered


def test_max_children_sends_new_prefixes_to_a_wildcard_branch() -> None:
    d = Drain(similarity=0.9, max_children=2)
    for first in ["start", "stop", "pause", "resume"]:
        d.add(f"{first} the service now")
    root = d._root[4]
    assert set(root.children) == {"start", "stop", WILDCARD}
    assert len(d.clusters) == 4  # still told apart inside the wildcard branch by similarity


def test_hostile_lines_are_cut() -> None:
    d = Drain()
    long_message = "x " * (drain.MAX_MESSAGE * 4)
    cluster = d.add(long_message)
    assert len(cluster.tokens) == drain.MAX_TOKENS
    many_tokens = " ".join(f"t{n}" for n in range(drain.MAX_TOKENS * 3))
    assert len(d.add(many_tokens).tokens) == drain.MAX_TOKENS


def test_empty_message() -> None:
    d = Drain()
    a = d.add("")
    b = d.add("   ")
    assert a is b
    assert a.template == ""


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"depth": 2}, "at least 3"), ({"similarity": 0}, r"\(0, 1\]"), ({"similarity": 1.5}, r"\(0, 1\]")],
)
def test_bad_settings(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Drain(**kwargs)  # type: ignore[arg-type]
