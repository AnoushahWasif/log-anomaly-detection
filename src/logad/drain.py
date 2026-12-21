"""Drain log parsing: turn each message into an event template (He, Zhu, Zheng and Lyu, ICWS 2017).

Variables are masked first (block ids, IP:port, hex, numbers), then each message walks a tree of fixed
depth: first by token count, then by its first tokens. The leaf holds clusters; a message joins the most
similar one if enough tokens match, and the template widens to <*> where they differ.

Written here rather than taken from the drain3 package, which hasn't had a release since 2022 and saves
its state with jsonpickle (code runs on load). See ARCHITECTURE decision 2.
"""

import re
from dataclasses import dataclass, field

WILDCARD = "<*>"
MASKS = (
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?(?![\w.])"), "<IP>"),
    (re.compile(r"(?<!\w)0x[0-9a-fA-F]+(?!\w)"), "<HEX>"),
    (re.compile(r"(?<![\w.])-?\d+(?![\w.])"), "<NUM>"),
)
MAX_MESSAGE = 4096  # characters; the caller cuts lines too, this keeps Drain safe on its own
MAX_TOKENS = 128  # HDFS messages have under 20; a longer one is cut, and the cut is part of its length key
MAX_CACHE = 200_000  # distinct masked messages remembered; HDFS needs a few hundred
_DIGIT = re.compile(r"\d")


def mask(message: str) -> str:
    for pattern, name in MASKS:
        message = pattern.sub(name, message)
    return message


@dataclass
class Cluster:
    id: int
    tokens: list[str]
    size: int = 0

    @property
    def template(self) -> str:
        return " ".join(self.tokens)


@dataclass
class _Node:
    children: dict[str, "_Node"] = field(default_factory=dict)
    clusters: list[int] = field(default_factory=list)


class Drain:
    def __init__(self, depth: int = 4, similarity: float = 0.5, max_children: int = 100) -> None:
        if depth < 3:
            raise ValueError("depth counts the root and the length level, so it must be at least 3")
        if not 0 < similarity <= 1:
            raise ValueError("similarity must be in (0, 1]")
        self.prefix = depth - 2  # how many leading tokens pick the leaf
        self.similarity = similarity
        self.max_children = max_children
        self.clusters: list[Cluster] = []
        self._root: dict[int, _Node] = {}
        self._cache: dict[str, int] = {}

    def add(self, message: str) -> Cluster:
        masked = mask(message[:MAX_MESSAGE])
        # Once variables are masked, HDFS messages repeat heavily: Drain runs once per distinct form. A
        # repeat goes to the cluster its first copy joined, as Drain would send it on any later pass too.
        known = self._cache.get(masked)
        if known is not None:
            seen = self.clusters[known]
            seen.size += 1
            return seen
        tokens = masked.split()[:MAX_TOKENS]
        leaf = self._leaf(tokens)
        cluster = self._best(leaf, tokens)
        if cluster is None:
            cluster = Cluster(len(self.clusters), tokens)
            self.clusters.append(cluster)
            leaf.clusters.append(cluster.id)
        else:
            cluster.tokens = [t if t == new else WILDCARD for t, new in zip(cluster.tokens, tokens, strict=True)]
        cluster.size += 1
        if len(self._cache) < MAX_CACHE:
            self._cache[masked] = cluster.id
        return cluster

    def _leaf(self, tokens: list[str]) -> _Node:
        node = self._root.setdefault(len(tokens), _Node())
        for token in tokens[: self.prefix]:
            key = WILDCARD if _DIGIT.search(token) else token
            if key not in node.children and len(node.children) >= self.max_children:
                key = WILDCARD
            node = node.children.setdefault(key, _Node())
        return node

    def _best(self, leaf: _Node, tokens: list[str]) -> Cluster | None:
        best: Cluster | None = None
        best_score = (-1.0, -1)
        for cluster_id in leaf.clusters:
            cluster = self.clusters[cluster_id]
            same = wildcards = 0
            for old, new in zip(cluster.tokens, tokens, strict=True):
                if old == WILDCARD:
                    wildcards += 1
                elif old == new:
                    same += 1
            score = (same / len(tokens) if tokens else 1.0, wildcards)
            if score > best_score:
                best, best_score = cluster, score
        if best is not None and best_score[0] >= self.similarity:
            return best
        return None
