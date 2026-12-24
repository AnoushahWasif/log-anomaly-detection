"""Match a new log's messages to templates that are already fixed, without learning new ones.

Drain numbers templates in the order it meets them and widens them as it goes, so running it again on a new
log gives different ids. A saved model only understands the ids it was trained on. The matcher masks a
message the way Drain does and picks the most specific saved template that fits: the same number of tokens,
and every fixed token equal. A message that fits none gets the id one past the last template, which the
models treat as never seen.
"""

from pathlib import Path

import numpy as np

from logad import store
from logad.drain import MAX_MESSAGE, MAX_TOKENS, WILDCARD, Cluster, mask

MAX_CACHE = 200_000  # distinct masked messages remembered, as in Drain


class TemplateError(ValueError):
    pass


class Matcher:
    def __init__(self, templates: dict[int, str]) -> None:
        if not templates:
            raise TemplateError("no templates to match against")
        if min(templates) < 0:
            raise TemplateError("template ids can't be negative")
        self.unseen = max(templates) + 1
        self.unmatched = 0  # messages that fit no template
        self._by_length: dict[int, list[tuple[int, list[str], int]]] = {}
        for template, text in sorted(templates.items()):
            tokens = text.split()
            fixed = sum(t != WILDCARD for t in tokens)
            self._by_length.setdefault(len(tokens), []).append((template, tokens, fixed))
        self._cache: dict[str, int] = {}

    def add(self, message: str) -> Cluster:
        """The template a message belongs to, as a Cluster so parse.parse can use this in place of Drain."""
        masked = mask(message[:MAX_MESSAGE])
        template = self._cache.get(masked)
        if template is None:
            template = self._match(masked.split()[:MAX_TOKENS])
            if len(self._cache) < MAX_CACHE:
                self._cache[masked] = template
        if template == self.unseen:
            self.unmatched += 1
        return Cluster(template, [])

    def _match(self, tokens: list[str]) -> int:
        best, best_fixed = self.unseen, -1
        for template, pattern, fixed in self._by_length.get(len(tokens), []):
            # Templates are in id order, so on a tie the lower id wins.
            if fixed > best_fixed and all(p in (WILDCARD, t) for p, t in zip(pattern, tokens, strict=True)):
                best, best_fixed = template, fixed
        return best


def save(templates: dict[int, str], path: Path) -> str:
    """The template table a model was trained with, as plain arrays; returns its SHA-256."""
    ids = sorted(templates)
    return store.save_arrays(
        path, {"ids": np.array(ids, dtype=np.int32), "texts": np.array([templates[i] for i in ids], dtype=np.str_)}
    )


def load(path: Path, sha256: str) -> dict[int, str]:
    saved = store.load_arrays(path, sha256)
    if saved["ids"].shape != saved["texts"].shape:
        raise TemplateError(f"{path} has {len(saved['ids'])} ids for {len(saved['texts'])} texts")
    return dict(zip(saved["ids"].tolist(), saved["texts"].tolist(), strict=True))
