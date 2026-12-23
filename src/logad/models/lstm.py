"""LSTM next-event model, DeepLog's own (Du et al., CCS 2017), small enough for a CPU.

The input is the window of the previous WINDOW events (start-padded, as in the n-gram); the output is a
distribution over the next event, the end marker included. It's trained on normal blocks only.

Normal blocks repeat themselves: 333,879 of them have only about 50,000 distinct windows. So training runs
on each distinct (window, next event) pair once, weighted by how often it occurs, which gives the same loss
as every position and is far quicker. Scoring likewise runs the network once per distinct window.

Block scores match the n-gram's: the worst rank of an actual event among the predictions (an event never
seen as a next event in training ranks last, at V + 1) and the worst surprise, -log P (+inf for such an
event: the model gives it no probability at all).

Weights are saved as plain arrays, not with torch.save, which pickles.
"""

from collections import Counter
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from logad import store
from logad.dataset import Blocks, Scores
from logad.models.ngram import END, START

WINDOW = 10  # DeepLog's h for HDFS
EMBED, HIDDEN, LAYERS = 16, 64, 2
EPOCHS, BATCH, RATE = 30, 512, 3e-3
SEED = 20081109
PAD_INPUT, UNKNOWN_INPUT = 0, 1  # input slots for the start padding and for a template training never saw


class ModelError(ValueError):
    pass


class Net(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(inputs, EMBED)
        self.lstm = nn.LSTM(EMBED, HIDDEN, LAYERS, batch_first=True)
        self.out = nn.Linear(HIDDEN, outputs)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        steps, _ = self.lstm(self.embed(windows))
        out: torch.Tensor = self.out(steps[:, -1])
        return out


class LSTM:
    def __init__(self, inputs: npt.NDArray[np.int64], outputs: npt.NDArray[np.int64], net: Net) -> None:
        self.inputs = inputs  # template id of input slot 2, 3, ...
        self.outputs = outputs  # event id of each output class, the end marker included
        self.net = net.eval()
        self._slot = {int(t): i + 2 for i, t in enumerate(inputs)}
        self._class = {int(e): i for i, e in enumerate(outputs)}

    @property
    def events(self) -> int:
        return len(self.outputs)

    @classmethod
    def fit(cls, blocks: Blocks, epochs: int = EPOCHS, seed: int = SEED) -> Self:
        if epochs < 1:
            raise ModelError(f"epochs must be at least 1, not {epochs}")
        pairs = Counter(_steps(blocks))
        if not pairs:
            raise ModelError("no training events")
        inputs = np.array(sorted({e for window, _ in pairs for e in window if e != START}), dtype=np.int64)
        outputs = np.array(sorted({event for _, event in pairs}), dtype=np.int64)
        torch.manual_seed(seed)
        model = cls(inputs, outputs, Net(len(inputs) + 2, len(outputs)))
        x = torch.tensor([model._encode(window) for window, _ in pairs], dtype=torch.long)
        y = torch.tensor([model._class[event] for _, event in pairs], dtype=torch.long)
        weight = torch.tensor(list(pairs.values()), dtype=torch.float32)
        model._train(x, y, weight, epochs, torch.Generator().manual_seed(seed))
        return model

    def _train(self, x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, epochs: int, rng: torch.Generator) -> None:
        self.net.train()
        optimiser = torch.optim.Adam(self.net.parameters(), lr=RATE)
        loss_of = nn.CrossEntropyLoss(reduction="none")
        for _ in range(epochs):
            order = torch.randperm(len(x), generator=rng)
            for i in range(0, len(order), BATCH):
                batch = order[i : i + BATCH]
                optimiser.zero_grad()
                loss = (loss_of(self.net(x[batch]), y[batch]) * weight[batch]).sum() / weight[batch].sum()
                loss.backward()
                optimiser.step()
        self.net.eval()

    def score(self, blocks: Blocks) -> tuple[Scores, Scores]:
        """Worst rank and worst surprise in each block."""
        steps = list(_steps(blocks))
        if not steps:
            return np.empty(0), np.empty(0)
        windows = sorted({window for window, _ in steps})
        row = {w: i for i, w in enumerate(windows)}
        with torch.no_grad():
            x = torch.tensor([self._encode(w) for w in windows], dtype=torch.long)
            logp = torch.cat(
                [torch.log_softmax(self.net(x[i : i + 4096]), dim=1) for i in range(0, len(x), 4096)]
            ).numpy()
        rows = np.array([row[w] for w, _ in steps])
        classes = np.array([self._class.get(event, -1) for _, event in steps])
        seen = classes >= 0
        actual = np.where(seen, logp[rows, np.maximum(classes, 0)], -np.inf)
        rank = np.where(seen, (logp[rows] > actual[:, None]).sum(axis=1) + 1, self.events + 1).astype(np.float64)
        surprise = -actual
        # Each block has its lines plus the end marker as steps.
        starts = np.concatenate([[0], np.cumsum(np.diff(blocks.starts) + 1)[:-1]])
        return np.maximum.reduceat(rank, starts), np.maximum.reduceat(surprise, starts)

    def _encode(self, window: tuple[int, ...]) -> list[int]:
        return [PAD_INPUT if e == START else self._slot.get(e, UNKNOWN_INPUT) for e in window]

    def save(self, path: Path) -> str:
        arrays = {f"weight:{k}": v.detach().numpy() for k, v in self.net.state_dict().items()}
        return store.save_arrays(path, {**arrays, "inputs": self.inputs, "outputs": self.outputs})

    @classmethod
    def load(cls, path: Path, sha256: str) -> Self:
        saved = store.load_arrays(path, sha256)
        net = Net(len(saved["inputs"]) + 2, len(saved["outputs"]))
        try:
            net.load_state_dict({k[7:]: torch.from_numpy(v) for k, v in saved.items() if k.startswith("weight:")})
        except RuntimeError as e:
            raise ModelError(f"{path} doesn't hold this network's weights: {e}") from e
        return cls(saved["inputs"].astype(np.int64), saved["outputs"].astype(np.int64), net)


def _steps(blocks: Blocks) -> list[tuple[tuple[int, ...], int]]:
    """(window of the previous WINDOW events, next event) for every line of every block, then the end."""
    ids = blocks.ids.tolist()
    steps: list[tuple[tuple[int, ...], int]] = []
    for start, end in zip(blocks.starts[:-1].tolist(), blocks.starts[1:].tolist(), strict=True):
        padded = [START] * WINDOW + ids[start:end] + [END]
        steps.extend((tuple(padded[i - WINDOW : i]), padded[i]) for i in range(WINDOW, len(padded)))
    return steps
