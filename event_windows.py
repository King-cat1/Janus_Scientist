"""Prepare Janus windows from in-memory events and precomputed embeddings."""
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

Example = tuple[Tensor, Tensor]


@dataclass(frozen=True)
class Career:
    """One ordered author history, including paper and auxiliary events."""

    embeddings: Tensor
    calendar_year: Sequence[int]
    field: Sequence[int]
    paper_id: Sequence[str | None]

    def __post_init__(self):
        size = len(self.embeddings)
        if self.embeddings.shape != (size, 96):
            raise ValueError("Embeddings must have shape [events, 96].")
        if any(len(values) != size for values in (self.calendar_year, self.field, self.paper_id)):
            raise ValueError("Event metadata must align with the embedding rows.")
        if any(a > b for a, b in zip(self.calendar_year, self.calendar_year[1:])):
            raise ValueError("Supply events in chronological order.")
        if any(not 0 <= field <= 292 for field in self.field):
            raise ValueError("Field IDs must lie between 0 and 292.")
        if any(field > 0 and not paper for field, paper in zip(self.field, self.paper_id)):
            raise ValueError("Each positive field ID requires a paper ID.")


def sinusoidal_time(coordinates: Sequence[int], reference: Tensor) -> Tensor:
    """Use the archived sine-then-cosine ordering of the 96 time channels."""
    frequency = 1.0 / (10000 ** (torch.arange(0, 96, 2, device=reference.device).float() / 96))
    angle = torch.as_tensor(coordinates, device=reference.device).float()[:, None] * frequency
    return torch.cat((angle.sin(), angle.cos()), dim=-1)


def calendar_embeddings(content: Tensor, years: Sequence[int]) -> Tensor:
    """Add calendar-year encoding to prepared content-only embeddings."""
    if content.shape != (len(years), 96):
        raise ValueError("Provide one 96-dimensional content vector per year entry.")
    return content + sinusoidal_time(years, content)


def training_windows(career: Career, cutoff_year: int = 2017, width: int = 48) -> Iterator[Example]:
    """Build shifted next-event targets with the manuscript's window policy."""
    if not 1 <= width <= 48:
        raise ValueError("Window width must be between 1 and 48.")
    stop = next((i for i, year in enumerate(career.calendar_year) if year > cutoff_year),
                len(career.calendar_year))
    if stop < 2:
        return
    fields = torch.tensor(career.field[:stop], dtype=torch.long, device=career.embeddings.device)
    if stop <= width:
        yield career.embeddings[:stop - 1], fields[1:]
        return
    for start in range(stop - width):
        end = start + width
        yield career.embeddings[start:end], fields[start + 1:end + 1]


def paper_examples(career: Career, target_papers: Sequence[str], width: int = 48) -> Iterator[Example]:
    """Pair each selected paper's first event boundary with all its field labels."""
    if not 1 <= width <= 48:
        raise ValueError("Window width must be between 1 and 48.")
    starts: dict[str, int] = {}
    labels: dict[str, set[int]] = {}
    for index, (paper, field) in enumerate(zip(career.paper_id, career.field)):
        if paper:
            starts.setdefault(paper, index)
            if field:
                labels.setdefault(paper, set()).add(field)
    if len(set(target_papers)) != len(target_papers):
        raise ValueError("Target paper IDs must be unique within an author history.")
    for paper in target_papers:
        start = starts.get(paper, 0)
        if start == 0 or paper not in labels:
            raise ValueError(f"Target paper needs a prior history and at least one field: {paper}")
        target = torch.zeros(292, dtype=torch.bool, device=career.embeddings.device)
        target[[field - 1 for field in sorted(labels[paper])]] = True
        yield career.embeddings[max(0, start - width):start], target


def collate(examples: Sequence[Example], *, paper_level: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """Right-pad histories and stack paper targets or pad event targets."""
    histories, targets = zip(*examples)
    embeddings = pad_sequence(histories, batch_first=True)
    lengths = torch.tensor([len(x) for x in histories], device=embeddings.device)
    padding = torch.arange(embeddings.size(1), device=embeddings.device) >= lengths[:, None]
    labels = torch.stack(targets) if paper_level else pad_sequence(targets, batch_first=True)
    return embeddings, padding, labels
