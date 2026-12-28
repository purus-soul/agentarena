"""Keyword search (BM25) over the text files in one folder."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from core.models import StrictModel
from tools.registry import Tool, ToolError

SUFFIXES = {".md", ".txt"}
MAX_FILE_BYTES = 200_000
K1, B = 1.5, 0.75  # standard BM25 constants
# Ignored so that a question cannot "match" a passage on filler words alone.
STOPWORDS = frozenset(
    "a an and are as at be by did do does for from how in is it of on or "
    "that the this to was were what when where which who why with".split()
)


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


@dataclass(frozen=True)
class Passage:
    source: str
    text: str
    terms: Counter[str]


class SearchInput(StrictModel):
    query: str = Field(min_length=1, max_length=200, description="Words to look for")
    top_k: int = Field(default=3, ge=1, le=5, description="Maximum passages to return")


class SearchMatch(StrictModel):
    source: str
    text: str
    score: float


class SearchOutput(StrictModel):
    matches: tuple[SearchMatch, ...]


def load_passages(root: Path) -> list[Passage]:
    """Split every document into paragraphs. Bad setup fails here, not mid-run."""
    if not root.is_dir():
        raise ValueError(f"document folder not found: {root}")
    base = root.resolve()
    passages: list[Passage] = []
    for path in sorted(base.iterdir()):
        if path.suffix.lower() not in SUFFIXES or not path.is_file():
            continue
        if not path.resolve().is_relative_to(base):  # link pointing elsewhere
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"document too large: {path.name}")
        for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig")):
            terms = Counter(tokenize(block))
            if terms:
                passages.append(Passage(path.name, block.strip(), terms))
    if not passages:
        raise ValueError(f"no searchable text in: {root}")
    return passages


class DocumentSearch(Tool):
    name = "document_search"
    description = "Find passages in the local documents that match some keywords."
    input_model = SearchInput

    def __init__(self, root: Path) -> None:
        self._passages = load_passages(root)
        self._average_length = sum(p.terms.total() for p in self._passages) / len(
            self._passages
        )
        # In how many passages each word appears: rarer words count for more.
        self._frequency = Counter(t for p in self._passages for t in p.terms)

    def _score(self, passage: Passage, query: list[str]) -> float:
        total = len(self._passages)
        length_penalty = K1 * (1 - B + B * passage.terms.total() / self._average_length)
        score = 0.0
        for term in query:
            count = passage.terms[term]
            if count:
                found = self._frequency[term]
                rarity = math.log(1 + (total - found + 0.5) / (found + 0.5))
                score += rarity * count * (K1 + 1) / (count + length_penalty)
        return score

    def run(self, args: SearchInput) -> BaseModel:
        query = sorted(set(tokenize(args.query)))
        if not query:
            raise ToolError("query has no searchable words")
        scored = [(self._score(p, query), p) for p in self._passages]
        # Stable sort: ties keep file order, so every run gives the same result.
        ranked = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])
        return SearchOutput(
            matches=tuple(
                SearchMatch(source=p.source, text=p.text, score=round(score, 4))
                for score, p in ranked[: args.top_k]
            )
        )
