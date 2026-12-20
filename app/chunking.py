"""Split documents into overlapping chunks that try not to cut through a paragraph."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for p in paragraphs:
        # A paragraph longer than one chunk is split on sentence ends, then hard-split if still too long.
        if len(p) <= size:
            pieces.append(p)
            continue
        for sentence in re.split(r"(?<=[.!?。！？])\s+", p):
            while len(sentence) > size:
                pieces.append(sentence[:size])
                sentence = sentence[size - overlap:]
            if sentence:
                pieces.append(sentence)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            # Start the overlap at a word boundary so chunks don't begin mid-word.
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = f"{tail} {piece}".strip() if tail else piece
            if len(current) > size:
                current = piece
        else:
            current = f"{current}\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return [Chunk(i, c) for i, c in enumerate(chunks)]
