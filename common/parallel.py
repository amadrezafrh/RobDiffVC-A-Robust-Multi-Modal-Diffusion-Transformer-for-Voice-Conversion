"""Common parallel helpers."""
from __future__ import annotations
from typing import Sequence, List, TypeVar

T = TypeVar("T")
__all__ = ["split_even"]

def split_even(items: Sequence[T], n_chunks: int) -> List[List[T]]:
    if n_chunks <= 1 or len(items) <= 1:
        return [list(items)]
    n_chunks = min(n_chunks, len(items))
    base = len(items) // n_chunks
    rem = len(items) % n_chunks
    out: List[List[T]] = []
    start = 0
    for i in range(n_chunks):
        size = base + (1 if i < rem else 0)
        end = start + size
        if size > 0:
            out.append(list(items[start:end]))
        start = end
    return out
