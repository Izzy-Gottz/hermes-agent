"""(fork) The active rows a planned ``/retry`` rewrite was read from, for one comparison inside its write.

The rewrite writes back rows it read earlier. Memoe's Slack cleanup replaces words in place (same row ids),
so pinning ids alone let the old words back in. This holds every stored column, whatever the columns are, and
lives only in memory for the length of one ``/retry``: never saved, hashed, printed or logged.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Optional

__all__ = ["ActiveRows"]


class ActiveRows:
    """An opaque copy of a session's active rows. ``clear`` frees it, and a freed copy matches nothing. A write
    that outlives its caller (``hold``) keeps it through ``clear`` and frees it itself (``release``)."""

    __slots__ = ("_held", "_in_write")

    def __init__(self, origin: Any, session_id: str, columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        self._held: Optional[tuple] = (origin, str(session_id), tuple(columns), [tuple(row) for row in rows])
        self._in_write = False

    def __repr__(self) -> str:
        return "<ActiveRows>"

    def __reduce__(self):
        raise TypeError("ActiveRows is never saved")

    def hold(self) -> None:
        self._in_write = True

    def release(self) -> None:
        self._held = None

    def clear(self) -> None:
        if not self._in_write:
            self._held = None

    def matches(self, origin: Any, session_id: str, columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> bool:
        """Whether the same store and session still hold exactly these rows: the same columns, rows and order,
        and every value of the same type (``1`` is not ``1.0``). Reads ``rows`` one at a time."""
        held = self._held
        if held is None or held[:3] != (origin, str(session_id), tuple(columns)):
            return False
        current = iter(rows)
        for kept in held[3]:
            row = next(current, None)
            if row is None or len(row) != len(kept) or any(
                    type(now) is not type(then) or now != then for now, then in zip(row, kept)):
                return False
        return next(current, None) is None
