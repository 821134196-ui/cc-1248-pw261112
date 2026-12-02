"""Index store: pages, MVCC snapshots, cross-page scans, cursors.

Guarantees implemented here (each has a test):

1. One unique key per logical value, regardless of physical encoding.
   ``insert``/``update`` compare ``Value.fingerprint()``, never page bytes.

2. Range scans order *all* pages by a single logical key
   ``(value.sort_key(), value.fingerprint(), row_id)``.  A page boundary is
   invisible to the cursor, so paging cannot duplicate or skip a row that
   happens to sit on another page or in another encoding.

3. A cursor resumes strictly after the last emitted key.  It carries no
   page id and no offset, so a background rewrite that moves rows between
   pages does not invalidate it, and a scan started on a legacy page
   continues correctly onto a varint/fixed page.

4. Reads are snapshot reads.  Entries carry a commit version; a snapshot
   token pins the versions visible to the scan.  Concurrent updates
   therefore cannot make a multi-page scan miss or duplicate a row.

5. Rewrites are copy-on-write with epochs: a rewritten page gets duplicate
   entries at the same commit version and a higher physical epoch.  Readers
   prefer the highest epoch, so logical content never doubles.  The old
   page's entries are retained until compaction, which makes a committed or
   partially applied rewrite rollbackable.  After compaction, rollback is
   impossible: that is the migration's point of no return.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field

from .codec import ALL_ENCODINGS, E_LEGACY, EncodingError, canonical_bytes, decode, encode
from .domain import KIND_NAMES, Value


class StoreError(Exception):
    pass


class RowNotFound(StoreError):
    pass


class UniqueConflict(StoreError):
    def __init__(self, existing_row, conflicted_value: Value):
        self.existing_row = existing_row
        self.conflicted_value = conflicted_value
        super().__init__(
            f"unique conflict: {conflicted_value.canonical_text()} already held by row "
            f"{existing_row!r}"
        )


class KindMismatch(StoreError):
    pass


@dataclass(slots=True)
class Page:
    page_id: int
    encoding: str
    declared_kind: "int | None" = None
    active: bool = True
    rewriting: bool = False
    epoch: int = 0
    replaced_by: "int | None" = None
    compacted: bool = False

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Page({self.page_id}, {self.encoding}, epoch={self.epoch}, "
            f"active={self.active}, rewriting={self.rewriting})"
        )


@dataclass(slots=True)
class Entry:
    row_id: str
    value: Value            # Value or, for a tombstone, an unused placeholder
    page_id: int
    commit_version: int
    epoch: int
    deleted: bool = False
    rewrite_id: "int | None" = None


@dataclass
class Stats:
    """Diagnostics; the numbers the read-amplification comparison reports."""
    view_builds: int = 0
    entries_examined: int = 0
    stale_versions_skipped: int = 0
    duplicate_copies_seen: int = 0
    physical_entries: int = 0
    decoded_bytes: int = 0
    cursor_scans: int = 0
    rows_returned: int = 0

    def as_dict(self) -> dict:
        return {
            "view_builds": self.view_builds,
            "entries_examined": self.entries_examined,
            "stale_versions_skipped": self.stale_versions_skipped,
            "duplicate_copies_seen": self.duplicate_copies_seen,
            "physical_entries": self.physical_entries,
            "decoded_bytes": self.decoded_bytes,
            "cursor_scans": self.cursor_scans,
            "rows_returned": self.rows_returned,
            "amplification": round(self.entries_examined / max(1, self.rows_returned), 3),
        }


class View:
    """An immutable snapshot of the logical index contents."""

    __slots__ = ("version", "entries", "by_row", "_ordered", "_ordered_keys")

    def __init__(self, version: int, entries: list[Entry]):
        self.version = version
        self.by_row = {e.row_id: e for e in entries}
        self.entries = entries
        ordered = sorted(
            entries,
            key=lambda e: (e.value.sort_key(), e.value.fingerprint(), e.row_id),
        )
        self._ordered = ordered
        self._ordered_keys = [
            (e.value.sort_key(), e.value.fingerprint(), e.row_id) for e in ordered
        ]

    @property
    def ordered(self) -> list[Entry]:
        return self._ordered

    def keys(self) -> list[tuple]:
        return self._ordered_keys

    def __len__(self) -> int:
        return len(self.entries)


def cursor_key(entry_or_tuple) -> tuple:
    if isinstance(entry_or_tuple, Entry):
        v = entry_or_tuple.value
        return (v.sort_key(), v.fingerprint(), entry_or_tuple.row_id)
    return entry_or_tuple


def encode_cursor(key: tuple) -> str:
    """Opaque cursor token: the logical key, base64 HTML-json, no page state."""
    sort_key, fp, row_id = key
    payload = {
        "sort": _jsonable(sort_key),
        "fp": _jsonable(fp),
        "row": row_id,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode()


def decode_cursor(token: str) -> tuple:
    raw = base64.urlsafe_b64decode(token.encode())
    payload = json.loads(raw)
    sort_key = _dejson(payload["sort"])
    fp = _dejson(payload["fp"])
    return (sort_key, fp, payload["row"])


def _jsonable(obj):
    if isinstance(obj, tuple):
        return {"t": [_jsonable(x) for x in obj]}
    if isinstance(obj, list):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, int):
        # keep arbitrarily large integers exact
        return {"i": str(obj)}
    return obj


def _dejson(obj):
    if isinstance(obj, dict):
        if "t" in obj:
            return tuple(_dejson(x) for x in obj["t"])
        if "i" in obj:
            return int(obj["i"])
        raise ValueError(f"bad cursor json {obj!r}")
    if isinstance(obj, list):
        return [_dejson(x) for x in obj]
    return obj


class IndexStore:
    """A logical index over a set of physical pages of differing encodings.

    The index has one declared value kind (the column type).  Every page,
    whatever its encoding, must hold values of that kind; the declared
    kind is how a legacy page's bare int64s are interpreted.  This is the
    only safe reading of an untyped legacy page.
    """

    def __init__(self, declared_kind: int):
        if declared_kind not in KIND_NAMES:
            raise ValueError(f"unknown declared kind {declared_kind}")
        self.declared_kind = declared_kind
        self.pages: dict[int, Page] = {}
        self._entries: list[Entry] = []
        self._next_page = 1
        self._version = 0
        self._physical_revision = 0
        self._next_rewrite = 1
        self._cache: "View | None" = None
        self._cache_key: tuple | None = None
        self.stats = Stats()

    # -- construction ------------------------------------------------------

    def add_page(self, encoding: str, *, active: bool = True) -> Page:
        if encoding not in ALL_ENCODINGS:
            raise ValueError(f"unknown encoding {encoding!r}")
        page = Page(self._next_page, encoding, self.declared_kind, active)
        self._next_page += 1
        self.pages[page.page_id] = page
        return page

    # -- writes ------------------------------------------------------------

    def _check_kind(self, value: Value) -> None:
        if value.kind != self.declared_kind:
            raise KindMismatch(
                f"value {value.canonical_text()} has kind {value.kind_name}, "
                f"index declares {KIND_NAMES[self.declared_kind]}"
            )

    def _pick_page(self, value: Value, page_id: "int | None", encoding: "str | None") -> Page:
        if page_id is not None:
            page = self.pages[page_id]
            if not page.active:
                raise StoreError(f"page {page_id} is retired")
            if page.rewriting:
                raise StoreError(
                    f"page {page_id} is mid-rewrite; writes must wait for commit/rollback"
                )
            try:
                encode(value, page.encoding)
            except EncodingError as exc:
                raise StoreError(
                    f"page {page_id} ({page.encoding}) cannot hold {value.canonical_text()}: {exc}"
                ) from exc
            return page
        candidates = [
            p for p in self.pages.values()
            if p.active and not p.rewriting
            and (encoding is None or p.encoding == encoding)
        ]
        for page in candidates:
            try:
                encode(value, page.encoding)
            except EncodingError:
                continue
            return page
        raise StoreError(
            f"no active page can hold {value.canonical_text()}; "
            "add a fixed-point/varint page"
        )

    def _visible(self) -> View:
        """Authoritative logical contents at the current version."""
        return self.view(self._version)

    def _find_conflict(self, value: Value, ignore_row: "str | None") -> Entry | None:
        fp = value.fingerprint()
        view = self._visible()
        for e in view.entries:
            if e.row_id == ignore_row:
                continue
            if e.value.fingerprint() == fp:
                return e
        return None

    def insert(self, row_id: str, value: Value, *, page_id=None, encoding=None) -> None:
        self._check_kind(value)
        view = self._visible()
        if row_id in view.by_row:
            raise StoreError(f"row {row_id!r} already exists")
        conflict = _find_conflict(view, value, ignore_row=None)
        if conflict is not None:
            raise UniqueConflict(conflict.row_id, value)
        page = self._pick_page(value, page_id, encoding)
        self._write(row_id, value, page)
        self._commit()

    def upsert(self, row_id: str, value: Value, *, page_id=None, encoding=None) -> bool:
        """insert-or-update.  Returns True iff the row already existed."""
        existed = row_id in self._visible().by_row
        if existed:
            self.update(row_id, value, page_id=page_id, encoding=encoding)
        else:
            self.insert(row_id, value, page_id=page_id, encoding=encoding)
        return existed

    def update(self, row_id: str, value: Value, *, page_id=None, encoding=None) -> None:
        """Change a row's value.  A no-op when the fingerprint is unchanged."""
        self._check_kind(value)
        view = self._visible()
        if row_id not in view.by_row:
            raise RowNotFound(row_id)
        current = view.by_row[row_id].value
        if current.fingerprint() == value.fingerprint():
            # Encoding-only migration is a physical operation, not an update.
            return
        conflict = _find_conflict(view, value, ignore_row=row_id)
        if conflict is not None:
            raise UniqueConflict(conflict.row_id, value)
        page = self._pick_page(value, page_id, encoding)
        self._write(row_id, value, page)
        self._commit()

    def delete(self, row_id: str) -> None:
        view = self._visible()
        if row_id not in view.by_row:
            raise RowNotFound(row_id)
        live = view.by_row[row_id]
        page = self.pages[live.page_id]
        self._entries.append(
            Entry(row_id, live.value, page.page_id, self._version + 1, page.epoch, deleted=True)
        )
        self._commit()

    def _write(self, row_id: str, value: Value, page: Page) -> None:
        self._entries.append(
            Entry(row_id, value, page.page_id, self._version + 1, page.epoch)
        )

    def _commit(self) -> None:
        self._version += 1
        self._invalidate()

    def _invalidate(self) -> None:
        self._cache = None
        self._cache_key = None

    # -- reads -------------------------------------------------------------

    @property
    def version(self) -> int:
        return self._version

    def view(self, snapshot: "int | None" = None) -> View:
        at = self._version if snapshot is None else snapshot
        if at > self._version:
            raise StoreError(f"snapshot {at} is ahead of current version {self._version}")
        key = (at, self._physical_revision, len(self._entries))
        if self._cache is not None and self._cache_key == key:
            return self._cache

        self.stats.view_builds += 1
        physical_bytes = 0
        best: dict[str, Entry] = {}
        best_rank: dict[str, tuple] = {}
        for e in self._entries:
            self.stats.entries_examined += 1
            if e.commit_version > at:
                self.stats.stale_versions_skipped += 1
                continue
            rank = (e.commit_version, e.epoch)
            prev = best_rank.get(e.row_id)
            if prev is not None and rank <= prev:
                self.stats.duplicate_copies_seen += 1
                continue
            best[e.row_id] = e
            best_rank[e.row_id] = rank
            physical_bytes += len(self._entry_bytes(e))
        live = [e for e in best.values() if not e.deleted]
        self.stats.decoded_bytes += physical_bytes
        self.stats.physical_entries = len(self._entries)
        self._cache = View(at, live)
        self._cache_key = key
        return self._cache

    def _entry_bytes(self, e: Entry) -> bytes:
        """Physical bytes of a live entry, as a page would store it."""
        encoding = self.pages[e.page_id].encoding
        return encode(e.value, encoding)

    def get(self, row_id: str, snapshot: "int | None" = None) -> "Value | None":
        e = self.view(snapshot).by_row.get(row_id)
        return None if e is None else e.value

    def scan(
        self,
        *,
        lower: "Value | None" = None,
        upper: "Value | None" = None,
        inclusive_lower: bool = True,
        inclusive_upper: bool = True,
        limit: int = 10,
        cursor: "str | None" = None,
        snapshot: "int | None" = None,
    ) -> tuple[list[tuple[str, Value]], "str | None"]:
        """Ordered range scan.  Returns (rows, next_cursor_or_None).

        ``lower``/``upper`` bound the *logical value*.  Rows with an equal
        value are all included together (their encoding and page do not
        affect the bound check), which is what makes a boundary row safe
        when the resume cursor crosses to a page of another encoding.
        """
        view = self.view(snapshot)
        keys = view.keys()
        self.stats.cursor_scans += 1

        after = decode_cursor(cursor) if cursor is not None else None

        # Positions: use bisect over the logical key list.  A cursor always
        # points at a key that *was* emitted, so resume strictly after it.
        lo = 0
        if lower is not None:
            lo = _bisect_lower_bound(keys, lower, inclusive_lower)
        if after is not None:
            pos = _bisect_after(keys, after)
            lo = max(lo, pos)
        hi = len(keys)
        if upper is not None:
            hi = _bisect_upper_bound(keys, upper, inclusive_upper)

        out: list[tuple[str, Value]] = []
        i = lo
        while i < hi and len(out) < limit:
            e = view.ordered[i]
            out.append((e.row_id, e.value))
            i += 1
        next_cursor = encode_cursor(keys[i - 1]) if i < hi and out else None
        self.stats.rows_returned += len(out)
        return out, next_cursor

    # -- physical rewrite / migration -------------------------------------

    def rewrite_page(self, page_id: int, new_encoding: str, *, commit: bool = True) -> "Rewrite":
        """Copy a page into another encoding (copy-on-write, dual write).

        Phase 1 (this call): write a *physical copy* of every live entry into
        the new page at the same commit version and epoch+1.  The old page
        stays active, so both are visible; readers pick the higher epoch
        (snapshot reads see exactly one logical row).

        Phase 2 (``Rewrite.commit``/``rollback``): activate the new page and
        retire the old one, or discard the copies and keep the old page.

        ``commit=False`` simulates a crash mid-rewrite: only ``rollback`` is
        then valid, and it must leave the logical contents untouched.  Writes
        to the page are blocked while the rewrite is pending, because a
        concurrent logical write would need dual writes to both pages.
        """
        old = self.pages[page_id]
        if not old.active:
            raise StoreError(f"page {page_id} is retired")
        if old.rewriting:
            raise StoreError(f"page {page_id} already has a pending rewrite")
        new = self.add_page(new_encoding, active=False)
        rewrite_id = self._next_rewrite
        self._next_rewrite += 1
        view = self._visible()
        copied = 0
        prev_entries: list[Entry] = []
        for e in view.entries:
            if e.page_id != page_id or e.deleted:
                continue
            # Validate representability before writing anything.
            encode(e.value, new_encoding)
            prev_entries.append(e)
        for e in prev_entries:
            self._entries.append(
                Entry(e.row_id, e.value, new.page_id, e.commit_version,
                      old.epoch + 1, rewrite_id=rewrite_id)
            )
            copied += 1
        old.rewriting = True
        new.rewriting = False
        old.replaced_by = new.page_id
        self._physical_revision += 1
        self._invalidate()
        return Rewrite(self, old, new, rewrite_id, copied, committed=commit)

    def _purge_page_entries(self, page_id: int) -> int:
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.page_id != page_id]
        self._physical_revision += 1
        self._invalidate()
        return before - len(self._entries)

    def _page_has_new_writes(self, page_id: int, since_version: int) -> bool:
        """Any logical (non-copy) write landed on the page after ``since``."""
        for e in self._entries:
            if e.page_id != page_id or e.rewrite_id is not None:
                continue
            if e.commit_version > since_version:
                return True
        return False

    def _compact_page(self, page_id: int) -> int:
        """Purge a retired page and keep only the latest version of each row.

        Removing tombstones that lived on the purged page would otherwise
        let older live versions (possibly on other pages) resurface.  After
        compaction an older snapshot may no longer be reconstructable; this
        is documented as the point of no return.
        """
        removed = [e for e in self._entries if e.page_id == page_id]
        rows = {e.row_id for e in removed}
        before = len(self._entries)
        latest: dict[str, int] = {}
        for e in self._entries:
            if e.row_id in rows:
                cv = e.commit_version
                if e.row_id not in latest or cv > latest[e.row_id]:
                    latest[e.row_id] = cv
        # Keep copies belonging to the retired page out of the survivor set:
        # the live copy now lives on the new page.
        kept: list[Entry] = []
        for e in self._entries:
            if e.page_id == page_id:
                continue
            if e.row_id in rows and e.commit_version < latest.get(e.row_id, 0):
                continue
            kept.append(e)
        self._entries = kept
        self._physical_revision += 1
        self._invalidate()
        return before - len(self._entries)


@dataclass
class Rewrite:
    store: IndexStore
    old: Page
    new: Page
    rewrite_id: int
    copied: int
    committed: bool = False
    finished: bool = False
    committed_version: int = 0
    compacted: bool = False

    @property
    def active(self) -> bool:
        return not self.finished

    def commit(self) -> None:
        if self.finished or not self.committed:
            raise StoreError("rewrite is not committable")
        self.store.pages[self.new.page_id].active = True
        self.old.active = False
        self.old.rewriting = False
        self.old.replaced_by = self.new.page_id
        # Record the version at commit.  A later rollback is only safe if no
        # logical write landed on the new page after this point; otherwise
        # discarding the new page would also discard those new writes.
        self.committed_version = self.store._version
        self.store._physical_revision += 1
        self.store._invalidate()
        self.finished = True

    def rollback(self) -> None:
        """Undo the rewrite; allowed after commit but not after compact.

        After commit the old page is still physically present (compaction has
        not run), so flipping the active page back recovers the pre-rewrite
        state exactly.  This is the safety window the design promises: a
        format bug found after cutover can be rolled back without restoring
        a backup.  It is refused once:
          * the rewrite was started with ``commit=False`` and never committed
            (nothing is wrong, but this object is not the committed protocol), or
          * logical writes landed on the new page after commit (rolling back
            would lose them), or
          * compaction already dropped the old page.
        """
        if self.compacted:
            raise StoreError("rewrite already compacted; rollback impossible")
        if self.finished and self.store._page_has_new_writes(
            self.new.page_id, self.committed_version
        ):
            raise StoreError(
                "new page received writes after commit; rollback would lose them"
            )
        self.store._purge_page_entries(self.new.page_id)
        del self.store.pages[self.new.page_id]
        self.old.active = True
        self.old.rewriting = False
        self.old.replaced_by = None
        self.store._physical_revision += 1
        self.store._invalidate()
        self.finished = True

    def compact(self) -> int:
        """Drop the old page's physical entries: the point of no return."""
        if not self.finished or self.old.active:
            raise StoreError("old page is still live; cannot compact")
        dropped = self.store._compact_page(self.old.page_id)
        self.old.compacted = True
        self.compacted = True
        return dropped


# -- key search helpers -------------------------------------------------------


def _find_conflict(view: View, value: Value, ignore_row: "str | None") -> "Entry | None":
    fp = value.fingerprint()
    for e in view.entries:
        if e.row_id == ignore_row:
            continue
        if e.value.fingerprint() == fp:
            return e
    return None


def _bisect_lower_bound(keys: list[tuple], value: Value, inclusive: bool) -> int:
    """First index included by a lower bound (rows >= value, or > value).

    Bounds are *value-wide*: every row sharing the bound value is inside
    (or all outside) together, so a boundary row can never be split by
    the cursor even when it lives on a page of another encoding.
    """
    target = (value.sort_key(), value.fingerprint())
    return _prefix_lower(keys, target) if inclusive else _prefix_upper(keys, target)


def _bisect_upper_bound(keys: list[tuple], value: Value, inclusive: bool) -> int:
    """One-past-the-last index included by an upper bound."""
    target = (value.sort_key(), value.fingerprint())
    return _prefix_upper(keys, target) if inclusive else _prefix_lower(keys, target)


def _prefix_lower(keys: list[tuple], target: tuple) -> int:
    """First index whose (sort_key, fingerprint) is >= target."""
    lo, hi = 0, len(keys)
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid][:2] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _prefix_upper(keys: list[tuple], target: tuple) -> int:
    """First index whose (sort_key, fingerprint) is strictly > target."""
    lo, hi = 0, len(keys)
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid][:2] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _find_conflict(view: View, value: Value, ignore_row: "str | None") -> "Entry | None":
    fp = value.fingerprint()
    for e in view.entries:
        if e.row_id == ignore_row:
            continue
        if e.value.fingerprint() == fp:
            return e
    return None


# Row keys are (sort_key, fingerprint, row_id).  A *value* bound covers every
# row that shares the value, so bisection on the first two components never
# splits an equal-value group across a page/encoding boundary.
def _bisect_lower_bound(keys: list[tuple], value: Value, inclusive: bool) -> int:
    """First index included by a lower bound (rows >= value, or > value)."""
    target = (value.sort_key(), value.fingerprint())
    return _prefix_lower(keys, target) if inclusive else _prefix_upper(keys, target)


def _bisect_upper_bound(keys: list[tuple], value: Value, inclusive: bool) -> int:
    """One-past-the-last index included by an upper bound."""
    target = (value.sort_key(), value.fingerprint())
    return _prefix_upper(keys, target) if inclusive else _prefix_lower(keys, target)


def _prefix_lower(keys: list[tuple], target: tuple) -> int:
    """First index whose (sort_key, fingerprint) is >= target."""
    lo, hi = 0, len(keys)
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid][:2] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _prefix_upper(keys: list[tuple], target: tuple) -> int:
    """First index whose (sort_key, fingerprint) is strictly > target."""
    lo, hi = 0, len(keys)
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid][:2] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _bisect_after(keys: list[tuple], cursor: tuple) -> int:
    lo, hi = 0, len(keys)
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] <= cursor:
            lo = mid + 1
        else:
            hi = mid
    return lo
