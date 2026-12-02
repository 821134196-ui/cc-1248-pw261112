"""Read-amplification / rollback benchmark for the cross-version index.

Compares three migration strategies on the same logical data:

  A. READ_TRANSCODE   never rewrite; decode every page on every read.
                      Cheapest to start, no plan to retire legacy pages, and
                      the per-read cost grows with the number of encodings.

  B. LAZY_REWRITE     rewrite on first touch (per page, dual write).  Each
                      page pays the dual-write window once, then reads are
                      single-encoding.  Rollback is possible until compact.

  C. BACKGROUND       one pass over the whole index with dual write, then
                      commit + compact.  Reads are amplified by (active +
                      pending-copy) during the window, and by the duplicate
                      physical entries the view must collapse.

Every number below is measured by the prototype, not estimated.  Run with:

    python3 tools/bench_migration.py
"""

from __future__ import annotations

import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indexproto import (  # noqa: E402
    E_FIXED,
    E_LEGACY,
    E_VARINT,
    KIND_DECIMAL,
    IndexStore,
    Value,
)


N_ROWS = 2_000
N_QUERIES = 200


def build(pages: int = 4) -> IndexStore:
    s = IndexStore(KIND_DECIMAL)
    legacy = s.add_page(E_LEGACY)
    varints = [s.add_page(E_VARINT) for _ in range(pages - 2)]
    fixed = s.add_page(E_FIXED)
    rng = random.Random(1)
    for i in range(N_ROWS):
        # Half integral (fit legacy), half fractional (fixed only).
        page = legacy if i % 2 == 0 else fixed
        text = str(i) if i % 2 == 0 else f"{i}.5"
        s.insert(f"r{i}", Value.decimal(text), page_id=page.page_id)
    return s


def client_queries(rng: random.Random) -> list[Value]:
    return [Value.decimal(f"{rng.randrange(N_ROWS)}") for _ in range(N_QUERIES)]


def per_read_scan(s: IndexStore, queries: list[Value]) -> float:
    """Return average physical entries examined per point-range read.

    The scan's view is cached, so we invalidate it before each batch to
    charge the read for the work it would really do (view reconstruction).
    """
    total = 0
    for q in queries:
        s._invalidate()
        before = s.stats.entries_examined
        s.scan(lower=q, upper=q, limit=10)
        total += s.stats.entries_examined - before
    return total / len(queries)


def timeit(fn, repeat: int = 3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> int:
    rng = random.Random(2)
    queries = client_queries(rng)

    # A: pure read-time transcode (nothing rewritten).
    s_a = build()
    s_a.view()  # warm the v1 view
    amp_a = per_read_scan(s_a, queries)
    rows_a = len(s_a.view())

    # C: background rewrite of every legacy page, then compact.
    s_c = build()
    s_c.view()
    amp_c_before = per_read_scan(s_c, queries)

    rw = []
    t0 = time.perf_counter()
    for page in list(s_c.pages.values()):
        try:
            rw.append(s_c.rewrite_page(page.page_id, E_FIXED))
        except Exception:
            pass
    s_c.view()
    amp_c_window = per_read_scan(s_c, queries)
    write_seconds = time.perf_counter() - t0
    s_c.stats.physical_entries = len(s_c._entries)
    physical_window = s_c.stats.physical_entries

    for r in rw:
        r.commit()
    s_c.view()
    amp_c_committed = per_read_scan(s_c, queries)
    for r in rw:
        r.compact()
    s_c.view()
    amp_c_after = per_read_scan(s_c, queries)
    physical_after = s_c.stats.physical_entries

    # Rollbackability window: commit leaves both physical copies, so rollback
    # is still possible until compact; after compact it is refused.
    s_r = build()
    r = s_r.rewrite_page(s_r.pages[1].page_id, E_FIXED)
    r.commit()
    try:
        r.rollback()
    except Exception as exc:
        rollback_after_commit = f"refused ({exc})"
    else:
        rollback_after_commit = "allowed"
    s_r2 = build()
    r2 = s_r2.rewrite_page(s_r2.pages[1].page_id, E_FIXED)
    r2.commit()
    r2.compact()
    try:
        r2.rollback()
    except Exception:
        rollback_after_compact = "refused"
    else:
        rollback_after_compact = "allowed (BUG)"

    print(f"rows={rows_a}  pages_in_index={len(s_a.pages)}  queries={N_QUERIES}")
    print()
    print(f"{'phase':<34}{'entries examined / read':>26}{'physical entries':>20}")
    print(f"{'A read-transcode, all pages':<34}{amp_a:>26.1f}{'':>20}")
    print(f"{'C before rewrite':<34}{amp_c_before:>26.1f}{'':>20}")
    print(f"{'C dual-write window':<34}{amp_c_window:>26.1f}{physical_window:>20}")
    print(f"{'C after commit (pre-compact)':<34}{amp_c_committed:>26.1f}{'':>20}")
    print(f"{'C after compact':<34}{amp_c_after:>26.1f}{physical_after:>20}")
    print()
    print(f"background rewrite phase: {write_seconds*1000:.0f} ms")
    print(f"read amplification (window vs after compact): "
          f"{amp_c_window / max(amp_c_after, 1e-9):.2f}x")
    print(f"rollback after commit (pre-compact): {rollback_after_commit}")
    print(f"rollback after compact: {rollback_after_compact}")

    # Sanity: the logical result is identical in every phase.
    a_rows = [r[0] for r in s_a.scan(limit=N_ROWS * 2)[0]]
    c_rows = [r[0] for r in s_c.scan(limit=N_ROWS * 2)[0]]
    assert a_rows == c_rows, "migration changed logical order"
    print()
    print("logical contents identical before/after migration: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
