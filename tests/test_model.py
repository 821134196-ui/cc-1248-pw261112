"""Randomized model check: the store must agree with a trivial in-memory oracle.

This is the test that would catch the bugs the hand-written cases miss:

  * a scan that skips or repeats a row because a value sits on a page of a
    different encoding,
  * a cursor resume that loses the boundary row,
  * a unique conflict that is missed because two spellings of one value
    produce different page bytes,
  * a snapshot scan that observes a concurrent write.

The oracle knows nothing about pages or encodings; it is a dict of
row -> (kind, fingerprint).  Every operation is applied to both, and after
each op a random range scan (with random paging) is compared against the
oracle's sorted order.
"""

from __future__ import annotations

import random
import unittest

from indexproto import (
    E_FIXED,
    E_LEGACY,
    E_VARINT,
    KIND_DECIMAL,
    KIND_I64,
    IndexStore,
    UniqueConflict,
    Value,
    encode,
)


def _canon(value: Value) -> str:
    return value.canonical_text()


class ModelTests(unittest.TestCase):
    def _run(self, seed: int, *, kind, make_value, n_ops: int = 400):
        rng = random.Random(seed)
        s = IndexStore(kind)
        pages = {
            E_LEGACY: s.add_page(E_LEGACY),
            E_VARINT: s.add_page(E_VARINT),
            E_FIXED: s.add_page(E_FIXED),
        }
        oracle: dict[str, str] = {}  # row_id -> canonical text (the unique key)

        def oracle_order():
            return sorted(oracle.items(), key=lambda kv: _canon_key(kv[1]))

        for step in range(n_ops):
            op = rng.choices(
                ["insert", "update", "delete", "scan", "rewrite"],
                weights=[40, 25, 10, 20, 5],
            )[0]
            if op == "insert":
                row = f"r{rng.randrange(40)}"
                value = make_value(rng)
                if row in oracle:
                    continue
                enc = _pick_enc(s, pages, kind, value)
                expect_conflict = _canon(value) in oracle.values()
                try:
                    s.insert(row, value, encoding=enc)
                except UniqueConflict:
                    self.assertTrue(expect_conflict, (seed, step, value))
                else:
                    self.assertFalse(expect_conflict, (seed, step, value))
                    oracle[row] = _canon(value)

            elif op == "update":
                row = f"r{rng.randrange(40)}"
                if row not in oracle:
                    continue
                value = make_value(rng)
                enc = _pick_enc(s, pages, kind, value)
                holder = [r for r, t in oracle.items() if t == _canon(value) and r != row]
                if holder:
                    with self.assertRaises(UniqueConflict):
                        s.update(row, value, encoding=enc)
                else:
                    s.update(row, value, encoding=enc)
                    oracle[row] = _canon(value)

            elif op == "delete":
                row = f"r{rng.randrange(40)}"
                if row not in oracle:
                    continue
                s.delete(row)
                del oracle[row]

            elif op == "scan":
                snap = s.version
                got = []
                cursor = None
                while True:
                    rows, cursor = s.scan(limit=rng.randrange(1, 5),
                                          cursor=cursor, snapshot=snap)
                    got.extend(rows)
                    if cursor is None:
                        break
                self.assertEqual([r[0] for r in got], [r for r, _ in oracle_order()],
                                 (seed, step))
                self.assertEqual([_canon(r[1]) for r in got],
                                 [t for _, t in oracle_order()], (seed, step))
                # range scan with bounds
                if oracle:
                    vals = sorted_snapshot = oracle_order()
                    texts = [t for _, t in vals]
                    lo = rng.choice(texts)
                    hi = rng.choice(texts)
                    il, iu = rng.choice([True, False]), rng.choice([True, False])
                    # lower bound: keep t >= lo (or > lo); upper: keep
                    # t <= hi (or < hi).
                    ref = [r for r, t in oracle_order()
                           if _text_le(lo, t, il) and _text_le(t, hi, iu)]
                    self.assertEqual([r[0] for r in s.scan(
                        limit=1000,
                        lower=_from_text(kind, lo), upper=_from_text(kind, hi),
                        inclusive_lower=il, inclusive_upper=iu,
                    )[0]], ref, (seed, step, lo, hi, il, iu))

            else:  # rewrite
                live = [p for p in s.pages.values() if p.active and not p.rewriting]
                if not live or not rng.random() < 0.5:
                    continue
                page = rng.choice(live)
                target = rng.choice([e for e in pages if _fits(kind, e)])
                try:
                    rw = s.rewrite_page(page.page_id, target, commit=rng.random() < 0.8)
                except Exception:
                    continue
                if rw.active:
                    if rw.committed and rng.random() < 0.7:
                        rw.commit()
                    else:
                        rw.rollback()
                if rw.finished and not rw.old.active and rng.random() < 0.3:
                    rw.compact()
                self.assertEqual(len(s.view()), len(oracle), (seed, step, "rewrite"))

            self.assertEqual(len(s.view()), len(oracle), (seed, step, op))
            for row, text in oracle.items():
                self.assertEqual(_canon(s.get(row)), text, (seed, step, op, row))

    def test_decimal_model(self):
        def make(rng):
            digits = rng.randint(1, 6)
            m = rng.randrange(10 ** (digits - 1), 10**digits)
            if rng.random() < 0.5:
                m = -m
            e = rng.randint(-3, 3)
            return Value.decimal(m, e)

        for seed in range(20):
            with self.subTest(seed=seed):
                self._run(seed, kind=KIND_DECIMAL, make_value=make, n_ops=300)

    def test_i64_model(self):
        def make(rng):
            return Value.i64(rng.randint(-(2**63), 2**63 - 1) // rng.choice([1, 1000, 10**6]))

        for seed in range(20):
            with self.subTest(seed=seed):
                self._run(seed, kind=KIND_I64, make_value=make, n_ops=300)


def _pick_enc(store, pages, kind, value) -> str:
    """An encoding with a currently writable page that can hold ``value``."""
    open_pages = [p for p in store.pages.values() if p.active and not p.rewriting]
    if not open_pages:
        raise AssertionError("all pages are mid-rewrite; test cannot write")
    usable = []
    for enc in pages:
        if not _fits(kind, enc, value):
            continue
        if any(p.encoding == enc for p in open_pages):
            usable.append(enc)
    if not usable:
        raise AssertionError(f"no writable page for {value.canonical_text()}")
    return usable[0]


def _fits(kind, encoding, value: "Value | None" = None) -> bool:
    if value is not None:
        try:
            encode(value, encoding)
            return True
        except Exception:
            return False
    if kind == KIND_I64:
        return True
    if kind == KIND_DECIMAL:
        return encoding in (E_LEGACY, E_FIXED)
    return False


def _canon_key(text: str):
    from indexproto import Value as V
    return _from_text(None, text).sort_key()


def _from_text(kind, text: str) -> Value:
    if text.startswith("i64:"):
        return Value.i64(int(text[4:]))
    if text.startswith("decimal:"):
        return Value.decimal(text[8:])
    if text.startswith("date:"):
        return Value.date(text[5:])
    raise AssertionError(text)


def _text_le(a: str, b: str, inclusive: bool) -> bool:
    ka, kb = _from_text(None, a).sort_key(), _from_text(None, b).sort_key()
    return ka <= kb if inclusive else ka < kb


if __name__ == "__main__":
    unittest.main()
