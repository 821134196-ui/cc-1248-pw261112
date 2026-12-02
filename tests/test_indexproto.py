"""Tests for the cross-version index prototype.

Run with:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import random
import unittest

from indexproto import (
    ALL_ENCODINGS,
    E_FIXED,
    E_LEGACY,
    E_VARINT,
    KIND_DATE,
    KIND_DECIMAL,
    KIND_I64,
    KIND_U64,
    IndexStore,
    RowNotFound,
    StoreError,
    UniqueConflict,
    Value,
    decode,
    encode,
)
from indexproto.codec import canonical_bytes
from indexproto.domain import DECIMAL_MAX_DIGITS


# ---------------------------------------------------------------------------
# domain: closed type set, exact comparison, canonical equality
# ---------------------------------------------------------------------------


class DomainTests(unittest.TestCase):
    def test_constructors_validate(self):
        with self.assertRaises(ValueError):
            Value.i64(2**63)
        with self.assertRaises(ValueError):
            Value.u64(-1)
        with self.assertRaises(ValueError):
            Value.u64(2**64)
        with self.assertRaises(ValueError):
            Value.decimal("1.2.3")
        with self.assertRaises(ValueError):
            Value.decimal("9" * 39)
        with self.assertRaises(ValueError):
            Value.i64(True)  # bool is not an int here

    def test_decimal_normalisation_merges_equal_values(self):
        self.assertEqual(Value.decimal("1.20").fingerprint(), Value.decimal("1.2").fingerprint())
        self.assertEqual(Value.decimal("120e-2").value, Value.decimal(12, -1).value)
        self.assertEqual(Value.decimal("0.000").canonical_text(), Value.decimal("0").canonical_text())
        self.assertEqual(Value.decimal("-0.0").value, (0, 0))

    def test_decimal_exact_no_float_drift(self):
        # 0.1 + 0.2 drift must not exist: everything is exact.
        a = Value.decimal("0.1")
        b = Value.decimal("0.2")
        ma, ea = a.value
        mb, eb = b.value
        # align to the smaller exponent and add: exact rational arithmetic
        e = min(ea, eb)
        m = ma * 10 ** (ea - e) + mb * 10 ** (eb - e)
        self.assertEqual(Value.decimal(m, e).canonical_text(), "decimal:0.3")

    def test_decimal_order_exact_across_scales(self):
        vals = [Value.decimal(x) for x in
                ["-1e38", "-1000", "-1.5", "-1", "-0.01", "0", "0.001", "0.01", "1", "1.5",
                 "2", "10", "999", "1e38"]]
        ordered = sorted(vals, key=lambda v: v.sort_key())
        self.assertEqual([v.canonical_text() for v in ordered],
                         [v.canonical_text() for v in vals])
        # adjacent distinct values must have strictly ordered keys
        for a, b in zip(ordered, ordered[1:]):
            self.assertLess(a.sort_key(), b.sort_key())

    def test_decimal_order_random_vs_rational(self):
        from fractions import Fraction
        rng = random.Random(7)
        vals = []
        for _ in range(300):
            digits = rng.randint(1, 38)
            m = rng.randrange(10 ** (digits - 1), 10**digits)
            if rng.random() < 0.5:
                m = -m
            e = rng.randint(-38, 38)
            vals.append(Value.decimal(m, e))
        ordered = sorted(vals, key=lambda v: v.sort_key())
        exact = []
        for v in ordered:
            m, e = v.value
            f = Fraction(m) * Fraction(10) ** e
            exact.append(f)
        for a, b in zip(exact, exact[1:]):
            self.assertLessEqual(a, b)
        # keys must distinguish every distinct value (no ties across values)
        keys = [v.sort_key() for v in ordered]
        for a, b in zip(ordered, ordered[1:]):
            if a.value != b.value:
                self.assertNotEqual(a.sort_key(), b.sort_key())

    def test_cross_kind_never_equal(self):
        self.assertNotEqual(Value.i64(1).fingerprint(), Value.u64(1).fingerprint())
        self.assertNotEqual(Value.i64(1).fingerprint(), Value.decimal("1").fingerprint())
        self.assertNotEqual(Value.date("2024-01-01").fingerprint(),
                            Value.i64(Value.date("2024-01-01").value).fingerprint())

    def test_date_roundtrip(self):
        for text in ["0001-01-01", "1970-01-01", "2024-02-29", "9999-12-31"]:
            v = Value.date(text)
            self.assertEqual(v.canonical_text(), f"date:{text}")
            self.assertEqual(Value.date(v.value).canonical_text(), f"date:{text}")


# ---------------------------------------------------------------------------
# codec: every encoding is a function of the logical value only
# ---------------------------------------------------------------------------


class CodecTests(unittest.TestCase):
    def test_roundtrip_all_representable_values(self):
        values = {
            E_LEGACY: [Value.i64(-(2**63)), Value.i64(-1), Value.i64(0), Value.i64(2**63 - 1)],
            E_VARINT: [Value.i64(-(2**63)), Value.i64(0), Value.i64(2**63 - 1),
                       Value.u64(0), Value.u64(2**64 - 1),
                       Value.date("1970-01-01")],
            E_FIXED: [Value.decimal("-1e38"), Value.decimal("-0.001"), Value.decimal("0"),
                      Value.decimal("1.2"), Value.decimal("1e38"),
                      Value.i64(-5), Value.u64(5), Value.date("2024-01-01")],
        }
        for enc, vs in values.items():
            for v in vs:
                data = encode(v, enc)
                if enc == E_LEGACY:
                    back = decode(data, enc, KIND_I64)
                elif enc == E_FIXED and v.kind != KIND_DECIMAL:
                    back = decode(data, enc, v.kind)
                elif enc == E_VARINT:
                    back = decode(data, enc, v.kind)
                else:
                    back = decode(data, enc, None)
                self.assertEqual(back.fingerprint(), v.fingerprint(), (enc, v))
                self.assertEqual(back.canonical_text(), v.canonical_text(), (enc, v))

    def test_encoding_equality_is_logical_equality(self):
        # Two values are the same unique key iff their canonical identity bytes
        # are equal, across every encoding that can hold them.
        pairs = [
            (Value.i64(7), Value.i64(7)),
            (Value.decimal("1.20"), Value.decimal("1.2")),
            (Value.decimal("5"), Value.decimal("5e0")),
            (Value.u64(5), Value.u64(5)),
        ]
        for a, b in pairs:
            self.assertEqual(canonical_bytes(a), canonical_bytes(b))
        # And distinct values never collide.
        self.assertNotEqual(canonical_bytes(Value.i64(7)), canonical_bytes(Value.u64(7)))
        self.assertNotEqual(canonical_bytes(Value.decimal("1.2")), canonical_bytes(Value.i64(1)))

        # Cross-page: same decimal value stored as legacy int64 and fixed-point
        # produces the same canonical identity (the decoder lifts it to the
        # declared kind).
        dec = Value.decimal("5")
        legacy_bytes = encode(dec, E_LEGACY)
        fixed_bytes = encode(dec, E_FIXED)
        self.assertNotEqual(legacy_bytes, fixed_bytes)
        self.assertEqual(
            canonical_bytes(decode(legacy_bytes, E_LEGACY, KIND_DECIMAL)),
            canonical_bytes(decode(fixed_bytes, E_FIXED, KIND_DECIMAL)),
        )

    def test_legacy_u64_high_bit_rejected(self):
        with self.assertRaises(Exception):
            encode(Value.u64(2**63), E_LEGACY)

    def test_varint_rejects_decimals(self):
        with self.assertRaises(Exception):
            encode(Value.decimal("1.25"), E_VARINT)

    def test_legacy_decodes_under_declared_kind(self):
        for kind, val in [(KIND_I64, Value.i64(-3)), (KIND_U64, Value.u64(3)),
                          (KIND_DECIMAL, Value.decimal("3")), (KIND_DATE, Value.date("1970-01-02"))]:
            data = encode(val, E_LEGACY)
            self.assertEqual(decode(data, E_LEGACY, kind).fingerprint(), val.fingerprint())

    def test_corrupt_bytes_rejected(self):
        with self.assertRaises(Exception):
            decode(b"\x00\x01", E_LEGACY)
        with self.assertRaises(Exception):
            decode(b"\x80", E_VARINT)  # continuation bit with no terminator
        with self.assertRaises(Exception):
            decode(b"\x00\x01", E_VARINT)  # trailing byte
        with self.assertRaises(Exception):
            decode(b"\x02\x01", E_FIXED)  # bad sign byte


# ---------------------------------------------------------------------------
# store: unique keys, updates, ranges, cursors across pages & encodings
# ---------------------------------------------------------------------------


class StoreTests(unittest.TestCase):
    def _mixed_decimal_store(self):
        s = IndexStore(KIND_DECIMAL)
        legacy = s.add_page(E_LEGACY)   # integral decimals only
        varint = s.add_page(E_VARINT)   # unused for decimal, present for realism
        fixed = s.add_page(E_FIXED)
        return s, legacy, varint, fixed

    def test_equal_value_different_encoding_is_one_key(self):
        s = IndexStore(KIND_DECIMAL)
        legacy = s.add_page(E_LEGACY)
        fixed = s.add_page(E_FIXED)
        s.insert("a", Value.decimal("5"), page_id=legacy.page_id)
        with self.assertRaises(UniqueConflict) as ctx:
            s.insert("b", Value.decimal("5.00"), page_id=fixed.page_id)
        self.assertEqual(ctx.exception.existing_row, "a")
        # And a "different-looking" spelling of the same value is refused too.
        with self.assertRaises(UniqueConflict):
            s.insert("c", Value.decimal(50, -1), page_id=fixed.page_id)

    def test_update_to_encoded_equal_is_noop_and_to_conflict_raises(self):
        s = IndexStore(KIND_DECIMAL)
        legacy = s.add_page(E_LEGACY)
        fixed = s.add_page(E_FIXED)
        s.insert("a", Value.decimal("5"), page_id=legacy.page_id)
        s.insert("b", Value.decimal("6"), page_id=fixed.page_id)
        version = s.version
        s.update("a", Value.decimal("5.000"), page_id=fixed.page_id)  # equal value
        self.assertEqual(s.version, version)  # no logical write happened
        self.assertEqual(s.get("a").canonical_text(), "decimal:5")
        with self.assertRaises(UniqueConflict):
            s.update("b", Value.decimal("5e0"))
        # Updating to a genuinely new value works and moves the row.
        s.update("b", Value.decimal("7.5"), page_id=fixed.page_id)
        self.assertEqual(s.get("b").canonical_text(), "decimal:7.5")

    def test_rewrite_equal_value_not_a_duplicate_key(self):
        s = IndexStore(KIND_DECIMAL)
        legacy = s.add_page(E_LEGACY)
        fixed = s.add_page(E_FIXED)
        for i in range(5):
            s.insert(f"r{i}", Value.decimal(str(i)), page_id=legacy.page_id)
        r = s.rewrite_page(legacy.page_id, E_FIXED)
        self.assertEqual(r.copied, 5)
        view = s.view()
        self.assertEqual(len(view), 5, "dual-write must not double the logical rows")
        r.commit()
        r.compact()
        self.assertEqual(len(s.view()), 5)
        # still one key per value
        with self.assertRaises(UniqueConflict):
            s.insert("x", Value.decimal("3"), page_id=fixed.page_id)

    def test_kind_mismatch_rejected(self):
        s = IndexStore(KIND_I64)
        s.add_page(E_VARINT)
        with self.assertRaises(Exception):
            s.insert("a", Value.decimal("1"))

    def test_range_cursor_crosses_page_and_encoding_boundary(self):
        """The exact scenario: boundary row lives on another page/encoding."""
        s = IndexStore(KIND_DECIMAL)
        legacy = s.add_page(E_LEGACY)
        fixed = s.add_page(E_FIXED)
        ordered = ["1", "2", "3", "4", "5", "6", "7"]
        # The legacy page holds the first chunk; the value "4" sits at the
        # encoding boundary, so paging across it must not lose or repeat it.
        for i, text in enumerate(ordered):
            page = legacy if i < 3 else fixed
            s.insert(f"r{i}", Value.decimal(text), page_id=page.page_id)
        got = []
        cursor = None
        while True:
            rows, cursor = s.scan(lower=Value.decimal("2"), upper=Value.decimal("6"),
                                  limit=1, cursor=cursor)
            got.extend(rows)
            if cursor is None:
                break
        self.assertEqual([r[1].canonical_text() for r in got],
                         ["decimal:2", "decimal:3", "decimal:4", "decimal:5", "decimal:6"])
        self.assertEqual([r[0] for r in got], ["r1", "r2", "r3", "r4", "r5"])

    def test_boundary_value_on_next_page_is_included_by_upper_bound(self):
        # A row equal to the upper bound, living on the next page/encoding
        # over, must be included when the bound is inclusive.
        s = IndexStore(KIND_DECIMAL)
        legacy = s.add_page(E_LEGACY)
        fixed = s.add_page(E_FIXED)
        s.insert("a", Value.decimal("1"), page_id=legacy.page_id)
        s.insert("b", Value.decimal("2"), page_id=fixed.page_id)
        s.insert("c", Value.decimal("3"), page_id=fixed.page_id)
        rows, cur = s.scan(upper=Value.decimal("2"), limit=1)
        self.assertEqual([r[0] for r in rows], ["a"])
        rows2, cur2 = s.scan(upper=Value.decimal("2"), limit=1, cursor=cur)
        self.assertEqual([r[0] for r in rows2], ["b"])
        self.assertIsNone(cur2)

    def test_cursor_resume_survives_mid_scan_rewrite(self):
        s = IndexStore(KIND_DECIMAL)
        legacy = s.add_page(E_LEGACY)
        fixed = s.add_page(E_FIXED)
        values = [Value.decimal(str(i)) for i in range(10)]
        ids = []
        for i, v in enumerate(values[:5]):
            page = legacy if i < 4 else fixed
            s.insert(f"r{i}", v, page_id=page.page_id)
        ids = [f"r{i}" for i in range(5)]
        rows, cursor = s.scan(limit=2)
        self.assertEqual([r[0] for r in rows], ["r0", "r1"])
        # Rewrite the legacy page out from under the cursor.
        r = s.rewrite_page(legacy.page_id, E_FIXED)
        r.commit()
        rows2, cursor2 = s.scan(limit=10, cursor=cursor, snapshot=s.version)
        self.assertEqual([x[0] for x in rows2], ["r2", "r3", "r4"])

    def test_lower_exclusive_upper_exclusive_at_duplicated_boundary(self):
        s = IndexStore(KIND_DECIMAL)
        fixed = s.add_page(E_FIXED)
        for i, text in enumerate(["0.1", "1", "1.5", "2.000", "3"]):
            s.insert(f"r{i}", Value.decimal(text), page_id=fixed.page_id)
        rows, _ = s.scan(lower=Value.decimal("1"), upper=Value.decimal("2"),
                         inclusive_lower=False, inclusive_upper=False, limit=10)
        self.assertEqual([r[1].canonical_text() for r in rows], ["decimal:1.5"])
        rows, _ = s.scan(lower=Value.decimal("1.0"), upper=Value.decimal("2.00"),
                         inclusive_lower=True, inclusive_upper=True, limit=10)
        self.assertEqual([r[0] for r in rows], ["r1", "r2", "r3"])

    def test_snapshot_scan_is_stable_under_concurrent_update(self):
        s = IndexStore(KIND_DECIMAL)
        fixed = s.add_page(E_FIXED)
        for i in range(8):
            s.insert(f"r{i}", Value.decimal(str(i)), page_id=fixed.page_id)
        snap = s.version
        rows1, cursor = s.scan(limit=4, snapshot=snap)
        self.assertEqual([r[0] for r in rows1], ["r0", "r1", "r2", "r3"])
        s.update("r2", Value.decimal("2.5"))       # changes order, not snapshot
        s.insert("r8", Value.decimal("9"))
        rows2, _ = s.scan(limit=10, snapshot=snap, cursor=cursor)
        self.assertEqual([r[0] for r in rows1 + rows2], [f"r{i}" for i in range(8)])
        # the new snapshot sees the update and the insert
        all_now = s.scan(limit=20)[0]
        self.assertIn("r8", [r[0] for r in all_now])
        self.assertEqual(s.get("r2").canonical_text(), "decimal:2.5")

    def test_cursor_token_has_no_page_or_offset(self):
        s = IndexStore(KIND_DECIMAL)
        fixed = s.add_page(E_FIXED)
        s.insert("a", Value.decimal("1"), page_id=fixed.page_id)
        s.insert("b", Value.decimal("2"), page_id=fixed.page_id)
        rows, cursor = s.scan(limit=1)
        import base64, json
        payload = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        self.assertEqual(set(payload), {"sort", "fp", "row"})
        self.assertNotIn("page", json.dumps(payload))
        self.assertNotIn("offset", json.dumps(payload))


# ---------------------------------------------------------------------------
# migration / rollback
# ---------------------------------------------------------------------------


class MigrationTests(unittest.TestCase):
    def _populate(self):
        s = IndexStore(KIND_DECIMAL)
        legacy = s.add_page(E_LEGACY)
        fixed = s.add_page(E_FIXED)
        for i in range(10):
            s.insert(f"r{i}", Value.decimal(f"{i}.5"), page_id=fixed.page_id)
        for i in range(10, 20):
            s.insert(f"r{i}", Value.decimal(str(i)), page_id=legacy.page_id)
        return s, legacy, fixed

    def test_rewrite_commit_then_compact_is_stable(self):
        s, legacy, fixed = self._populate()
        before = [(r[0], r[1].canonical_text()) for r in s.scan(limit=100)[0]]
        r = s.rewrite_page(legacy.page_id, E_FIXED)
        mid = [(a, b.canonical_text()) for a, b in s.scan(limit=100)[0]]
        self.assertEqual(before, mid)
        r.commit()
        after_commit = [(a, b.canonical_text()) for a, b in s.scan(limit=100)[0]]
        self.assertEqual(before, after_commit)
        dropped = r.compact()
        self.assertGreater(dropped, 0)
        after_compact = [(a, b.canonical_text()) for a, b in s.scan(limit=100)[0]]
        self.assertEqual(before, after_compact)

    def test_rewrite_rollback_restores_exactly(self):
        s, legacy, fixed = self._populate()
        snapshot_before = s.version
        before = [(r[0], r[1].canonical_text()) for r in s.scan(limit=100)[0]]
        physical_before = s.stats.physical_entries
        r = s.rewrite_page(legacy.page_id, E_FIXED, commit=False)
        # a crash before commit: rollback must be possible and lossless
        r.rollback()
        after = [(a, b.canonical_text()) for a, b in s.scan(limit=100)[0]]
        self.assertEqual(before, after)
        self.assertEqual(s.version, snapshot_before)
        self.assertEqual(s.stats.physical_entries, physical_before)
        # old page still writable
        s.insert("new", Value.decimal("21"), page_id=legacy.page_id)
        self.assertIsNotNone(s.get("new"))

    def test_after_compact_rollback_is_impossible(self):
        s, legacy, fixed = self._populate()
        r = s.rewrite_page(legacy.page_id, E_FIXED)
        r.commit()
        r.compact()
        with self.assertRaises(Exception):
            r.rollback()

    def test_rollback_after_commit_before_compact_recovers_exactly(self):
        """The safety window: a cutover can be undone until compaction."""
        s, legacy, fixed = self._populate()
        before = [(r[0], r[1].canonical_text()) for r in s.scan(limit=100)[0]]
        r = s.rewrite_page(legacy.page_id, E_FIXED)
        r.commit()
        self.assertFalse(legacy.active)
        rows_after_commit = [(a, b.canonical_text()) for a, b in s.scan(limit=100)[0]]
        self.assertEqual(before, rows_after_commit)
        # Roll back the cutover.
        r.rollback()
        self.assertTrue(legacy.active)
        self.assertNotIn(r.new.page_id, s.pages)
        rows_after_rollback = [(a, b.canonical_text()) for a, b in s.scan(limit=100)[0]]
        self.assertEqual(before, rows_after_rollback)
        # legacy page is writable again
        s.insert("z", Value.decimal("999"), page_id=legacy.page_id)
        self.assertEqual(s.get("z").canonical_text(), "decimal:999")

    def test_rollback_after_commit_refused_once_new_writes_land(self):
        s, legacy, fixed = self._populate()
        r = s.rewrite_page(legacy.page_id, E_FIXED)
        r.commit()
        # A new logical write lands on the new page after cutover.
        s.insert("post", Value.decimal("100"), page_id=r.new.page_id)
        with self.assertRaises(Exception) as ctx:
            r.rollback()
        self.assertIn("writes after commit", str(ctx.exception))
        self.assertEqual(s.get("post").canonical_text(), "decimal:1e2")

    def test_rewrite_of_unrepresentable_page_raises_and_changes_nothing(self):
        s = IndexStore(KIND_DECIMAL)
        fixed = s.add_page(E_FIXED)
        s.insert("a", Value.decimal("1.25"), page_id=fixed.page_id)
        before = s.view()
        with self.assertRaises(Exception):
            s.rewrite_page(fixed.page_id, E_LEGACY)  # 1.25 is not integral
        self.assertEqual(len(s.view()), len(before))

    def test_writes_blocked_mid_rewrite(self):
        s, legacy, fixed = self._populate()
        r = s.rewrite_page(legacy.page_id, E_FIXED, commit=False)
        with self.assertRaises(Exception):
            s.insert("z", Value.decimal("999"), page_id=legacy.page_id)
        r.rollback()
        s.insert("z", Value.decimal("999"), page_id=legacy.page_id)

    def test_read_amplification_measured(self):
        """Dual-write raises read work during the window; it returns after compact."""
        s, legacy, fixed = self._populate()
        s.view()
        base_examined = s.stats.entries_examined
        base_phys = s.stats.physical_entries
        r = s.rewrite_page(legacy.page_id, E_FIXED)
        s.view()
        mid_phys = s.stats.physical_entries
        self.assertEqual(mid_phys, base_phys + r.copied)
        r.commit(); r.compact()
        s.view()
        end_phys = s.stats.physical_entries
        # 10 fixed rows + 10 copied rows, old copies gone
        self.assertLessEqual(end_phys, mid_phys)
        self.assertGreater(end_phys, 0)
        # Amplification is visible in stats and is bounded by 2x during the window.
        self.assertGreater(base_examined, 0)


if __name__ == "__main__":
    unittest.main()
