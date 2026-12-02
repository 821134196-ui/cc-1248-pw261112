# Cross-version index prototype — design notes

This is a working prototype of one logical index over pages written by two
generations of a storage format:

* **old pages** — fixed-width signed 64-bit integers, one word per value;
* **new pages** — signed variable-length integers (varint) and exact
  fixed-point decimals.

The job is to query them together without the two classic bugs:

1. one logical value becoming two unique keys just because it was written
   with a different encoding, and
2. a range cursor losing (or repeating) the boundary row when it crosses
   from one page/encoding to another.

Run it:

```
python3 -m unittest discover -s tests -v     # 33 tests, incl. randomised model checks
python3 tools/bench_migration.py             # read-amplification + rollback report
```

## 1. The closed set of types and their comparison semantics

Only four value kinds exist. Anything else is rejected at the boundary, not
coerced.

| kind      | logical value                              | physical range            |
|-----------|--------------------------------------------|---------------------------|
| `i64`     | signed integer                             | −2⁶³ … 2⁶³−1               |
| `u64`     | unsigned integer                           | 0 … 2⁶⁴−1                 |
| `decimal` | exact decimal, 0…38 significant digits, scale in [−38, 38] | exact, no float |
| `date`    | proleptic Gregorian day, held as a Julian day number | int64 |

The contract:

* **Kinds never compare equal.** The total order across kinds is by
  `kind_rank` (`i64 < u64 < decimal < date`). This means an index can be
  total and stable even if a column is later widened, and an `i64 1` is never
  the same key as a `u64 1` or a `decimal 1`.
* **Within a kind, order is numeric and exact.** Decimals are normalised
  (trailing zeros stripped) and compared with an exact big-integer key
  `(sign, (leading_exponent + bias) * 10^38 + digits_left_padded_to_38)`.
  No float ever participates, so `0.1` and `10/100` cannot drift apart.
* **Equality is a canonical fingerprint**, not page bytes:
  `(kind, mantissa, exponent)` for decimals, `(kind, int)` otherwise.
  Two values are the same unique key iff their fingerprints match.

## 2. Encodings are functions of the logical value

`codec.py` defines three encodings and one rule:

```
encode(v, enc) is a pure function of v;  decode(encode(v, enc), enc, kind) == v
```

* `legacy-int64` — 8-byte big-endian `v + 2^63` (bias = sign-bit flip), so
  byte order matches numeric order. It can hold `i64` exactly, and can hold a
  `u64`/`date`/integral `decimal` only when the value is exactly a signed
  64-bit integer; otherwise `encode` **raises** instead of silently truncating.
* `varint` — zigzag + unsigned LEB128. Integers and dates only; decimals have
  no scale and are refused.
* `fixed-point` — sign byte + LEB128 mantissa magnitude + zigzag exponent.
  Exact for all four kinds, so it is the migration target.

The crucial invariant, asserted in `test_encoding_equality_is_logical_equality`:

```
encode(a) == encode(b) in the canonical identity   iff   a.fingerprint() == b.fingerprint()
```

The canonical identity (`canonical_bytes`) is built from the fingerprint,
never from the page bytes. Unique constraints and equality compare only it.

### Legacy ambiguity (the honest limitation)

A bare 8-byte legacy word does not say whether it is an `i64`, a `u64`, a
`date`, or an integral `decimal`. The page must carry a **declared kind**, and
the store's `IndexStore(declared_kind)` interprets every legacy page through
it. This is the same assumption any cross-version reader has to make: an
untyped legacy page is only readable against the column type it was written
for. `decode(..., declared_kind=...)` makes this explicit rather than hiding it.

## 3. One unique key across pages

`IndexStore.insert` / `update` compare `Value.fingerprint()`. Therefore:

* inserting `5.00` into a fixed-point page when `5` already exists on a
  legacy page raises `UniqueConflict` (`test_equal_value_different_encoding_is_one_key`);
* updating a row to an equal value (even a different spelling, even a
  different page) is a **no-op that does not bump the version** — an
  encoding-only migration is a physical operation, not a logical update;
* a rewrite that copies a page produces duplicate *physical* entries at the
  same commit version, and the view collapses them, so the logical key count
  does not double.

## 4. Cross-page ranges and cursors

Every row is keyed by

```
(value.sort_key(), value.fingerprint(), row_id)
```

The first two components are encoding-independent, so a single sorted list
spans all pages. Scans:

* **bound the logical value**, not a page. Lower/upper checks are value-wide:
  every row sharing the bound value is inside (or outside) together. That is
  what makes a boundary row safe when the resume crosses to another encoding.
* **resume strictly after the last emitted key.** The cursor is an opaque
  token containing only `{sort, fp, row}` — no page id, no offset
  (`test_cursor_token_has_no_page_or_offset`). So a background rewrite that
  moves rows between pages cannot invalidate it, and a scan that started on a
  legacy page continues correctly onto a varint/fixed page.
* **are snapshot reads.** Entries carry a commit version; a scan pins the
  version it started at. A concurrent update cannot make a multi-page scan
  miss or repeat a row (`test_snapshot_scan_is_stable_under_concurrent_update`).

The randomised model tests (`tests/test_model.py`) run 20 seeds × 300 random
ops (plus wide-decimal stress runs) comparing every scan, every range bound,
and every unique conflict against a trivial dict oracle that knows nothing
about pages.

## 5. Update / unique-conflict / cross-version scan, concretely

```python
s = IndexStore(KIND_DECIMAL)
legacy = s.add_page(E_LEGACY)      # integral values only
fixed  = s.add_page(E_FIXED)
s.insert("a", Value.decimal("5"), page_id=legacy.page_id)
s.insert("b", Value.decimal("1.25"), page_id=fixed.page_id)

s.insert("c", Value.decimal("5.00"), page_id=fixed.page_id)   # UniqueConflict
s.update("a", Value.decimal("5e0"))                            # no-op, same key

rows, cursor = s.scan(lower=Value.decimal("1"), limit=1)       # ("b", 1.25)
rows, cursor = s.scan(cursor=cursor, limit=1)                  # ("a", 5) across pages
```

## 6. Read-time transcode vs background rewrite

The two strategies, and what the prototype measures (`tools/bench_migration.py`,
2000 rows, cold view per read):

| phase                                   | entries examined / read | physical entries |
|-----------------------------------------|------------------------:|-----------------:|
| read-transcode, all pages               | 2000                    | —                |
| background rewrite, before              | 2000                    | 2000             |
| background rewrite, dual-write window   | **4000**                | 4000             |
| after commit, before compaction         | 4000                    | 4000             |
| after compaction                        | 2000                    | 2000             |

Reads in this prototype are a view rebuild over the physical entry log, so
"entries examined / read" is the honest cost of each strategy:

* **Read-time transcode** (no rewrite) always pays the full mixed-encoding
  cost. Every read walks every page, and there is no plan to retire old
  pages; the cost is permanent and grows with the number of encodings.
* **Background rewrite** pays **2× read amplification** during the
  dual-write window — both the old and new copies are physically present and
  the view must deduplicate them by `(commit_version, epoch)`. After
  compaction it returns to 1×. The window is bounded and one-time.
* The view dedupe is correct, not just cheap: duplicate copies never become
  duplicate logical rows (that is also what keeps the unique index unique).

**Recommendation.** Rewrite in the background, page by page, and keep
read-time transcode only as a fallback for pages a query touches before the
rewrite reaches them. If a workload is read-dominated and cannot tolerate the
2× window, the alternative is to rewrite in place during a quiet window and
accept that a mid-rewrite crash has no rollback (see below).

## 7. Rollback and its cost

A rewrite is copy-on-write with epochs:

1. **Start** — copy every live entry into a new page at the same commit
   version, `epoch + 1`. Both pages stay active; readers pick the higher
   epoch. Writes to the page are blocked while the copy is pending, because a
   concurrent logical write would require dual writes to both pages.
2. **Commit** — activate the new page, retire the old one. The old page's
   physical entries remain.
3. **Compact** — drop the old page's entries and keep only the latest version
   of each affected row. This is the **point of no return**.

What rollback can and cannot do:

| state                         | rollback | why |
|-------------------------------|----------|-----|
| copy in progress / crashed    | yes      | new page is inactive; run `rollback()` to discard the copies |
| committed, not compacted      | yes      | old page still physically present; flip active back |
| committed **and** compacted   | no       | old entries gone; restoring needs a backup |
| committed, then new writes    | no       | new page holds writes made after cutover; discarding it loses them |

The last row is a deliberate guard added after the benchmark caught a
documentation/implementation mismatch: `Rewrite.rollback()` refuses once a
non-copy write has landed on the new page since commit
(`test_rollback_after_commit_refused_once_new_writes_land`).

**Cost of keeping rollback open.** Between commit and compaction, both sets
of physical entries exist, so every read pays the 2× amplification shown
above, and storage is temporarily 2× for those pages. Compaction closes the
rollback window and returns both read cost and storage to 1×. The trade is
therefore: a longer delay before compaction buys a longer "undo cutover"
window at 2× cost; compact immediately to get 1× cost but give up undo.

## 8. What this prototype deliberately does not do

* It is in-memory, single-process; there is no WAL, no page-level checksums,
  and the "version" is a counter, not a durable transaction id.
* The view is a full rebuild with a cache keyed by `(version, revision,
  entry count)`. That makes the read-amplification numbers honest but is not
  how a production engine would page through a B-tree.
* The 38-digit decimal key uses Python big integers; in a language without
  them the key would be `(sign, exponent, 128-bit fraction)` from a
  dedicated decimal library.
* Compaction does not preserve old snapshots. A reader holding a snapshot
  from before compaction may no longer be reconstructable; this is the same
  point-of-no-return as rollback and should be enforced by holding off
  compaction until old snapshots expire.
