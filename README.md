# Cross-version index prototype

One logical index over old fixed-width-int64 pages and new varint /
fixed-point-decimal pages, with a single comparison contract. No dependencies.

```bash
python3 -m unittest discover -s tests -v    # 33 tests incl. randomized model checks
python3 tools/bench_migration.py            # read amplification + rollback report
```

## Files

- `indexproto/domain.py` — the closed type set (`i64`, `u64`, `decimal`, `date`),
  exact decimal normalisation, and the encoding-independent total order.
- `indexproto/codec.py` — legacy-int64 / varint / fixed-point encoders and
  decoders. Encoding raises rather than truncates on loss.
- `indexproto/store.py` — pages, MVCC snapshot reads, cross-page ordered scans,
  opaque cursors, unique-conflict checks, copy-on-write rewrite with
  commit/compact/rollback.
- `tests/test_indexproto.py` — targeted tests for each guarantee.
- `tests/test_model.py` — randomized ops vs. a page-blind dict oracle.
- `tools/bench_migration.py` — measured read-amplification and rollback window.
- `docs/design.md` — the design and the transcode-vs-rewrite tradeoff.

## The guarantees, in one line each

- Equal logical values are one unique key **regardless of encoding**:
  equality is `(kind, canonical value)`, never page bytes. `5`, `5.00`, and
  `5e0` collide; a legacy int64 `5` collides with a fixed-point `5`.
- Range cursors are **logical keys** `(sort_key, fingerprint, row_id)` with no
  page id or offset, so crossing into another page/encoding cannot skip or
  repeat a boundary row.
- Scans are **snapshot reads**; a concurrent update cannot corrupt paging.
- Rewrites are **copy-on-write**: 2× read amplification until compaction, then
  1×. Rollback works until compaction (or until new writes land on the new
  page), after which it is the deliberate point of no return.

See `docs/design.md` for the comparison semantics, the legacy-page ambiguity
and why a declared kind is required, and the measured cost of each migration
strategy.
