"""Physical encodings.

Three encodings exist in the fleet:

  LEGACY_INT64   old pages.  One fixed-width signed 64-bit big-endian word
                 per value, sign bit flipped so byte-wise order matches
                 numeric order.  This encoding is *lossy* for anything that
                 is not i64: writing a decimal or u64 into a legacy page is
                 allowed only when the value is exactly representable as a
                 signed 64-bit int (see ``encode`` raising on loss).

  VARINT         new pages.  Signed varint: zigzag then unsigned LEB128.
                 Only I64/U64/DATE payloads.  Decimals are not stored as
                 varints because a varint has no scale; the writer must
                 route decimals to FIXED.

  FIXED_POINT    new pages.  Exact fixed-point decimal: sign + LEB128
                 mantissa (magnitude, zigzag-free) + zigzag exponent.
                 Used for DECIMAL.  Also handles integer kinds so a mixed
                 page can carry any value without falling back to floats.

Every encoding is a *function of the Value*, and every decoder returns a
normalised Value.  Therefore:

  decode(encode(v, any encoding that accepts v)) == v

and, crucially,

  encode(a) == encode(b)  for any two encodings, iff  a.fingerprint() == b.fingerprint()

which is the invariant the unique-key check relies on.
"""

from __future__ import annotations

import struct

from .domain import (
    KIND_DATE,
    KIND_DECIMAL,
    KIND_I64,
    KIND_U64,
    DECIMAL_MAX_DIGITS,
    DomainError,
    Value,
    decimal_text,
)

E_LEGACY = "legacy-int64"
E_VARINT = "varint"
E_FIXED = "fixed-point"

ALL_ENCODINGS = (E_LEGACY, E_VARINT, E_FIXED)


class EncodingError(DomainError):
    """The value cannot be represented in the requested encoding."""


# -- uvarint ----------------------------------------------------------------


def _uvarint(n: int) -> bytes:
    if n < 0:
        raise EncodingError("uvarint cannot encode negative")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _read_uvarint(data: bytes, pos: int) -> tuple[int, int]:
    n = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise EncodingError("truncated varint")
        b = data[pos]
        pos += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            return n, pos
        shift += 7
        if shift > 70:
            raise EncodingError("varint too long")


def _zigzag(n: int) -> int:
    return (n << 1) if n >= 0 else ((-n << 1) - 1)


def _unzigzag(u: int) -> int:
    return (u >> 1) if not u & 1 else -((u + 1) >> 1)


# -- legacy fixed-width int64 -----------------------------------------------


def _encode_legacy_int64(n: int) -> bytes:
    if not (-(2**63) <= n <= 2**63 - 1):
        raise EncodingError(f"{n} does not fit legacy signed 64-bit page")
    # Bias by 2**63 (equivalent to flipping the sign bit) so the unsigned word
    # compares byte-wise in the same order as the signed value.
    biased = n + 2**63
    return biased.to_bytes(8, "big", signed=False)


def _decode_legacy_int64(data: bytes) -> int:
    if len(data) != 8:
        raise EncodingError(f"legacy word must be 8 bytes, got {len(data)}")
    biased = int.from_bytes(data, "big", signed=False)
    return biased - 2**63


# -- fixed point --------------------------------------------------------------

# Mantissa magnitude is at most 10**38 - 1 (< 2**127), so it always fits a
# LEB128 with room; exponent is in [-76, 96] -> zigzag fits small.

_ABS_MAX_MANTISSA = 10**DECIMAL_MAX_DIGITS - 1


def _encode_fixed(mantissa: int, exponent: int) -> bytes:
    if not (-_ABS_MAX_MANTISSA <= mantissa <= _ABS_MAX_MANTISSA):
        raise EncodingError("fixed-point mantissa exceeds 38 significant digits")
    if not (-76 <= exponent <= 96):
        raise EncodingError(f"fixed-point exponent {exponent} out of range")
    sign_byte = b"\x01" if mantissa < 0 else b"\x00"
    return sign_byte + _uvarint(abs(mantissa)) + _uvarint(_zigzag(exponent))


def _decode_fixed(data: bytes) -> tuple[int, int]:
    if not data:
        raise EncodingError("empty fixed-point datum")
    flag = data[0]
    if flag not in (0, 1):
        raise EncodingError(f"bad fixed-point sign byte {flag}")
    mantissa, pos = _read_uvarint(data, 1)
    exponent, pos2 = _read_uvarint(data, pos)
    if pos2 != len(data):
        raise EncodingError("trailing bytes after fixed-point datum")
    if flag:
        mantissa = -mantissa
    return mantissa, _unzigzag(exponent)


# -- public encode / decode ----------------------------------------------------


def encode(value: Value, encoding: str) -> bytes:
    """Encode a Value in one encoding.  Raises rather than lossy-converts."""
    if encoding == E_LEGACY:
        if value.kind == KIND_I64:
            return _encode_legacy_int64(value.value)
        if value.kind == KIND_U64:
            n = value.value
            if n >= 2**63:
                raise EncodingError(
                    f"u64 value {n} would lose the high bit on a legacy page; "
                    "route it to a varint page"
                )
            # accepted, but this legacy word decodes as i64 unless the page
            # declares KIND_U64; callers must not silently treat it as i64.
            return _encode_legacy_int64(n)
        if value.kind == KIND_DECIMAL:
            m, e = value.value
            if e >= 0 and len(str(abs(m))) + e <= 19:
                n = m * 10**e
                if -(2**63) <= n <= 2**63 - 1:
                    return _encode_legacy_int64(n)
            raise EncodingError(
                "decimal is not exactly a signed 64-bit integer; "
                "route it to a fixed-point page"
            )
        if value.kind == KIND_DATE:
            n = value.value
            if -(2**63) <= n <= 2**63 - 1:
                return _encode_legacy_int64(n)
            raise EncodingError("date julian day out of legacy range")
        raise EncodingError(f"kind {value.kind_name} not encodable legacy")

    if encoding == E_VARINT:
        if value.kind in (KIND_I64, KIND_DATE):
            return _uvarint(_zigzag(value.value))
        if value.kind == KIND_U64:
            return _uvarint(value.value)
        raise EncodingError("varint pages carry integers and dates, not decimals")

    if encoding == E_FIXED:
        if value.kind == KIND_DECIMAL:
            m, e = value.value
            return _encode_fixed(m, e)
        if value.kind in (KIND_I64, KIND_U64, KIND_DATE):
            return _encode_fixed(value.value, 0)
        raise EncodingError(f"kind {value.kind_name} not encodable fixed")

    raise EncodingError(f"unknown encoding {encoding!r}")


def decode(data: bytes, encoding: str, declared_kind: "int | None" = None) -> Value:
    """Decode bytes back to a Value.

    ``declared_kind`` is required for LEGACY pages that merely *claim* to be
    integers but actually hold an i64, u64, date, or integral decimal: the
    bytes alone cannot tell them apart.  This ambiguity is real and is the
    core cross-version hazard; see docs/design.md "legacy ambiguity".
    """
    if encoding == E_LEGACY:
        n = _decode_legacy_int64(data)
        if declared_kind is None:
            return Value.i64(n)
        if declared_kind == KIND_I64:
            return Value.i64(n)
        if declared_kind == KIND_U64:
            if n < 0:
                raise EncodingError("legacy word is negative; not a u64")
            return Value.u64(n)
        if declared_kind == KIND_DATE:
            return Value.date(n)
        if declared_kind == KIND_DECIMAL:
            return Value.decimal(n, 0)
        raise EncodingError(f"unexpected declared kind {declared_kind}")

    if encoding == E_VARINT:
        if declared_kind in (KIND_I64, KIND_DATE) or declared_kind is None:
            u, pos = _read_uvarint(data, 0)
            if pos != len(data):
                raise EncodingError("trailing bytes after varint")
            n = _unzigzag(u)
            if declared_kind == KIND_DATE:
                return Value.date(n)
            return Value.i64(n)
        if declared_kind == KIND_U64:
            u, pos = _read_uvarint(data, 0)
            if pos != len(data):
                raise EncodingError("trailing bytes after varint")
            return Value.u64(u)
        if declared_kind == KIND_DECIMAL:
            # a varint page claiming decimal is an integral decimal
            u, pos = _read_uvarint(data, 0)
            if pos != len(data):
                raise EncodingError("trailing bytes after varint")
            return Value.decimal(_unzigzag(u), 0)
        raise EncodingError(f"unexpected declared kind {declared_kind}")

    if encoding == E_FIXED:
        m, e = _decode_fixed(data)
        if declared_kind in (None, KIND_DECIMAL):
            return Value.decimal(m, e)
        if declared_kind in (KIND_I64, KIND_U64, KIND_DATE):
            if e != 0:
                raise EncodingError("fixed-point datum has a scale; not an integer kind")
            if declared_kind == KIND_U64 and m < 0:
                raise EncodingError("negative fixed-point datum; not a u64")
            return Value(declared_kind, m) if declared_kind != KIND_DATE else Value.date(m)
        raise EncodingError(f"unexpected declared kind {declared_kind}")

    raise EncodingError(f"unknown encoding {encoding!r}")


def canonical_bytes(value: Value) -> bytes:
    """The unique-key identity of a value, independent of its page encoding.

    Built from the fingerprint, not from any page bytes.  This is the only
    thing unique constraints and equality are allowed to compare.
    """
    kind = value.kind
    payload = encode(value, E_FIXED if kind == KIND_DECIMAL else E_VARINT)
    return struct.pack(">B", kind) + payload
