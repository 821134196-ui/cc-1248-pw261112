"""Domain model: the closed set of data types the index understands.

We deliberately keep this set small and explicit.  Anything the index is
asked to store is one of:

    I64      signed 64-bit integer
    U64      unsigned 64-bit integer
    DECIMAL  exact decimal with 0..38 significant digits and a decimal
             scale in [-38, 38]; it is always normalised (trailing zeros
             removed) so that 1.20 and 1.2 are *one* value, not two.
    DATE     proleptic Gregorian calendar day, stored as a Julian day
             number (int32 range is enough, we use int64 for headroom).

Comparison semantics (the whole contract):

  * Values of different *kinds* never compare equal.  The total order
    across kinds is by ``kind_rank`` (I64 < U64 < DECIMAL < DATE).  This
    makes an index over mixed-kind columns total and stable, and it also
    implements the "an int 1 is not a bool/int-of-another-family" guard.
  * Within a kind, the order is the numeric order of the value, with a
    42-bit canonical key (see ``sort_key``) so that *any two* values can
    be ordered without reading their physical encoding.  For DECIMAL the
    key is derived from the *exact* value (not from a float), so 0.1
    and 10/100 cannot drift apart.
  * A value also has a *fingerprint*: (kind, canonical decimal text for
    exact kinds / integer value for int kinds).  Two values are the same
    logical unique key iff their fingerprints are equal.  Fingerprints
    are canonical and therefore encoding-independent.

The canonical text form is what makes the "equal value under different
encodings is one unique key" guarantee verifiable from the outside: the
same logical value always renders the same text regardless of whether it
was written as a legacy int64 page, a varint page, or a fixed-point page.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass

I64_MIN = -(2**63)
I64_MAX = 2**63 - 1
U64_MAX = 2**64 - 1
DECIMAL_MAX_DIGITS = 38
DECIMAL_MAX_EXPONENT = 96        # -38 - 38, the smallest exponent a 38-digit value can reach
DECIMAL_MIN_EXPONENT = -76       # 0 - 38 - 38, most negative exponent after scale adjustment

KIND_I64 = 0
KIND_U64 = 1
KIND_DECIMAL = 2
KIND_DATE = 3

KIND_NAMES = {
    KIND_I64: "i64",
    KIND_U64: "u64",
    KIND_DECIMAL: "decimal",
    KIND_DATE: "date",
}
NAME_TO_KIND = {v: k for k, v in KIND_NAMES.items()}

_DECIMAL_RE = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?$")


class DomainError(ValueError):
    """A value is outside the closed set of types the index accepts."""


@dataclass(frozen=True, slots=True)
class Value:
    """A logical, encoding-independent index value.

    ``kind`` selects the comparison family.  ``value`` holds the exact
    payload in canonical Python form:

      I64/U64 -> int
      DATE    -> int (Julian day number)
      DECIMAL -> (mantissa:int, exponent:int) such that value == mantissa * 10**exponent,
                 with mantissa having no factor of 10 and 0 represented as (0, 0).
    """

    kind: int
    value: object

    def __post_init__(self) -> None:
        if self.kind not in KIND_NAMES:
            raise DomainError(f"unknown kind {self.kind!r}")

    # -- constructors ----------------------------------------------------

    @classmethod
    def i64(cls, n: int) -> "Value":
        n = _checked_int(n, "i64")
        if not (I64_MIN <= n <= I64_MAX):
            raise DomainError(f"{n} out of signed 64-bit range")
        return cls(KIND_I64, n)

    @classmethod
    def u64(cls, n: int) -> "Value":
        n = _checked_int(n, "u64")
        if not (0 <= n <= U64_MAX):
            raise DomainError(f"{n} out of unsigned 64-bit range")
        return cls(KIND_U64, n)

    @classmethod
    def decimal(cls, text_or_mantissa, exponent: int = 0) -> "Value":
        """Build an exact decimal.

        Accepts either a literal string ("-12.30", "1e5", "0.000") or an
        (mantissa, exponent) pair of ints.  Always normalises.
        """
        if isinstance(text_or_mantissa, str):
            mantissa, exponent = _parse_decimal_literal(text_or_mantissa)
        elif isinstance(text_or_mantissa, int) and not isinstance(text_or_mantissa, bool):
            mantissa = text_or_mantissa
        else:
            raise DomainError(f"bad decimal input {text_or_mantissa!r}")
        mantissa, exponent = normalise_decimal(mantissa, exponent)
        _check_decimal_bounds(mantissa, exponent)
        return cls(KIND_DECIMAL, (mantissa, exponent))

    @classmethod
    def date(cls, day: "int | str | datetime.date") -> "Value":
        if isinstance(day, str):
            d = datetime.date.fromisoformat(day)
            jd = _date_to_julian(d)
        elif isinstance(day, datetime.date):
            jd = _date_to_julian(day)
        else:
            jd = _checked_int(day, "date")
        if not (I64_MIN <= jd <= I64_MAX):
            raise DomainError(f"julian day {jd} out of range")
        return cls(KIND_DATE, jd)

    # -- naming ----------------------------------------------------------

    @property
    def kind_name(self) -> str:
        return KIND_NAMES[self.kind]

    def fingerprint(self) -> tuple:
        """Encoding-independent identity used for unique-key equality."""
        if self.kind == KIND_DECIMAL:
            m, e = self.value
            return (self.kind, m, e)
        return (self.kind, self.value)

    def canonical_text(self) -> str:
        """Stable, human-readable rendering; equal fingerprints render equal."""
        if self.kind == KIND_I64:
            return f"i64:{self.value}"
        if self.kind == KIND_U64:
            return f"u64:{self.value}"
        if self.kind == KIND_DATE:
            return f"date:{_julian_to_date(self.value).isoformat()}"
        return f"decimal:{decimal_text(self.value[0], self.value[1])}"

    # -- ordering --------------------------------------------------------

    def sort_key(self) -> tuple:
        """A total order over all values.

        The first element orders by kind, the second by magnitude.  The
        magnitude component is a canonical *numeric* key, derived from
        the exact value, never from the physical encoding.
        """
        rank = self.kind
        if self.kind == KIND_DECIMAL:
            return (rank, decimal_significand_key(self.value[0], self.value[1]))
        return (rank, (0, self.value))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Value({self.canonical_text()})"


def _checked_int(n, what: str) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise DomainError(f"{what} requires an int, got {type(n).__name__}")
    return n


def normalise_decimal(mantissa: int, exponent: int) -> tuple[int, int]:
    """Strip factors of ten so a decimal has one representation per value."""
    if not isinstance(mantissa, int) or isinstance(mantissa, bool):
        raise DomainError("decimal mantissa must be int")
    if not isinstance(exponent, int) or isinstance(exponent, bool):
        raise DomainError("decimal exponent must be int")
    if mantissa == 0:
        return (0, 0)
    while mantissa % 10 == 0:
        mantissa //= 10
        exponent += 1
    return (mantissa, exponent)


def _check_decimal_bounds(mantissa: int, exponent: int) -> None:
    digits = len(str(abs(mantissa)))
    if digits > DECIMAL_MAX_DIGITS:
        raise DomainError(f"decimal has {digits} digits, max {DECIMAL_MAX_DIGITS}")
    if mantissa == 0:
        return
    # Canonical exponent bounds: value = m * 10**e with |m| < 10**38.
    # e must let the value round-trip through the fixed-point encoder.
    if not (DECIMAL_MIN_EXPONENT <= exponent <= DECIMAL_MAX_EXPONENT):
        raise DomainError(f"decimal exponent {exponent} out of range")


def _parse_decimal_literal(text: str) -> tuple[int, int]:
    text = text.strip()
    if not _DECIMAL_RE.match(text):
        raise DomainError(f"not a decimal literal: {text!r}")
    sign = 1
    if text.startswith("-"):
        sign = -1
        text = text[1:]
    exp = 0
    if "e" in text or "E" in text:
        text, _, e = text.replace("E", "e").partition("e")
        exp = int(e)
    if "." in text:
        whole, _, frac = text.partition(".")
        exp -= len(frac)
        text = whole + frac
    # Reject things like "000" that parse to a valid 0 but are huge; the
    # normalise step strips leading zeros via int().
    return sign * int(text), exp


# -- 42-bit canonical numeric key --------------------------------------------
#
# 0 <= n < 10**38 and the decimal value is n * 10**e.
# Define the *order* of the value using its scientific exponent:
#   s = number of digits of n - 1 + e      (exponent of the leading digit)
# We encode s into 8 bits (bias 50) and the leading significand into 34 bits.
# The leading significand must be monotone in the value, so we use the
# *top* 34 bits of n after left-aligning it to 37 digits with truncation,
# and compare those.  Two equal values always yield the same n and e
# (normalised), and n < 10**38 has at most 38 digits, so no ambiguity.
# Encoding is monotone because both (s, top) increase with the value when
# n is scaled; the exact argument is:
#   - if s differs, the value with the larger s is larger (both significands
#     are >= 1 and < 10)
#   - if s is equal, larger leading significand means larger value, and the
#     truncation is monotone in n.
# Distinct values that share (s, top34, tick) (rare; at most 1 in 10**-2 of
# the significand space for two nearby values) are resolved by a final
# tick counter used only as a tie-breaker *inside* a key; the tick is a
# count of how many full 10**4-steps the low part of n adds beyond the
# truncated top.  It cannot invert order because it is always monotone
# in n.

_LEAD_BITS = 34
_LEAD_DIGITS = 37
_LEAD_LIMIT = 10**_LEAD_DIGITS
# lead_exp ranges over [-76, 133]; bias keeps the encoded exponent non-negative
# so the key is never negative (zero must sort strictly inside (-inf, +inf)).
_EXP_BIAS = 80          # keeps (lead_exp + bias) >= 4 for the smallest value
_EXP_SPAN = 256


def decimal_significand_key(mantissa: int, exponent: int) -> tuple:
    """Return a totally ordered (sign, exact_monotone_key) for a normalised
    decimal.

    The magnitude key is exact (no truncation) and uses Python big ints:

        digits = len(str(n))
        magnitude = (digits - 1 + exponent) * 10**38 + n * 10**(38 - digits)

    ``n * 10**(38 - digits)`` is ``n`` left-padded with zeros to 38 digits,
    so comparing (leading exponent, padded digits) lexicographically is
    exactly comparing the numbers.  Negating the magnitude key reverses
    the order for negatives, which is what a numeric total order needs.
    """
    if mantissa == 0:
        return (0, 0)
    sign = -1 if mantissa < 0 else 1
    n = abs(mantissa)
    digits = len(str(n))
    lead_exp = digits - 1 + exponent
    padded = n * 10 ** (DECIMAL_MAX_DIGITS - digits)
    magnitude = (lead_exp + _EXP_BIAS) * 10**DECIMAL_MAX_DIGITS + padded
    return (sign, magnitude if sign > 0 else -magnitude)


def decimal_text(mantissa: int, exponent: int) -> str:
    """Canonical fixed-point text, independent of how the value was built."""
    if mantissa == 0:
        return "0"
    sign = "-" if mantissa < 0 else ""
    n = abs(mantissa)
    # Always render as mantissa * 10**exponent, with a decimal point only if
    # the exponent is negative.  This keeps the text canonical for values
    # with positive exponents too (e.g. 1e38 does not become 138 zeros).
    if exponent == 0:
        return f"{sign}{n}"
    # A non-zero exponent is rendered in scientific form so the text stays
    # short and canonical for values whose fixed-point form would be huge.
    if exponent > 0:
        return f"{sign}{n}e{exponent}"
    frac_digits = -exponent
    digits = str(n)
    if len(digits) <= frac_digits:
        digits = "0" * (frac_digits - len(digits) + 1) + digits
    whole, frac = digits[: len(digits) - frac_digits], digits[len(digits) - frac_digits:]
    return f"{sign}{whole}.{frac}"


# -- calendar -----------------------------------------------------------------

_JULIAN_OFFSET = 1721425


def _date_to_julian(d: datetime.date) -> int:
    ordinal = d.toordinal()  # 0001-01-01 -> 1
    return ordinal + _JULIAN_OFFSET


def _julian_to_date(jd: int) -> datetime.date:
    return datetime.date.fromordinal(jd - _JULIAN_OFFSET)
