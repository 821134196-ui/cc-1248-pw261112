"""Cross-version index prototype: legacy fixed-width + varint + fixed-point pages."""

from .domain import (
    KIND_DATE,
    KIND_DECIMAL,
    KIND_I64,
    KIND_U64,
    KIND_NAMES,
    DomainError,
    Value,
)
from .codec import ALL_ENCODINGS, E_FIXED, E_LEGACY, E_VARINT, EncodingError, decode, encode
from .store import (
    IndexStore,
    KindMismatch,
    RowNotFound,
    StoreError,
    UniqueConflict,
    encode_cursor,
)

__all__ = [
    "Value", "DomainError", "KIND_I64", "KIND_U64", "KIND_DECIMAL", "KIND_DATE",
    "KIND_NAMES", "ALL_ENCODINGS", "E_LEGACY", "E_VARINT", "E_FIXED",
    "EncodingError", "encode", "decode", "IndexStore", "StoreError",
    "UniqueConflict", "RowNotFound", "KindMismatch", "encode_cursor",
]
