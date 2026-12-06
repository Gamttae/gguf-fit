"""A small, dependency-free GGUF header reader.

Only the container header is read — magic, version, metadata key/values, and the
tensor info table (name, shape, type, offset).  Tensor weights are never loaded,
so a 400 GB file is inspected instantly.

Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field

from .presets import ModelSpec

__all__ = [
    "GGUF_MAGIC",
    "TENSOR_TYPES",
    "GGUFError",
    "GGUFInfo",
    "TensorInfo",
    "read_gguf",
]

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
_MAX_KV = 1_000_000
_MAX_TENSORS = 200_000
_MAX_DIMS = 8
_MAX_ARRAY_ENTRIES = 20_000_000
_MAX_STRING = 100_000_000
_MAX_CAPTURED_STRING = 65_536
_MAX_CAPTURED_ARRAY = 64

#: ggml tensor type id -> (name, values per block, bytes per block).
TENSOR_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    31: ("Q4_0_4_4", 32, 18),
    32: ("Q4_0_4_8", 32, 18),
    33: ("Q4_0_8_8", 32, 18),
}

#: Metadata value type ids from the GGUF spec.
_VALUE_SIZES: dict[int, int] = {
    0: 1,  # uint8
    1: 1,  # int8
    2: 2,  # uint16
    3: 2,  # int16
    4: 4,  # uint32
    5: 4,  # int32
    6: 4,  # float32
    7: 1,  # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}
_VALUE_FORMATS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_VALUE_NAMES: dict[int, str] = {
    0: "uint8",
    1: "int8",
    2: "uint16",
    3: "int16",
    4: "uint32",
    5: "int32",
    6: "float32",
    7: "bool",
    8: "string",
    9: "array",
    10: "uint64",
    11: "int64",
    12: "float64",
}
_TYPE_STRING = 8
_TYPE_ARRAY = 9


class GGUFError(ValueError):
    """Raised when a file is not a readable GGUF container."""


@dataclass(frozen=True)
class TensorInfo:
    """One entry of the tensor info table."""

    name: str
    dims: tuple[int, ...]
    type_id: int
    type_name: str
    offset: int

    @property
    def elements(self) -> int:
        count = 1
        for dim in self.dims:
            count *= dim
        return count

    @property
    def nbytes(self) -> int:
        block_elems, block_bytes = TENSOR_TYPES[self.type_id][1:]
        blocks = (self.elements + block_elems - 1) // block_elems
        return blocks * block_bytes


@dataclass
class GGUFInfo:
    """Parsed header of one GGUF file."""

    path: str
    version: int
    architecture: str
    kv_count: int
    metadata: dict[str, object] = field(default_factory=dict)
    arrays: dict[str, tuple[str, int]] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)
    alignment: int = DEFAULT_ALIGNMENT
    file_size: int = 0
    data_offset: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def tensor_count(self) -> int:
        return len(self.tensors)

    @property
    def param_count(self) -> int:
        return sum(tensor.elements for tensor in self.tensors)

    @property
    def weight_bytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.tensors)

    @property
    def bits_per_weight(self) -> float:
        params = self.param_count
        return self.weight_bytes * 8.0 / params if params else 0.0

    @property
    def name(self) -> str:
        raw = self.metadata.get("general.name")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        base = os.path.basename(self.path)
        return base[:-5] if base.lower().endswith(".gguf") else base

    def meta(self, suffix: str, default: object = None) -> object:
        """Look up ``<architecture>.<suffix>`` in the metadata."""
        return self.metadata.get(f"{self.architecture}.{suffix}", default)

    def meta_int(self, suffix: str, default: int | None = None) -> int | None:
        value = self.meta(suffix, default)
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        return default

    def meta_list(self, suffix: str) -> list[int] | None:
        value = self.meta(suffix)
        if isinstance(value, list):
            return [int(item) for item in value if isinstance(item, (int, float))]
        return None

    def tensor_type_mix(self) -> list[tuple[str, float]]:
        """Tensor types by weight-bytes share, largest first."""
        totals: dict[str, int] = {}
        for tensor in self.tensors:
            totals[tensor.type_name] = totals.get(tensor.type_name, 0) + tensor.nbytes
        overall = sum(totals.values()) or 1
        return sorted(
            ((name, size / overall) for name, size in totals.items()),
            key=lambda item: item[1],
            reverse=True,
        )

    def identify_quant(self) -> str | None:
        """Name the quantization from the tensor type mix, or ``None``.

        llama.cpp's quantizer leaves a recipe of types behind (a Q4_K_M file is
        mostly Q4_K with Q6_K on the embedding/output and some tensors), which is
        enough to tell the common types apart.  imatrix quants (IQ*) are not
        classified here.
        """
        shares = {name: share for name, share in self.tensor_type_mix() if share >= 0.05}
        types = set(shares)
        if not types:
            return None
        if types <= {"F16", "F32", "BF16"}:
            return "F16"
        if types <= {"Q8_0", "F32"}:
            return "Q8_0"
        k_types = {"Q2_K", "Q3_K", "Q4_K", "Q5_K"}
        if "Q4_0" in types and not (k_types & types):
            return "Q4_0"
        if "Q4_K" in types:
            return "Q4_K_M" if "Q6_K" in types else "Q4_K_S"
        if "Q5_K" in types:
            return "Q5_K_M" if "Q6_K" in types else "Q5_K_S"
        if "Q3_K" in types:
            return "Q3_K_M" if "Q6_K" in types else "Q3_K_S"
        if "Q2_K" in types:
            return "Q2_K"
        if types == {"Q6_K"}:
            return "Q6_K"
        return None

    def vocab_size(self) -> int | None:
        value = self.meta_int("vocab_size")
        if value:
            return value
        for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"):
            if key in self.arrays:
                return self.arrays[key][1]
        return None

    def head_count_kv(self) -> int | None:
        value = self.meta_int("attention.head_count_kv")
        if value is not None:
            return value
        values = self.meta_list("attention.head_count_kv")
        if values:
            return max(values)
        return None

    def sliding_window(self) -> tuple[int | None, int | None]:
        window = self.meta_int("attention.sliding_window")
        pattern = self.meta_int("attention.sliding_window_pattern")
        return window, pattern

    def to_spec(self) -> ModelSpec:
        """Build a :class:`ModelSpec` from the header metadata and tensors."""
        layers = self.meta_int("block_count")
        heads = self.meta_int("attention.head_count")
        kv_heads = self.head_count_kv()
        hidden = self.meta_int("embedding_length")
        head_dim = self.meta_int("attention.key_length")
        if heads is None:
            head_values = self.meta_list("attention.head_count")
            heads = max(head_values) if head_values else None
        if head_dim is None and heads and hidden:
            head_dim = hidden // heads
        if kv_heads is None:
            # Older files predate grouped-query attention; every head had its own K/V.
            kv_heads = heads
        missing = [
            name
            for name, value in (
                ("block_count", layers),
                ("attention.head_count", heads),
                ("embedding_length", hidden),
            )
            if not value
        ]
        if missing or head_dim is None:
            raise GGUFError(
                "header is missing architecture metadata: "
                + ", ".join(f"{self.architecture}.{name}" for name in missing)
            )
        window, pattern = self.sliding_window()
        vocab = self.vocab_size() or 0
        return ModelSpec(
            name=self.name,
            params=float(self.param_count),
            layers=int(layers),
            heads=int(heads),
            kv_heads=int(kv_heads),
            head_dim=int(head_dim),
            hidden=int(hidden),
            intermediate=self.meta_int("feed_forward_length") or 0,
            vocab=int(vocab),
            context_length=self.meta_int("context_length") or 0,
            tie_embeddings=False,
            sliding_window=window,
            sliding_window_pattern=pattern,
            source="gguf",
        )


class _Cursor:
    """Position-tracking reader over a binary file object."""

    def __init__(self, handle) -> None:
        self.handle = handle
        self.pos = 0

    def read(self, size: int) -> bytes:
        if size < 0:
            raise GGUFError("negative read size")
        data = self.handle.read(size)
        if len(data) != size:
            raise GGUFError(f"unexpected end of file at byte {self.pos}")
        self.pos += size
        return data

    def skip(self, size: int) -> None:
        if size < 0:
            raise GGUFError("negative skip")
        self.handle.seek(size, os.SEEK_CUR)
        self.pos += size

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(size))[0]

    def u32(self) -> int:
        return int(self.unpack("<I"))

    def u64(self) -> int:
        return int(self.unpack("<Q"))

    def read_string(self) -> str:
        size = self.u64()
        if size > _MAX_STRING:
            raise GGUFError(f"implausible string length {size} at byte {self.pos}")
        return self.read(int(size)).decode("utf-8", "replace")


class _SkippedArray:
    """Marker for an array whose payload was skipped: item type and count."""

    __slots__ = ("count", "item_type")

    def __init__(self, item_type: str, count: int) -> None:
        self.item_type = item_type
        self.count = count

    def __iter__(self):
        return iter((self.item_type, self.count))

    def __repr__(self) -> str:
        return f"_SkippedArray({self.item_type!r}, {self.count})"


def _read_value(cursor: _Cursor, vtype: int):
    """Read one metadata value; arrays are skipped and returned as a marker."""
    if vtype == _TYPE_STRING:
        return cursor.read_string()
    if vtype == _TYPE_ARRAY:
        item_type = cursor.u32()
        count = cursor.u64()
        if count > _MAX_ARRAY_ENTRIES:
            raise GGUFError(f"implausible array length {count} at byte {cursor.pos}")
        if count <= _MAX_CAPTURED_ARRAY and item_type in _VALUE_FORMATS:
            return [cursor.unpack(_VALUE_FORMATS[item_type]) for _ in range(int(count))]
        if count <= _MAX_CAPTURED_ARRAY and item_type == _TYPE_STRING:
            return [cursor.read_string() for _ in range(int(count))]
        if item_type == _TYPE_STRING:
            for _ in range(count):
                cursor.skip(cursor.u64())
        elif item_type in _VALUE_SIZES:
            cursor.skip(int(count) * _VALUE_SIZES[item_type])
        elif item_type == _TYPE_ARRAY:
            raise GGUFError("nested arrays in metadata are not supported")
        else:
            name = _VALUE_NAMES.get(item_type, f"type {item_type}")
            raise GGUFError(f"unknown metadata array item type ({name})")
        return _SkippedArray(_VALUE_NAMES.get(item_type, str(item_type)), int(count))
    fmt = _VALUE_FORMATS.get(vtype)
    if fmt is None:
        name = _VALUE_NAMES.get(vtype, f"type {vtype}")
        raise GGUFError(f"unknown metadata value type ({name})")
    value = cursor.unpack(fmt)
    return value


def _align(value: int, alignment: int) -> int:
    if alignment <= 0:
        return value
    return (value + alignment - 1) // alignment * alignment


def read_gguf(path: str) -> GGUFInfo:
    """Read the header of a local ``.gguf`` file.

    Raises :class:`GGUFError` with a human-readable reason when the file is not a
    supported GGUF container.
    """
    try:
        file_size = os.path.getsize(path)
    except OSError as exc:
        raise GGUFError(f"cannot stat {path}: {exc.strerror or exc}") from exc
    try:
        handle = open(path, "rb")
    except OSError as exc:
        raise GGUFError(f"cannot open {path}: {exc.strerror or exc}") from exc
    with handle:
        cursor = _Cursor(handle)
        magic = cursor.read(4)
        if magic != GGUF_MAGIC:
            raise GGUFError(f"not a GGUF file: bad magic {magic!r} in {path}")
        version = cursor.u32()
        if version not in (2, 3):
            raise GGUFError(f"unsupported GGUF version {version} (this tool reads version 2 and 3)")
        tensor_count = cursor.u64()
        kv_count = cursor.u64()
        if tensor_count > _MAX_TENSORS:
            raise GGUFError(f"implausible tensor count {tensor_count}")
        if kv_count > _MAX_KV:
            raise GGUFError(f"implausible metadata entry count {kv_count}")

        metadata: dict[str, object] = {}
        arrays: dict[str, tuple[str, int]] = {}
        for _ in range(int(kv_count)):
            key = cursor.read_string()
            vtype = cursor.u32()
            value = _read_value(cursor, vtype)
            if isinstance(value, _SkippedArray):
                arrays[key] = (value.item_type, value.count)
            elif isinstance(value, str):
                metadata[key] = value[:_MAX_CAPTURED_STRING]
            else:
                metadata[key] = value

        tensors: list[TensorInfo] = []
        for _ in range(int(tensor_count)):
            name = cursor.read_string()
            n_dims = cursor.u32()
            if not 1 <= n_dims <= _MAX_DIMS:
                raise GGUFError(f"tensor {name!r} has {n_dims} dimensions")
            dims = tuple(int(cursor.u64()) for _ in range(n_dims))
            for dim in dims:
                if dim > 2**40:
                    raise GGUFError(f"tensor {name!r} has an implausible dimension {dim}")
            type_id = cursor.u32()
            offset = cursor.u64()
            entry = TENSOR_TYPES.get(type_id)
            if entry is None:
                raise GGUFError(
                    f"tensor {name!r} uses GGML type id {type_id}, which this tool "
                    "does not know yet"
                )
            tensors.append(TensorInfo(name, dims, type_id, entry[0], int(offset)))

        arch = metadata.get("general.architecture")
        alignment_value = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
        alignment = int(alignment_value) if isinstance(alignment_value, int) else DEFAULT_ALIGNMENT
        if not 0 < alignment <= 1 << 20:
            alignment = DEFAULT_ALIGNMENT
        data_offset = _align(cursor.pos, alignment)

    info = GGUFInfo(
        path=path,
        version=version,
        architecture=str(arch or ""),
        kv_count=int(kv_count),
        metadata=metadata,
        arrays=arrays,
        tensors=tensors,
        alignment=alignment,
        file_size=file_size,
        data_offset=data_offset,
    )
    if not arch:
        info.warnings.append("no general.architecture key; architecture metadata unavailable")
    expected = max(
        (tensor.offset + tensor.nbytes for tensor in tensors),
        default=0,
    )
    if expected and data_offset + expected > file_size:
        info.warnings.append(
            f"tensor table needs {data_offset + expected} bytes but the file has {file_size}; "
            "the download may be truncated or split"
        )
    return info
