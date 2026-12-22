"""A small, dependency-free column view over lists, records, CSV/JSON/JSONL files and optional dataframe libraries.

Optional libraries (pandas, polars, pyarrow) are never imported unless the caller already passed one of their objects
or explicitly asks for a format that needs them. Columns are materialised lazily and per column, so a wide table is
not converted in full when only a few columns are validated.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from veripattern.core.exceptions import OptionalDependencyError, UnsupportedInputError

_MISSING = object()


def _library(obj: Any) -> str:
    return type(obj).__module__.split(".")[0]


def get_path(record: Any, path: str) -> Any:
    """Resolve ``a.b.c`` in nested mappings/lists. A literal key containing dots wins. Absent paths -> ``None``."""
    if isinstance(record, Mapping) and path in record:
        return record[path]
    current: Any = record
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes)) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return None
    return current


_ADAPTERS: list[tuple[str, Callable[[Any], bool], Callable[[Any], Table]]] = []


def register_adapter(name: str, matches: Callable[[Any], bool], to_table: Callable[[Any], Table]) -> None:
    """Register a custom dataset adapter (e.g. DuckDB or a database cursor). ``to_table`` must return a :class:`Table`.

    Adapters are consulted by ``Table.from_any`` before the built-in conversions and are never loaded implicitly.
    """
    if any(n == name for n, _, _ in _ADAPTERS):
        raise ValueError(f"An adapter named {name!r} is already registered.")
    _ADAPTERS.append((name, matches, to_table))


class Table:
    """Ordered named columns of Python values. Duplicate column names are preserved and reported."""

    def __init__(self, names: list[str], loaders: list[Callable[[], list[Any]]], n_rows: int, *, origin: str = "table") -> None:
        self.names = names
        self._loaders = loaders
        self.n_rows = n_rows
        self.origin = origin
        self._cache: dict[int, list[Any]] = {}
        self._first: dict[str, int] = {}
        self.duplicates: list[str] = []
        for i, name in enumerate(names):
            if name in self._first:
                if name not in self.duplicates:
                    self.duplicates.append(name)
            else:
                self._first[name] = i

    # construction -----------------------------------------------------------------------------------------------
    @classmethod
    def from_columns(cls, columns: Mapping[str, Sequence[Any]], *, origin: str = "columns") -> Table:
        names = [str(k) for k in columns]
        lengths = {len(v) for v in columns.values()}
        if len(lengths) > 1:
            detail = ", ".join(f"{k}={len(v)}" for k, v in columns.items())
            raise UnsupportedInputError(f"Columns must have equal length, got: {detail}.")
        n = lengths.pop() if lengths else 0
        data = [list(v) for v in columns.values()]
        return cls(names, [lambda d=d: d for d in data], n, origin=origin)

    @classmethod
    def from_records(cls, records: Sequence[Mapping[str, Any]], *, paths: Iterable[str] | None = None, origin: str = "records") -> Table:
        records = list(records)
        names: list[str] = []
        seen: set[str] = set()
        for rec in records:
            for key in rec:
                skey = str(key)
                if skey not in seen:
                    seen.add(skey)
                    names.append(skey)
        extra = [p for p in (paths or []) if p not in seen and "." in p]
        resolvable = [p for p in extra if any(_has_path(r, p) for r in records)]
        all_names = names + resolvable

        def loader(name: str) -> Callable[[], list[Any]]:
            if name in seen:
                return lambda: [r.get(name) if isinstance(r, Mapping) else None for r in records]
            return lambda: [get_path(r, name) for r in records]

        return cls(all_names, [loader(n) for n in all_names], len(records), origin=origin)

    @classmethod
    def from_any(cls, data: Any, *, paths: Iterable[str] | None = None) -> Table:
        """Build a table from a dataframe, dict of columns, list of records or a single record."""
        if isinstance(data, Table):
            return data
        for _name, matches, to_table in _ADAPTERS:
            if matches(data):
                return to_table(data)
        lib = _library(data)
        if lib == "pandas":
            return cls._from_pandas(data)
        if lib == "polars":
            names = [str(c) for c in data.columns]
            return cls(names, [lambda i=i: data.to_series(i).to_list() for i in range(len(names))], data.height, origin="polars")
        if lib == "pyarrow" and hasattr(data, "column_names"):
            names = list(data.column_names)
            return cls(names, [lambda i=i: data.column(i).to_pylist() for i in range(len(names))], data.num_rows, origin="pyarrow")
        if isinstance(data, Mapping):
            if data and all(_is_columnar(v) for v in data.values()):
                return cls.from_columns({k: _as_list(v) for k, v in data.items()})
            return cls.from_records([data], paths=paths, origin="record")
        if isinstance(data, (list, tuple)) and data and all(isinstance(r, Mapping) for r in data):
            return cls.from_records(data, paths=paths)
        if isinstance(data, (list, tuple)) and not data:
            return cls([], [], 0, origin="empty")
        raise UnsupportedInputError(
            f"Cannot build a table from {type(data).__name__}. Use a DataFrame, a dict of columns, a list of dict records, "
            "or a file loaded with veripattern.quality.table.load_table()."
        )

    @classmethod
    def _from_pandas(cls, df: Any) -> Table:
        names = [str(c) for c in df.columns]
        return cls(names, [lambda i=i: df.iloc[:, i].tolist() for i in range(len(names))], len(df), origin="pandas")

    # access -----------------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return self.n_rows

    @property
    def columns(self) -> list[str]:
        return list(self._first)

    def has_column(self, name: str) -> bool:
        return name in self._first

    def column(self, name: str) -> list[Any]:
        idx = self._first.get(name)
        if idx is None:
            raise KeyError(f"Column {name!r} not found. Available columns: {self.columns}")
        return self._column_at(idx)

    def _column_at(self, idx: int) -> list[Any]:
        if idx not in self._cache:
            col = self._loaders[idx]()
            if len(col) != self.n_rows:
                raise UnsupportedInputError(f"Column {self.names[idx]!r} has {len(col)} values; expected {self.n_rows}.")
            self._cache[idx] = col
        return self._cache[idx]

    def release(self, name: str) -> None:
        """Drop a cached column to bound memory during column-by-column processing."""
        idx = self._first.get(name)
        if idx is not None:
            self._cache.pop(idx, None)

    def row(self, i: int, columns: Iterable[str] | None = None) -> dict[str, Any]:
        cols = list(columns) if columns is not None else self.columns
        return {c: self.column(c)[i] for c in cols}

    def iter_rows(self, columns: Iterable[str] | None = None) -> Iterator[dict[str, Any]]:
        cols = list(columns) if columns is not None else self.columns
        data = [self.column(c) for c in cols]
        for i in range(self.n_rows):
            yield {c: d[i] for c, d in zip(cols, data, strict=True)}

    def sample(self, n: int, seed: int = 0) -> Table:
        """Deterministic uniform sample of up to ``n`` rows (original order preserved)."""
        if n >= self.n_rows:
            return self
        import random

        picks = sorted(random.Random(seed).sample(range(self.n_rows), n))  # nosec B311
        names = list(self.names)
        cols = [[self._column_at(i)[p] for p in picks] for i in range(len(names))]
        return Table(names, [lambda c=c: c for c in cols], n, origin=self.origin + "(sample)")


def _has_path(record: Any, path: str) -> bool:
    if isinstance(record, Mapping) and path in record:
        return True
    current: Any = record
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes)) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return False
    return True


def _is_columnar(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return True
    lib = _library(value)
    return lib in {"numpy", "pandas", "polars", "pyarrow"} and hasattr(value, "__len__") and not isinstance(value, (str, bytes))


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if hasattr(value, "tolist"):
        return list(value.tolist())
    if hasattr(value, "to_list"):
        return list(value.to_list())
    if hasattr(value, "to_pylist"):
        return list(value.to_pylist())
    return list(value)


# file loading --------------------------------------------------------------------------------------------------------
_FORMATS = {".csv": "csv", ".tsv": "tsv", ".json": "json", ".jsonl": "jsonl", ".ndjson": "jsonl", ".parquet": "parquet", ".xlsx": "excel", ".xls": "excel", ".txt": "lines"}


def detect_format(path: str | os.PathLike[str]) -> str:
    suffix = Path(path).suffix.lower()
    if suffix not in _FORMATS:
        raise UnsupportedInputError(
            f"Cannot infer the file format from {Path(path).name!r}. Supported extensions: {', '.join(sorted(_FORMATS))}."
        )
    return _FORMATS[suffix]


def load_table(path: str | os.PathLike[str], *, fmt: str | None = None, empty_as_missing: bool = True, max_rows: int | None = None, encoding: str = "utf-8-sig") -> Table:
    """Load CSV/TSV/JSON/JSONL/TXT (core) or Parquet/Excel (optional) into a :class:`Table`.

    CSV cannot distinguish an empty field from an empty string; with ``empty_as_missing`` (default) empty fields are
    ``None``, matching pandas. Set it to False to keep them as empty strings.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    fmt = fmt or detect_format(p)
    if fmt in {"csv", "tsv"}:
        with open(p, newline="", encoding=encoding) as handle:
            reader = csv.reader(handle, delimiter="\t" if fmt == "tsv" else ",")
            header = next(reader, None)
            if header is None:
                return Table([], [], 0, origin=fmt)
            rows = []
            for i, row in enumerate(reader):
                if max_rows is not None and i >= max_rows:
                    break
                rows.append(row)
        width = len(header)
        cols: list[list[Any]] = [[] for _ in range(width)]
        for row in rows:
            for j in range(width):
                cell = row[j] if j < len(row) else None
                cols[j].append(None if (cell is None or (empty_as_missing and cell == "")) else cell)
        return Table(header, [lambda c=c: c for c in cols], len(rows), origin=fmt)
    if fmt == "jsonl":
        records = []
        with open(p, encoding=encoding) as handle:
            for lineno, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                if max_rows is not None and len(records) >= max_rows:
                    break
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise UnsupportedInputError(f"{p.name} line {lineno} is not valid JSON: {exc.msg}.") from exc
        return Table.from_records(_dict_records(records, p), origin="jsonl")
    if fmt == "json":
        try:
            with open(p, encoding=encoding) as handle:
                payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise UnsupportedInputError(f"{p.name} is not valid JSON (line {exc.lineno}): {exc.msg}.") from exc
        if isinstance(payload, dict):
            if payload and all(isinstance(v, list) for v in payload.values()):
                return Table.from_columns(payload, origin="json")
            payload = [payload]
        if not isinstance(payload, list):
            raise UnsupportedInputError(f"{p.name} must contain a JSON array of records or an object of columns.")
        return Table.from_records(_dict_records(payload[:max_rows] if max_rows else payload, p), origin="json")
    if fmt == "lines":
        with open(p, encoding=encoding) as handle:
            values = [line.rstrip("\r\n") for line in handle]
        if max_rows is not None:
            values = values[:max_rows]
        return Table.from_columns({"value": values}, origin="lines")
    if fmt == "parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise OptionalDependencyError("pyarrow", "parquet", "reading Parquet files") from exc
        return Table.from_any(pq.read_table(p))
    if fmt == "excel":
        try:
            import pandas as pd

            frame = pd.read_excel(p)
        except ImportError as exc:
            raise OptionalDependencyError("openpyxl", None, "reading Excel files") from exc
        return Table.from_any(frame)
    raise UnsupportedInputError(f"Unsupported file format {fmt!r}.")


def _dict_records(records: list[Any], path: Path) -> list[Mapping[str, Any]]:
    for i, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise UnsupportedInputError(f"{path.name} record {i} is a {type(rec).__name__}; expected a JSON object.")
    return records


def iter_csv_chunks(path: str | os.PathLike[str], chunk_size: int = 50_000, *, empty_as_missing: bool = True, encoding: str = "utf-8-sig") -> Iterator[Table]:
    """Yield CSV rows as bounded-size tables so large files can be processed with bounded memory."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    with open(path, newline="", encoding=encoding) as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            return
        buf: list[list[str]] = []
        for row in reader:
            buf.append(row)
            if len(buf) >= chunk_size:
                yield _csv_chunk(header, buf, empty_as_missing)
                buf = []
        if buf:
            yield _csv_chunk(header, buf, empty_as_missing)


def _csv_chunk(header: list[str], rows: list[list[str]], empty_as_missing: bool) -> Table:
    cols: list[list[Any]] = [[] for _ in header]
    for row in rows:
        for j in range(len(header)):
            cell = row[j] if j < len(row) else None
            cols[j].append(None if (cell is None or (empty_as_missing and cell == "")) else cell)
    return Table(list(header), [lambda c=c: c for c in cols], len(rows), origin="csv-chunk")
