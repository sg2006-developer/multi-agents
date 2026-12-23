"""Loading CSVs safely and inferring what kind of data each column holds."""

from __future__ import annotations

import io
import re
import warnings

import pandas as pd

from .schemas import ColumnKind, ColumnProfile, DatasetProfile

NULL_TOKENS = {"", "null", "none", "na", "n/a", "nan", "-", "?", "missing", "#n/a"}
_NUMERIC_JUNK = re.compile(r"[,$€£₹%\s]")


class DatasetError(ValueError):
    """Raised for uploads that cannot be analysed (empty, unparsable, too large)."""


def read_csv_bytes(raw: bytes, max_rows: int = 200_000) -> pd.DataFrame:
    if not raw or not raw.strip():
        raise DatasetError("The uploaded file is empty.")
    text = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    try:
        # sep=None lets pandas sniff the delimiter (comma, semicolon, tab ...).
        df = pd.read_csv(
            io.StringIO(text),
            sep=None,
            engine="python",
            skipinitialspace=True,
            dtype=str,
            keep_default_na=False,
            nrows=max_rows + 1,
        )
    except Exception as exc:  # pandas raises many different parser errors
        raise DatasetError(f"Could not parse CSV: {exc}") from exc
    if len(df) > max_rows:
        raise DatasetError(f"Dataset has more than {max_rows} rows; upload a sample instead.")
    if df.shape[1] < 1 or len(df) < 2:
        raise DatasetError("Need at least one column and two data rows.")
    df.columns = [str(c).strip() or f"column_{i}" for i, c in enumerate(df.columns)]
    return df


def to_numeric(series: pd.Series) -> pd.Series:
    """Parse numbers written like '$1,200' or '45%'. Unparsable values become NaN."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = series.astype(str).str.strip().str.replace(_NUMERIC_JUNK, "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def to_datetime(series: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce", format="mixed")


def null_mask(series: pd.Series) -> pd.Series:
    if is_texty(series):
        return series.isna() | series.astype(str).str.strip().str.lower().isin(NULL_TOKENS)
    return series.isna()


def infer_kind(series: pd.Series, threshold: float = 0.9) -> ColumnKind:
    values = series[~null_mask(series)]
    if values.empty:
        return ColumnKind.text
    if pd.api.types.is_bool_dtype(series):
        return ColumnKind.boolean
    if pd.api.types.is_datetime64_any_dtype(series):
        return ColumnKind.datetime
    lowered = values.astype(str).str.strip().str.lower()
    if lowered.isin({"true", "false", "yes", "no"}).all() and lowered.nunique() <= 2:
        return ColumnKind.boolean

    numeric = to_numeric(values)
    if numeric.notna().mean() >= threshold:
        is_int = (numeric.dropna() % 1 == 0).all()
        name = str(series.name or "").lower()
        if is_int and numeric.nunique() == len(values) and re.search(r"(^|_)(id|key)$", name):
            return ColumnKind.identifier
        return ColumnKind.numeric

    # Only attempt dates on strings that look date-ish to avoid "A1" being parsed as a date.
    looks_dated = lowered.str.contains(r"\d{1,4}[-/.]\d{1,2}|\d{4}", regex=True).mean()
    if looks_dated >= threshold and to_datetime(values).notna().mean() >= threshold:
        return ColumnKind.datetime

    unique = values.nunique()
    if unique == len(values) and len(values) > 20:
        avg_len = lowered.str.len().mean()
        return ColumnKind.text if avg_len > 30 else ColumnKind.identifier
    if unique <= max(20, int(0.5 * len(values))):
        return ColumnKind.categorical
    return ColumnKind.text


def profile_dataframe(df: pd.DataFrame) -> DatasetProfile:
    profiles = []
    for col in df.columns:
        series = df[col]
        missing = int(null_mask(series).sum())
        present = series[~null_mask(series)]
        profiles.append(
            ColumnProfile(
                name=col,
                kind=infer_kind(series),
                dtype=str(series.dtype),
                missing=missing,
                missing_pct=round(100 * missing / max(len(df), 1), 2),
                unique=int(present.nunique()),
                sample_values=[str(v)[:40] for v in present.drop_duplicates().head(5)],
            )
        )
    return DatasetProfile(
        rows=len(df),
        columns=df.shape[1],
        duplicate_rows=int(df.duplicated().sum()),
        column_profiles=profiles,
    )


def is_texty(series: pd.Series) -> bool:
    """True for object or string dtypes (pandas 3 reads text as the `str` dtype, not object)."""
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
