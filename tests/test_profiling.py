import pytest

from multi_agents.profiling import DatasetError, profile_dataframe, read_csv_bytes, to_numeric
from multi_agents.schemas import ColumnKind


def test_reads_messy_csv_and_strips_headers(messy_df):
    assert list(messy_df.columns)[:3] == ["date", "units_sold", "revenue($)"]
    assert len(messy_df) == 7


def test_profile_infers_kinds_and_missing(messy_df):
    p = profile_dataframe(messy_df)
    kinds = {c.name: c.kind for c in p.column_profiles}
    assert kinds["date"] == ColumnKind.datetime
    assert kinds["units_sold"] == ColumnKind.numeric
    assert kinds["region"] == ColumnKind.categorical
    assert p.get("units_sold").missing == 1
    assert p.get("region").missing == 1
    assert p.duplicate_rows == 1


def test_semicolon_delimiter_is_sniffed():
    df = read_csv_bytes(b"a;b\n1;2\n3;4\n")
    assert list(df.columns) == ["a", "b"]


@pytest.mark.parametrize("raw", [b"", b"   \n", b"only_header\n"])
def test_rejects_empty_input(raw):
    with pytest.raises(DatasetError):
        read_csv_bytes(raw)


def test_rejects_too_many_rows():
    raw = b"x\n" + b"1\n" * 11
    with pytest.raises(DatasetError, match="more than 10 rows"):
        read_csv_bytes(raw, max_rows=10)


def test_to_numeric_handles_currency_and_percent():
    import pandas as pd

    out = to_numeric(pd.Series(["$1,200.50", "45%", "abc"]))
    assert out.iloc[0] == 1200.5 and out.iloc[1] == 45 and pd.isna(out.iloc[2])


def test_id_column_detected(sample_bytes):
    p = profile_dataframe(read_csv_bytes(sample_bytes("housing")))
    assert p.get("house_id").kind == ColumnKind.identifier
