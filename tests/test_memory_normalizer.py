from pathlib import Path

import pandas as pd
import pytest

from src.normalization import memory_normalizer as normalizer


def test_load_csv_returns_empty_only_for_missing_optional_source(tmp_path, monkeypatch):
    monkeypatch.setattr(normalizer, "INPUT_DIR", tmp_path)
    assert normalizer.load_csv("missing.csv").empty

    source = tmp_path / "pslist.csv"
    pd.DataFrame({"PID": [12]}).to_csv(source, index=False, encoding="utf-16")
    loaded = normalizer.load_csv("pslist.csv")
    assert loaded["PID"].tolist() == [12]


def test_malformed_existing_source_raises_instead_of_becoming_empty(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(normalizer, "INPUT_DIR", tmp_path)
    (tmp_path / "pslist.csv").write_text(
        'PID,PPID\n"unterminated', encoding="utf-16"
    )

    with pytest.raises(ValueError, match="refusing to silently omit"):
        normalizer.load_csv("pslist.csv")


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), (pd.NA, None), ("0012", 12), ("12.0", 12)],
)
def test_process_id_parser_accepts_nullable_integral_values(value, expected):
    assert normalizer.normalize_process_id(value) == expected


@pytest.mark.parametrize("value", ["12.5", "bad", "-1", "Infinity"])
def test_process_id_parser_rejects_fractional_or_invalid_values(value):
    with pytest.raises(ValueError, match="Invalid process ID"):
        normalizer.normalize_process_id(value)


def test_pstree_keeps_process_id_zero():
    events = []
    normalizer.normalize_pstree(
        pd.DataFrame(
            {
                "PID": [0],
                "PPID": [0],
                "ImageFileName": ["Idle"],
                "CreateTime": ["2020-01-01 00:00:00"],
            }
        ),
        events,
    )

    assert len(events) == 1
    assert events[0].process_id == 0
    assert events[0].parent_process_id == 0


def test_normalizer_failure_preserves_previous_output(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    output_path = output_dir / "events.csv"
    previous = b"previous validated output\n"
    output_path.write_bytes(previous)
    (input_dir / "pslist.csv").write_text(
        'PID,PPID\n"unterminated', encoding="utf-16"
    )
    monkeypatch.setattr(normalizer, "INPUT_DIR", input_dir)
    monkeypatch.setattr(normalizer, "OUTPUT_DIR", output_dir)

    with pytest.raises(ValueError, match="refusing to silently omit"):
        normalizer.main()

    assert output_path.read_bytes() == previous
    assert not list(output_dir.glob("events-*.tmp"))


def test_normalizer_writes_complete_utf16_source_to_utf8_output(
    tmp_path, monkeypatch
):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    pd.DataFrame(
        {
            "PID": [12],
            "PPID": [4],
            "ImageFileName": ["sample.exe"],
            "CreateTime": ["2020-01-01 00:00:00"],
        }
    ).to_csv(input_dir / "pslist.csv", index=False, encoding="utf-16")
    monkeypatch.setattr(normalizer, "INPUT_DIR", input_dir)
    monkeypatch.setattr(normalizer, "OUTPUT_DIR", output_dir)

    normalizer.main()

    result = pd.read_csv(output_dir / "events.csv")
    assert len(result) == 1
    assert result.loc[0, "process_id"] == 12
    assert result.loc[0, "artifact_type"] == "pslist"
    assert result.loc[0, "timestamp"] == "2020-01-01T00:00:00+00:00"
