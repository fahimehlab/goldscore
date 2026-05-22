from pathlib import Path

import pandas as pd
import pytest

from goldscore.scorer import load_csv, normalize_text, score_files, token_f1

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "example_gold.csv"
PRED = ROOT / "data" / "example_predictions.csv"


def test_example_score():
    summary, rows = score_files(GOLD, PRED, return_rows=True)

    assert summary.gold_count == 7
    assert summary.prediction_count == 7
    assert summary.matched_count == 6
    assert summary.missing_count == 1
    assert summary.extra_count == 1
    assert summary.exact_match == pytest.approx(3 / 7)
    assert summary.token_f1 == pytest.approx(5.4 / 7)
    assert [row.id for row in rows] == ["q1", "q2", "q3", "q4", "q5", "q6", "q8"]


def test_normalization_and_token_f1():
    assert normalize_text("  Foo-Bar, BAZ!! ") == "foo bar baz"
    assert normalize_text("Foo-Bar", strip_punctuation=False) == "foo-bar"
    assert token_f1("alpha beta beta", "beta alpha beta") == 1.0
    assert token_f1("red green", "red blue green") == pytest.approx(0.8)
    assert token_f1("", "") == 1.0
    assert token_f1("", "not empty") == 0.0


def test_duplicate_ids_raise(tmp_path):
    path = tmp_path / "dupes.csv"
    pd.DataFrame({"id": ["a", "a"], "answer": ["one", "two"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="duplicate id"):
        load_csv(path)


def test_missing_required_columns_raise(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"id": ["a"], "text": ["one"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required column"):
        load_csv(path)
