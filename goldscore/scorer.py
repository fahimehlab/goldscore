from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import string
from typing import overload

import pandas as pd


@dataclass(frozen=True)
class ScoreRow:
    id: str
    gold: str
    prediction: str | None
    exact: float
    token_f1: float

    def to_dict(self) -> dict[str, str | float | None]:
        return {
            "id": self.id,
            "gold": self.gold,
            "prediction": self.prediction,
            "exact": self.exact,
            "token_f1": self.token_f1,
        }


@dataclass(frozen=True)
class ScoreSummary:
    gold_count: int
    prediction_count: int
    matched_count: int
    missing_count: int
    extra_count: int
    exact_match: float
    token_f1: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "gold_count": self.gold_count,
            "prediction_count": self.prediction_count,
            "matched_count": self.matched_count,
            "missing_count": self.missing_count,
            "extra_count": self.extra_count,
            "exact_match": self.exact_match,
            "token_f1": self.token_f1,
        }


_TRANS = str.maketrans({ch: " " for ch in string.punctuation})


def load_csv(path: str | Path, id_col: str = "id", text_col: str = "answer") -> pd.DataFrame:
    df = pd.read_csv(path, dtype={id_col: "string", text_col: "string"})
    missing = [col for col in (id_col, text_col) if col not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s): {', '.join(missing)}")
    if df[id_col].isna().any():
        raise ValueError(f"column {id_col!r} contains empty ids")
    dupes = df.loc[df[id_col].duplicated(), id_col].astype(str).tolist()
    if dupes:
        sample = ", ".join(dupes[:5])
        raise ValueError(f"duplicate id(s) in {path}: {sample}")
    return df[[id_col, text_col]].copy()


def normalize_text(text: object, lowercase: bool = True, strip_punctuation: bool = True) -> str:
    """Normalize text for exact match and token F1.

    Pandas missing values and None are treated as empty strings. Punctuation is
    replaced with spaces rather than deleted, so "foo-bar" becomes "foo bar".
    """
    if text is None or pd.isna(text):
        value = ""
    else:
        value = str(text)
    if lowercase:
        value = value.lower()
    if strip_punctuation:
        value = value.translate(_TRANS)
    return " ".join(value.split())


def token_f1(
    prediction: object,
    gold: object,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> float:
    pred_tokens = normalize_text(prediction, lowercase, strip_punctuation).split()
    gold_tokens = normalize_text(gold, lowercase, strip_punctuation).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _as_map(df: pd.DataFrame, id_col: str, text_col: str) -> dict[str, object]:
    return dict(zip(df[id_col].astype(str), df[text_col]))


@overload
def score_files(
    gold_path: str | Path,
    prediction_path: str | Path,
    *,
    id_col: str = "id",
    text_col: str = "answer",
    lowercase: bool = True,
    strip_punctuation: bool = True,
    return_rows: bool = False,
) -> ScoreSummary: ...


@overload
def score_files(
    gold_path: str | Path,
    prediction_path: str | Path,
    *,
    id_col: str = "id",
    text_col: str = "answer",
    lowercase: bool = True,
    strip_punctuation: bool = True,
    return_rows: bool,
) -> tuple[ScoreSummary, list[ScoreRow]]: ...


def score_files(
    gold_path: str | Path,
    prediction_path: str | Path,
    *,
    id_col: str = "id",
    text_col: str = "answer",
    lowercase: bool = True,
    strip_punctuation: bool = True,
    return_rows: bool = False,
) -> ScoreSummary | tuple[ScoreSummary, list[ScoreRow]]:
    """Score prediction rows against gold rows, paired by id.

    Macro averages are over gold rows only. Extra prediction ids are counted but
    do not change the denominator.
    """
    gold_df = load_csv(gold_path, id_col, text_col)
    pred_df = load_csv(prediction_path, id_col, text_col)
    gold = _as_map(gold_df, id_col, text_col)
    pred = _as_map(pred_df, id_col, text_col)

    pred_ids = set(pred)
    gold_ids = set(gold)
    rows: list[ScoreRow] = []

    for row_id, gold_text in gold.items():
        if row_id not in pred:
            rows.append(ScoreRow(row_id, str(gold_text), None, 0.0, 0.0))
            continue
        pred_text = pred[row_id]
        norm_gold = normalize_text(gold_text, lowercase, strip_punctuation)
        norm_pred = normalize_text(pred_text, lowercase, strip_punctuation)
        f1 = token_f1(
            pred_text,
            gold_text,
            lowercase=lowercase,
            strip_punctuation=strip_punctuation,
        )
        rows.append(ScoreRow(row_id, str(gold_text), str(pred_text), float(norm_pred == norm_gold), f1))

    denom = len(rows) or 1
    summary = ScoreSummary(
        gold_count=len(gold),
        prediction_count=len(pred),
        matched_count=len(gold_ids & pred_ids),
        missing_count=len(gold_ids - pred_ids),
        extra_count=len(pred_ids - gold_ids),
        exact_match=sum(row.exact for row in rows) / denom,
        token_f1=sum(row.token_f1 for row in rows) / denom,
    )
    if return_rows:
        return summary, rows
    return summary
