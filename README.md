# goldscore

`goldscore` scores a CSV of predicted answers against a gold CSV. It pairs rows by an id column, applies a small text normalizer, and reports macro exact match and macro token F1 over the gold rows.

This is meant for quick evaluation runs where a full task-specific scorer would be unnecessary. It is intentionally CSV-only and intentionally plain about tokenization.

## Input files

Both files must be CSV files readable by pandas. By default the scorer expects:

- `id`: stable record id
- `answer`: answer text

Column names can be changed from the API or CLI.

Gold ids must be unique. Prediction ids must also be unique. Duplicate ids raise `ValueError`; they are not silently collapsed.

Rows are paired by id, not by file order. A gold row without a prediction contributes zero exact match and zero token F1. A prediction id not present in gold is counted as extra but does not otherwise affect the macro averages.

The repository includes small example files:

```text
data/example_gold.csv
data/example_predictions.csv
```

## Metrics

Normalization defaults are:

1. cast missing text to an empty string,
2. lowercase,
3. replace ASCII punctuation with spaces,
4. split and rejoin on whitespace.

Exact match compares the normalized strings.

Token F1 uses whitespace tokens after normalization. Repeated tokens count; the implementation uses multiset overlap. If both normalized strings are empty, F1 is `1.0`. If only one side is empty, F1 is `0.0`.

Reported summary fields:

- `gold_count`
- `prediction_count`
- `matched_count`
- `missing_count`
- `extra_count`
- `exact_match`
- `token_f1`

The averages are macro averages over gold rows.

## Python API

```python
from goldscore import score_files

summary = score_files(
    "data/example_gold.csv",
    "data/example_predictions.csv",
)

print(summary.exact_match)
print(summary.token_f1)
```

Use `return_rows=True` if per-record scores are needed:

```python
summary, rows = score_files("gold.csv", "pred.csv", return_rows=True)
```

## CLI

After installing the package in editable mode:

```bash
python -m goldscore.cli data/example_gold.csv data/example_predictions.csv
```

Compact output:

```text
gold  pred  matched  missing  extra  exact   token_f1
6     6     5        1        1      0.3333  0.7333
```

JSON output:

```bash
python -m goldscore.cli data/example_gold.csv data/example_predictions.csv --json
```

Useful options:

```text
--id-col NAME
--text-col NAME
--case-sensitive
--keep-punctuation
```

Exit behavior:

- `0`: scoring completed
- `2`: command-line usage error from argparse
- `1`: input/scoring error, printed to stderr

## Limitations

There is no JSONL reader, no stemming, no Unicode-aware punctuation model, no semantic matching, and no special handling for multiple acceptable answers. The normalizer is deliberately basic because that made the evaluation runs reproducible and easy to inspect.
