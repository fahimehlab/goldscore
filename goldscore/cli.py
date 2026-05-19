from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .scorer import score_files


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="goldscore")
    parser.add_argument("gold_csv", type=Path)
    parser.add_argument("prediction_csv", type=Path)
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--text-col", default="answer")
    parser.add_argument("--case-sensitive", action="store_true")
    parser.add_argument("--keep-punctuation", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def _print_table(data: dict[str, int | float]) -> None:
    headers = ["gold", "pred", "matched", "missing", "extra", "exact", "token_f1"]
    values = [
        data["gold_count"],
        data["prediction_count"],
        data["matched_count"],
        data["missing_count"],
        data["extra_count"],
        f"{data['exact_match']:.4f}",
        f"{data['token_f1']:.4f}",
    ]
    widths = [max(len(str(h)), len(str(v))) for h, v in zip(headers, values)]
    print("  ".join(str(h).ljust(w) for h, w in zip(headers, widths)))
    print("  ".join(str(v).ljust(w) for v, w in zip(values, widths)))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        summary = score_files(
            args.gold_csv,
            args.prediction_csv,
            id_col=args.id_col,
            text_col=args.text_col,
            lowercase=not args.case_sensitive,
            strip_punctuation=not args.keep_punctuation,
        )
    except Exception as exc:  # argparse has already handled usage errors
        print(f"goldscore: {exc}", file=sys.stderr)
        return 1

    data = summary.to_dict()
    if args.as_json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        _print_table(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
