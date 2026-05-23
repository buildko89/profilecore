import argparse
from typing import List

import pandas as pd

from profilecore.core.config import ProfileCoreConfig
from profilecore.pipeline.runner import ProfileCorePipeline


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Run ProfileCore survey analysis.")
    parser.add_argument("--input-csv", help="Input CSV path.")
    parser.add_argument("--config", help="ProfileCore JSON config path.")
    parser.add_argument("--encoding", default="utf-8", help="Input CSV encoding.")
    parser.add_argument("--list-columns", action="store_true", help="Print input CSV columns and exit.")
    parser.add_argument("--write-config-template", help="Write a default JSON config template and exit.")
    parser.add_argument("--text-col", help="Free-text column name.")
    parser.add_argument("--q1-target", help="Regression target column.")
    parser.add_argument("--q1-features", help="Comma-separated regression feature columns.")
    parser.add_argument("--q2-target", help="Classification target column.")
    parser.add_argument("--q2-features", help="Comma-separated classification feature columns.")

    args = parser.parse_args(argv)

    if args.write_config_template:
        ProfileCoreConfig().to_json(args.write_config_template)
        print(f"Config template written to: {args.write_config_template}")
        return 0

    if not args.input_csv:
        parser.error("--input-csv is required unless --write-config-template is used.")

    if args.list_columns:
        df = pd.read_csv(args.input_csv, encoding=args.encoding, nrows=0)
        for column in df.columns:
            print(column)
        return 0

    required = ["text_col", "q1_target", "q1_features", "q2_target", "q2_features"]
    missing = [name for name in required if not getattr(args, name)]
    if missing:
        parser.error(f"Missing required analysis arguments: {', '.join('--' + name.replace('_', '-') for name in missing)}")

    config = ProfileCoreConfig.from_json(args.config) if args.config else ProfileCoreConfig()
    config_errors = config.validate()
    if config_errors:
        parser.error("Invalid config: " + "; ".join(config_errors))

    df = pd.read_csv(args.input_csv, encoding=args.encoding)
    column_errors = _validate_columns(
        df.columns,
        args.text_col,
        args.q1_target,
        _split_columns(args.q1_features),
        args.q2_target,
        _split_columns(args.q2_features),
    )
    if column_errors:
        parser.error("Invalid columns: " + "; ".join(column_errors))

    pipeline = ProfileCorePipeline(config=config)
    context = pipeline.run_survey_analysis(
        df=df,
        text_col=args.text_col,
        q1_target=args.q1_target,
        q1_features=_split_columns(args.q1_features),
        q2_target=args.q2_target,
        q2_features=_split_columns(args.q2_features),
    )

    report_paths = context.outputs.get("report", [])
    if report_paths:
        print(f"Report: {report_paths[-1]}")
    return 0


def _split_columns(value: str) -> List[str]:
    return [column.strip() for column in value.split(",") if column.strip()]


def _validate_columns(columns, text_col: str, q1_target: str, q1_features: List[str], q2_target: str, q2_features: List[str]) -> List[str]:
    available = set(columns)
    required = [text_col, q1_target, q2_target] + q1_features + q2_features
    missing = [column for column in required if column not in available]
    errors = []
    if missing:
        errors.append(f"missing columns: {missing}")
    if not q1_features:
        errors.append("q1_features must contain at least one column.")
    if not q2_features:
        errors.append("q2_features must contain at least one column.")
    return errors


if __name__ == "__main__":
    raise SystemExit(main())
