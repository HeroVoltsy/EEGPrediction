
from pathlib import Path
import duckdb
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data/processed/aura.duckdb"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(str(DB_PATH), read_only=True)


def describe_table(table):
    return con.execute(
        f"DESCRIBE {table}"
    ).df()


def profile_table(table):
    columns = describe_table(table)["column_name"].tolist()

    rows = []

    for col in columns:
        result = con.execute(f"""
            SELECT
                COUNT(*) AS total,
                COUNT("{col}") AS non_null,
                COUNT(*) - COUNT("{col}") AS missing,
                COUNT(DISTINCT "{col}") AS unique_values
            FROM {table}
        """).fetchone()

        total, non_null, missing, unique = result

        rows.append({
            "column": col,
            "total": total,
            "non_null": non_null,
            "missing": missing,
            "missing_pct": missing / total * 100,
            "unique_values": unique
        })

    return pd.DataFrame(rows)


def main():
    train_schema = describe_table("raw_train")
    test_schema = describe_table("raw_test")

    train_cols = set(train_schema["column_name"])
    test_cols = set(test_schema["column_name"])

    print("\n========== SCHEMA COMPARISON ==========")

    print("\nShared columns:")
    print(sorted(train_cols & test_cols))

    print("\nTrain-only columns:")
    print(sorted(train_cols - test_cols))

    print("\nTest-only columns:")
    print(sorted(test_cols - train_cols))

    print("\n========== TRAIN PROFILE ==========")

    train_profile = profile_table("raw_train")
    print(train_profile.to_string(index=False))

    print("\n========== TEST PROFILE ==========")

    test_profile = profile_table("raw_test")
    print(test_profile.to_string(index=False))

    print("\n========== WORKBOOK DISTRIBUTION ==========")

    distribution = con.execute("""
        SELECT
            dataset_type,
            source_file,
            COUNT(*) AS rows
        FROM (
            SELECT * FROM raw_train
            UNION ALL BY NAME
            SELECT * FROM raw_test
        )
        GROUP BY dataset_type, source_file
        ORDER BY dataset_type, source_file
    """).df()

    print(distribution.to_string(index=False))

    print("\n========== LABEL DISTRIBUTION ==========")

    labels = con.execute("""
        SELECT
            label,
            label_source,
            COUNT(*) AS observations
        FROM raw_train
        GROUP BY label, label_source
        ORDER BY label_source, label
    """).df()

    print(labels.to_string(index=False))

    train_profile.to_csv(
        REPORT_DIR / "train_schema_profile.csv",
        index=False
    )

    test_profile.to_csv(
        REPORT_DIR / "test_schema_profile.csv",
        index=False
    )

    distribution.to_csv(
        REPORT_DIR / "workbook_distribution.csv",
        index=False
    )

    labels.to_csv(
        REPORT_DIR / "label_distribution.csv",
        index=False
    )

    print("\nSCHEMA VALIDATION COMPLETE")

    con.close()


if __name__ == "__main__":
    main()
