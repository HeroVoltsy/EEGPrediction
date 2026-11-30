
from pathlib import Path
import duckdb
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data/processed/aura.duckdb"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(str(DB_PATH), read_only=True)


def query(sql):
    return con.execute(sql).df()


def main():

    print("\n========== GUIDED SEGMENT ANALYSIS ==========")

    segments = query("""
        WITH ordered AS (
            SELECT
                source_file,
                source_row,
                participant_id,
                label,
                label_source,
                t,
                LAG(source_row) OVER (
                    PARTITION BY source_file
                    ORDER BY source_row
                ) AS prev_row,
                LAG(label) OVER (
                    PARTITION BY source_file
                    ORDER BY source_row
                ) AS prev_label
            FROM raw_train
            WHERE label_source = 'guided'
        ),
        boundaries AS (
            SELECT *,
                CASE
                    WHEN prev_row IS NULL THEN 1
                    WHEN source_row != prev_row + 1 THEN 1
                    WHEN label IS DISTINCT FROM prev_label THEN 1
                    ELSE 0
                END AS new_segment
            FROM ordered
        ),
        numbered AS (
            SELECT *,
                SUM(new_segment) OVER (
                    PARTITION BY source_file
                    ORDER BY source_row
                ) AS segment_id
            FROM boundaries
        )
        SELECT
            source_file,
            participant_id,
            segment_id,
            label,
            COUNT(*) AS n_samples,
            MIN(t) AS start_t,
            MAX(t) AS end_t,
            MAX(t) - MIN(t) AS duration
        FROM numbered
        GROUP BY
            source_file,
            participant_id,
            segment_id,
            label
        ORDER BY source_file, segment_id
    """)

    print(f"Total guided segments: {len(segments):,}")

    print("\nSegments per participant:")
    print(
        segments.groupby(
            ["participant_id", "label"]
        ).size().unstack(fill_value=0)
    )

    print("\nSegment length summary:")
    print(
        segments["n_samples"].describe(
            percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]
        )
    )

    print("\n========== TEST ACTION STRUCTURE ==========")

    test_actions = query("""
        SELECT
            source_file,
            action_id,
            COUNT(*) AS n_samples,
            COUNT(DISTINCT t) AS unique_timestamps,
            MIN(t) AS start_t,
            MAX(t) AS end_t,
            MAX(t) - MIN(t) AS duration
        FROM raw_test
        GROUP BY source_file, action_id
        ORDER BY source_file, action_id
    """)

    print(f"Total actions: {len(test_actions):,}")

    print("\nAction lengths:")
    print(
        test_actions["n_samples"].describe(
            percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]
        )
    )

    print("\nActions per workbook:")
    print(
        test_actions.groupby("source_file")
        .agg(
            actions=("action_id", "nunique"),
            rows=("n_samples", "sum"),
            mean_samples=("n_samples", "mean"),
            min_samples=("n_samples", "min"),
            max_samples=("n_samples", "max")
        )
    )

    print("\n========== SAMPLING INTERVALS ==========")

    sampling = query("""
        WITH differences AS (
            SELECT
                source_file,
                dataset_type,
                t - LAG(t) OVER (
                    PARTITION BY source_file
                    ORDER BY source_row
                ) AS dt
            FROM (
                SELECT * FROM raw_train
                UNION ALL BY NAME
                SELECT * FROM raw_test
            )
        )
        SELECT
            dataset_type,
            source_file,
            COUNT(dt) AS observations,
            MIN(dt) AS min_dt,
            MEDIAN(dt) AS median_dt,
            MAX(dt) AS max_dt
        FROM differences
        WHERE dt IS NOT NULL AND dt > 0
        GROUP BY dataset_type, source_file
        ORDER BY dataset_type, source_file
    """)

    print(sampling.to_string(index=False))

    print("\n========== SIGNAL FLAGS ==========")

    for table in ["raw_train", "raw_test"]:
        for col in ["emg_new", "imu_new"]:
            print(f"\n{table}.{col}")

            result = query(f"""
                SELECT
                    CAST("{col}" AS VARCHAR) AS value,
                    COUNT(*) AS observations
                FROM {table}
                GROUP BY "{col}"
                ORDER BY observations DESC
            """)

            print(result.to_string(index=False))

    print("\n========== SUBMISSION STRUCTURE ==========")

    submission = query("""
        SELECT * FROM sample_submission
    """)

    print(submission.head())
    print("\nColumns:", submission.columns.tolist())
    print("Rows:", len(submission))

    print("\n========== SAVING REPORTS ==========")

    segments.to_csv(
        REPORT_DIR / "guided_segments.csv",
        index=False
    )

    test_actions.to_csv(
        REPORT_DIR / "test_action_profile.csv",
        index=False
    )

    sampling.to_csv(
        REPORT_DIR / "sampling_intervals.csv",
        index=False
    )

    print("Audit reports saved.")
    con.close()


if __name__ == "__main__":
    main()
