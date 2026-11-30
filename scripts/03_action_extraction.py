
from pathlib import Path
import logging

import duckdb


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "data" / "processed" / "aura.duckdb"
PARQUET_PATH = ROOT / "data" / "processed" / "action_samples.parquet"
METADATA_PATH = ROOT / "data" / "exports" / "action_metadata.csv"

EXPECTED_TEST_ACTIONS = 348
EXPECTED_TRAIN_SEGMENTS = 2099

SIGNAL_COLUMNS = [
    "ch1", "ch2", "ch3", "ch4",
    "ch5", "ch6", "ch7", "ch8",
    "ax", "ay", "az",
    "gx", "gy", "gz",
    "emg_new", "imu_new",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# HELPERS
# ============================================================

def sql_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def validate_environment():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    PROCESSED_DIR = ROOT / "data" / "processed"
    EXPORT_DIR = ROOT / "data" / "exports"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# ACTION EXTRACTION
# ============================================================

def extract_actions(con):
    logger.info("Extracting guided training segments and test actions")

    signal_sql = ", ".join(SIGNAL_COLUMNS)

    con.execute(f"""
        CREATE OR REPLACE TABLE action_samples AS

        WITH guided AS (
            SELECT
                source_file,
                source_sheet,
                source_row,
                participant_id,
                label,
                t,
                {signal_sql},

                LAG(source_row) OVER (
                    PARTITION BY source_file
                    ORDER BY source_row
                ) AS previous_row,

                LAG(label) OVER (
                    PARTITION BY source_file
                    ORDER BY source_row
                ) AS previous_label

            FROM raw_train
            WHERE LOWER(TRIM(label_source)) = 'guided'
              AND label IS NOT NULL
        ),

        marked AS (
            SELECT
                *,
                CASE
                    WHEN previous_row IS NULL
                      OR source_row != previous_row + 1
                      OR label != previous_label
                    THEN 1
                    ELSE 0
                END AS new_segment

            FROM guided
        ),

        segmented AS (
            SELECT
                *,
                SUM(new_segment) OVER (
                    PARTITION BY source_file
                    ORDER BY source_row
                    ROWS BETWEEN UNBOUNDED PRECEDING
                    AND CURRENT ROW
                ) AS segment_id

            FROM marked
        ),

        training_actions AS (
            SELECT
                source_file || '_seg_' ||
                    LPAD(CAST(segment_id AS VARCHAR), 4, '0')
                    AS action_key,

                NULL::VARCHAR AS action_id,

                'train' AS dataset_type,
                participant_id,
                source_file,
                source_sheet,
                CAST(label AS VARCHAR) AS label,
                segment_id::BIGINT AS segment_id,

                ROW_NUMBER() OVER (
                    PARTITION BY source_file, segment_id
                    ORDER BY source_row
                ) - 1 AS sample_index,

                source_row,
                t,

                t - MIN(t) OVER (
                    PARTITION BY source_file, segment_id
                ) AS t_relative,

                {signal_sql}

            FROM segmented
        ),

        test_actions AS (
            SELECT
                source_file || '_' || CAST(action_id AS VARCHAR)
                    AS action_key,

                CAST(action_id AS VARCHAR) AS action_id,

                'test' AS dataset_type,
                participant_id,
                source_file,
                source_sheet,
                NULL::VARCHAR AS label,
                NULL::BIGINT AS segment_id,

                ROW_NUMBER() OVER (
                    PARTITION BY source_file, action_id
                    ORDER BY source_row
                ) - 1 AS sample_index,

                source_row,
                t,

                t - MIN(t) OVER (
                    PARTITION BY source_file, action_id
                ) AS t_relative,

                {signal_sql}

            FROM raw_test
        )

        SELECT * FROM training_actions

        UNION ALL

        SELECT * FROM test_actions
    """)

    logger.info("Action sample table created")


# ============================================================
# ACTION METADATA
# ============================================================

def build_metadata(con):
    logger.info("Building action-level metadata")

    con.execute("""
        CREATE OR REPLACE TABLE action_metadata AS

        SELECT
            action_key,
            action_id,
            dataset_type,
            participant_id,
            source_file,
            source_sheet,
            label,
            segment_id,

            COUNT(*) AS n_samples,

            MIN(t) AS start_t,
            MAX(t) AS end_t,
            MAX(t) - MIN(t) AS duration,

            MIN(t_relative) AS relative_start_t,
            MAX(t_relative) AS relative_end_t,

            MIN(source_row) AS start_source_row,
            MAX(source_row) AS end_source_row

        FROM action_samples

        GROUP BY
            action_key,
            action_id,
            dataset_type,
            participant_id,
            source_file,
            source_sheet,
            label,
            segment_id
    """)

    logger.info("Action metadata created")


# ============================================================
# VALIDATION
# ============================================================

def validate_extraction(con):
    logger.info("Validating extracted datasets")

    counts = con.execute("""
        SELECT
            dataset_type,
            COUNT(DISTINCT action_key) AS actions,
            COUNT(*) AS samples
        FROM action_samples
        GROUP BY dataset_type
        ORDER BY dataset_type
    """).fetchdf()

    print("\n========== EXTRACTION COUNTS ==========")
    print(counts.to_string(index=False))

    train_actions = con.execute("""
        SELECT COUNT(*)
        FROM action_metadata
        WHERE dataset_type = 'train'
    """).fetchone()[0]

    test_actions = con.execute("""
        SELECT COUNT(*)
        FROM action_metadata
        WHERE dataset_type = 'test'
    """).fetchone()[0]

    train_samples = con.execute("""
        SELECT COUNT(*)
        FROM action_samples
        WHERE dataset_type = 'train'
    """).fetchone()[0]

    test_samples = con.execute("""
        SELECT COUNT(*)
        FROM action_samples
        WHERE dataset_type = 'test'
    """).fetchone()[0]

    if train_actions != EXPECTED_TRAIN_SEGMENTS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_SEGMENTS} training segments, "
            f"found {train_actions}"
        )

    if test_actions != EXPECTED_TEST_ACTIONS:
        raise ValueError(
            f"Expected {EXPECTED_TEST_ACTIONS} test actions, "
            f"found {test_actions}"
        )

    # Check test action IDs against the submission template.
    missing_ids = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT DISTINCT action_id
            FROM action_samples
            WHERE dataset_type = 'test'
        ) test_ids
        ANTI JOIN (
            SELECT CAST(action_id AS VARCHAR) AS action_id
            FROM sample_submission
        ) submission
        USING (action_id)
    """).fetchone()[0]

    extra_ids = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT CAST(action_id AS VARCHAR) AS action_id
            FROM sample_submission
        ) submission
        ANTI JOIN (
            SELECT DISTINCT action_id
            FROM action_samples
            WHERE dataset_type = 'test'
        ) test_ids
        USING (action_id)
    """).fetchone()[0]

    if missing_ids or extra_ids:
        raise ValueError(
            f"Submission ID mismatch: "
            f"{missing_ids} missing, {extra_ids} extra"
        )

    # Check for unexpected labels.
    invalid_labels = con.execute("""
        SELECT DISTINCT label
        FROM action_metadata
        WHERE dataset_type = 'train'
          AND label NOT IN (
              'rest', 'fist', 'open',
              'point', 'pinch', 'thumb-up'
          )
    """).fetchdf()

    if not invalid_labels.empty:
        raise ValueError(
            f"Unexpected training labels:\n{invalid_labels}"
        )

    # Check for null signal values.
    null_checks = []

    for column in SIGNAL_COLUMNS:
        null_count = con.execute(f"""
            SELECT COUNT(*)
            FROM action_samples
            WHERE {column} IS NULL
        """).fetchone()[0]

        if null_count > 0:
            null_checks.append((column, null_count))

    if null_checks:
        raise ValueError(
            f"Missing signal values detected: {null_checks}"
        )

    print("\n========== VALIDATION ==========")
    print(f"Training actions : {train_actions:,}")
    print(f"Test actions     : {test_actions:,}")
    print(f"Training samples : {train_samples:,}")
    print(f"Test samples     : {test_samples:,}")
    print(f"Missing IDs      : {missing_ids}")
    print(f"Extra IDs        : {extra_ids}")
    print("Signal nulls     : 0")
    print("Label validation : PASSED")


# ============================================================
# EXPORT
# ============================================================

def export_datasets(con):
    logger.info("Exporting Parquet dataset")

    con.execute(f"""
        COPY action_samples
        TO '{sql_path(PARQUET_PATH)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    con.execute(f"""
        COPY action_metadata
        TO '{sql_path(METADATA_PATH)}'
        (FORMAT CSV, HEADER, DELIMITER ',')
    """)

    logger.info("Parquet saved: %s", PARQUET_PATH)
    logger.info("Metadata saved: %s", METADATA_PATH)


# ============================================================
# SUMMARY
# ============================================================

def print_summary(con):
    print("\n" + "=" * 65)
    print("ACTION EXTRACTION COMPLETED")
    print("=" * 65)

    print("\nGesture distribution:")

    distribution = con.execute("""
        SELECT
            label,
            COUNT(*) AS actions,
            ROUND(AVG(n_samples), 2) AS mean_samples,
            MIN(n_samples) AS min_samples,
            MAX(n_samples) AS max_samples
        FROM action_metadata
        WHERE dataset_type = 'train'
        GROUP BY label
        ORDER BY label
    """).fetchdf()

    print(distribution.to_string(index=False))

    print("\nTraining actions per participant:")

    participants = con.execute("""
        SELECT
            participant_id,
            COUNT(*) AS actions
        FROM action_metadata
        WHERE dataset_type = 'train'
        GROUP BY participant_id
        ORDER BY participant_id
    """).fetchdf()

    print(participants.to_string(index=False))

    print("\nTest action distribution:")

    test_summary = con.execute("""
        SELECT
            source_file,
            COUNT(*) AS actions,
            SUM(n_samples) AS samples,
            ROUND(AVG(n_samples), 2) AS mean_samples
        FROM action_metadata
        WHERE dataset_type = 'test'
        GROUP BY source_file
        ORDER BY source_file
    """).fetchdf()

    print(test_summary.to_string(index=False))

    print("\nOutput files:")
    print(f"  DuckDB     : {DB_PATH}")
    print(f"  Parquet    : {PARQUET_PATH}")
    print(f"  Metadata   : {METADATA_PATH}")

    print("\n" + "=" * 65)


# ============================================================
# MAIN
# ============================================================

def main():
    validate_environment()

    logger.info("=" * 65)
    logger.info("STAGE 03: ACTION EXTRACTION")
    logger.info("=" * 65)

    con = duckdb.connect(str(DB_PATH))

    try:
        extract_actions(con)
        build_metadata(con)
        validate_extraction(con)
        export_datasets(con)
        con.execute("CHECKPOINT")
        print_summary(con)

    finally:
        con.close()


if __name__ == "__main__":
    main()
