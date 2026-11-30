
from pathlib import Path
import logging

import duckdb


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "data" / "processed" / "aura.duckdb"
OUTPUT_PATH = ROOT / "data" / "processed" / "action_samples_processed.parquet"

SIGNAL_COLUMNS = [
    "ch1", "ch2", "ch3", "ch4",
    "ch5", "ch6", "ch7", "ch8",
    "ax", "ay", "az",
    "gx", "gy", "gz",
]

# Filtering disabled until sampling frequency is verified.
APPLY_EMG_FILTER = False
APPLY_IMU_FILTER = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# HELPERS
# ============================================================

def sql_path(path):
    return str(path.resolve()).replace("'", "''")


def validate_environment():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# ACTION-WISE CENTERING
# ============================================================

def preprocess_signals(con):
    logger.info("Applying action-wise signal centering")

    centered_columns = []

    for column in SIGNAL_COLUMNS:
        centered_columns.append(
            f"""
            {column} - AVG({column}) OVER (
                PARTITION BY action_key
            ) AS {column}_centered
            """
        )

    centered_sql = ",\n".join(centered_columns)

    con.execute(f"""
        CREATE OR REPLACE TABLE action_samples_processed AS

        SELECT
            *,
            {centered_sql}

        FROM action_samples
    """)

    logger.info(
        "Created action_samples_processed with centered signals"
    )


# ============================================================
# VALIDATION
# ============================================================

def validate_processed_data(con):
    logger.info("Validating processed signals")

    counts = con.execute("""
        SELECT
            dataset_type,
            COUNT(*) AS samples,
            COUNT(DISTINCT action_key) AS actions
        FROM action_samples_processed
        GROUP BY dataset_type
        ORDER BY dataset_type
    """).fetchdf()

    print("\n========== PROCESSED DATA COUNTS ==========")
    print(counts.to_string(index=False))

    # Check action-wise centering.
    mean_checks = []

    for column in SIGNAL_COLUMNS:
        centered_column = f"{column}_centered"

        result = con.execute(f"""
            SELECT
                MAX(ABS(action_mean)) AS max_abs_action_mean
            FROM (
                SELECT
                    action_key,
                    AVG({centered_column}) AS action_mean
                FROM action_samples_processed
                GROUP BY action_key
            )
        """).fetchone()[0]

        mean_checks.append(
            (centered_column, result)
        )

    print("\n========== CENTERING VALIDATION ==========")

    for column, error in mean_checks:
        print(f"{column:<22} max residual mean: {error:.3e}")

        if error is not None and error > 1e-8:
            raise ValueError(
                f"Centering validation failed for {column}: {error}"
            )

    # Check that original values remain unchanged.
    mismatch_count = con.execute("""
        SELECT COUNT(*)
        FROM action_samples_processed p
        JOIN action_samples r
          ON p.action_key = r.action_key
         AND p.sample_index = r.sample_index
        WHERE
            p.ch1 != r.ch1
            OR p.ch2 != r.ch2
            OR p.ch3 != r.ch3
            OR p.ch4 != r.ch4
            OR p.ch5 != r.ch5
            OR p.ch6 != r.ch6
            OR p.ch7 != r.ch7
            OR p.ch8 != r.ch8
            OR p.ax != r.ax
            OR p.ay != r.ay
            OR p.az != r.az
            OR p.gx != r.gx
            OR p.gy != r.gy
            OR p.gz != r.gz
    """).fetchone()[0]

    if mismatch_count:
        raise ValueError(
            f"Raw signal preservation failed: {mismatch_count} mismatches"
        )

    print("\nRaw signal preservation: PASSED")
    print("Action-wise centering: PASSED")


# ============================================================
# EXPORT
# ============================================================

def export_processed_data(con):
    logger.info("Exporting processed dataset")

    con.execute(f"""
        COPY action_samples_processed
        TO '{sql_path(OUTPUT_PATH)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    logger.info("Saved: %s", OUTPUT_PATH)


# ============================================================
# SUMMARY
# ============================================================

def print_summary(con):
    print("\n" + "=" * 65)
    print("SIGNAL PREPROCESSING COMPLETED")
    print("=" * 65)

    print("\nSignal channels:")
    for column in SIGNAL_COLUMNS:
        print(f"  {column} -> {column}_centered")

    print("\nProcessing:")
    print("  Action-wise mean centering : ENABLED")
    print("  EMG filtering              : DISABLED")
    print("  IMU filtering              : DISABLED")
    print("  Resampling                 : DISABLED")
    print("  Global standardization     : DISABLED")

    print("\nOutput:")
    print(f"  DuckDB table : action_samples_processed")
    print(f"  Parquet      : {OUTPUT_PATH}")

    print("\n" + "=" * 65)


# ============================================================
# MAIN
# ============================================================

def main():
    validate_environment()

    logger.info("=" * 65)
    logger.info("STAGE 04: SIGNAL PREPROCESSING")
    logger.info("=" * 65)

    con = duckdb.connect(str(DB_PATH))

    try:
        preprocess_signals(con)
        validate_processed_data(con)
        export_processed_data(con)

        con.execute("CHECKPOINT")

        print_summary(con)

    finally:
        con.close()


if __name__ == "__main__":
    main()
