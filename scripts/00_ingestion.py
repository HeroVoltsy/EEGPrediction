from pathlib import Path
import json
import logging

import duckdb
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_TRAIN_DIR = ROOT / "data" / "raw" / "train"
RAW_TEST_DIR = ROOT / "data" / "raw" / "test"
SUBMISSION_PATH = ROOT / "data" / "sample_submission.csv"

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

DB_PATH = PROCESSED_DIR / "aura.duckdb"
METADATA_PATH = REPORTS_DIR / "ingestion_metadata.json"

EXCEL_EXTENSIONS = {".xlsx", ".xls"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================
# DIRECTORY VALIDATION
# ============================================================

def validate_directories():
    required = [
        RAW_TRAIN_DIR,
        RAW_TEST_DIR,
    ]

    for directory in required:
        if not directory.exists():
            raise FileNotFoundError(
                f"Required directory does not exist: {directory}"
            )

    if not SUBMISSION_PATH.exists():
        raise FileNotFoundError(
            f"Sample submission not found: {SUBMISSION_PATH}"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXCEL INGESTION
# ============================================================

def read_workbook(path: Path, dataset_type: str) -> list[pd.DataFrame]:
    logger.info("Reading %s", path.name)

    workbook = pd.ExcelFile(path)
    frames = []

    for sheet_name in workbook.sheet_names:
        df = pd.read_excel(
            workbook,
            sheet_name=sheet_name,
            engine="openpyxl",
        )

        df.columns = [
            str(column).strip().lower()
            for column in df.columns
        ]

        df["source_file"] = path.stem
        df["source_sheet"] = sheet_name
        df["source_row"] = range(len(df))
        df["participant_id"] = path.stem
        df["dataset_type"] = dataset_type

        frames.append(df)

        logger.info(
            "  Sheet: %s | Rows: %s | Columns: %s",
            sheet_name,
            len(df),
            len(df.columns),
        )

    return frames


def ingest_directory(directory: Path, dataset_type: str):
    files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXCEL_EXTENSIONS
    )

    if not files:
        raise FileNotFoundError(
            f"No Excel workbooks found in {directory}"
        )

    frames = []

    for path in files:
        frames.extend(
            read_workbook(path, dataset_type)
        )

    combined = pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )

    logger.info(
        "%s ingestion complete: %s rows, %s columns, %s files",
        dataset_type.upper(),
        len(combined),
        len(combined.columns),
        len(files),
    )

    return combined, files


# ============================================================
# DATABASE INGESTION
# ============================================================

def register_dataframe(
    con: duckdb.DuckDBPyConnection,
    dataframe: pd.DataFrame,
    table_name: str,
):
    con.register("temporary_dataframe", dataframe)

    con.execute(
        f"""
        CREATE OR REPLACE TABLE {table_name} AS
        SELECT * FROM temporary_dataframe
        """
    )

    con.unregister("temporary_dataframe")


def main():
    logger.info("=" * 65)
    logger.info("AURA VR EMG DATA INGESTION")
    logger.info("=" * 65)

    validate_directories()

    # --------------------------------------------------------
    # INGEST TRAINING DATA
    # --------------------------------------------------------

    train_df, train_files = ingest_directory(
        RAW_TRAIN_DIR,
        "train",
    )

    # --------------------------------------------------------
    # INGEST TEST DATA
    # --------------------------------------------------------

    test_df, test_files = ingest_directory(
        RAW_TEST_DIR,
        "test",
    )

    # --------------------------------------------------------
    # LOAD SAMPLE SUBMISSION
    # --------------------------------------------------------

    logger.info(
        "Reading sample submission: %s",
        SUBMISSION_PATH,
    )

    submission_df = pd.read_csv(SUBMISSION_PATH)

    logger.info(
        "Sample submission: %s rows, %s columns",
        len(submission_df),
        len(submission_df.columns),
    )

    # --------------------------------------------------------
    # DUCKDB
    # --------------------------------------------------------

    logger.info("Connecting to DuckDB: %s", DB_PATH)

    con = duckdb.connect(str(DB_PATH))

    try:
        register_dataframe(
            con,
            train_df,
            "raw_train",
        )

        register_dataframe(
            con,
            test_df,
            "raw_test",
        )

        register_dataframe(
            con,
            submission_df,
            "sample_submission",
        )

        con.execute("CHECKPOINT")

        # ----------------------------------------------------
        # DATABASE VERIFICATION
        # ----------------------------------------------------

        tables = con.execute(
            "SHOW TABLES"
        ).fetchdf()

        logger.info("Registered database tables:")
        logger.info("\n%s", tables.to_string(index=False))

        database_summary = {}

        for table_name in [
            "raw_train",
            "raw_test",
            "sample_submission",
        ]:
            result = con.execute(
                f"SELECT COUNT(*) FROM {table_name}"
            ).fetchone()[0]

            database_summary[table_name] = result

            logger.info(
                "%s: %s rows",
                table_name,
                result,
            )

    finally:
        con.close()

    # --------------------------------------------------------
    # METADATA REPORT
    # --------------------------------------------------------

    metadata = {
        "database": str(DB_PATH),
        "train_directory": str(RAW_TRAIN_DIR),
        "test_directory": str(RAW_TEST_DIR),
        "sample_submission": str(SUBMISSION_PATH),
        "train_files": [
            path.name for path in train_files
        ],
        "test_files": [
            path.name for path in test_files
        ],
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "submission_rows": len(submission_df),
        "train_columns": list(train_df.columns),
        "test_columns": list(test_df.columns),
        "submission_columns": list(submission_df.columns),
        "database_tables": database_summary,
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            default=str,
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("INGESTION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"Training workbooks : {len(train_files)}")
    print(f"Training rows      : {len(train_df):,}")
    print(f"Test workbooks     : {len(test_files)}")
    print(f"Test rows          : {len(test_df):,}")
    print(f"Submission rows    : {len(submission_df):,}")

    print(f"\nDuckDB database    : {DB_PATH}")
    print(f"Metadata report    : {METADATA_PATH}")

    print("\nRegistered tables:")
    for table, rows in database_summary.items():
        print(f"  {table:<20} {rows:>12,}")

    print("=" * 65)


if __name__ == "__main__":
    main()
