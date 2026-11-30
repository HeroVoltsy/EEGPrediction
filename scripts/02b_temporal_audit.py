
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "aura.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

print("\n========== TEST ACTION TIMESTAMPS ==========")

print(con.execute("""
    SELECT
        source_file,
        COUNT(DISTINCT action_id) AS actions,
        MIN(t) AS min_t,
        MEDIAN(t) AS median_t,
        MAX(t) AS max_t,
        MEDIAN(action_duration) AS median_duration
    FROM (
        SELECT
            source_file,
            action_id,
            MIN(t) AS min_t,
            MAX(t) AS max_t,
            MAX(t) - MIN(t) AS action_duration
        FROM raw_test
        GROUP BY source_file, action_id
    )
    GROUP BY source_file
    ORDER BY source_file
""").fetchdf().to_string(index=False))


print("\n========== TEST WITHIN-ACTION INTERVALS ==========")

print(con.execute("""
    WITH intervals AS (
        SELECT
            source_file,
            action_id,
            t - LAG(t) OVER (
                PARTITION BY source_file, action_id
                ORDER BY source_row
            ) AS dt
        FROM raw_test
    )
    SELECT
        source_file,
        COUNT(dt) AS intervals,
        MEDIAN(dt) AS median_dt,
        QUANTILE_CONT(dt, 0.05) AS p05_dt,
        QUANTILE_CONT(dt, 0.95) AS p95_dt,
        MIN(dt) AS min_dt,
        MAX(dt) AS max_dt
    FROM intervals
    WHERE dt IS NOT NULL
    GROUP BY source_file
    ORDER BY source_file
""").fetchdf().to_string(index=False))


print("\n========== GUIDED TRAINING SEGMENT TIMESTAMPS ==========")

print(con.execute("""
    WITH guided AS (
        SELECT
            source_file,
            participant_id,
            source_row,
            t,
            label,
            LAG(source_row) OVER (
                PARTITION BY source_file
                ORDER BY source_row
            ) AS previous_row,
            LAG(label) OVER (
                PARTITION BY source_file
                ORDER BY source_row
            ) AS previous_label
        FROM raw_train
        WHERE label_source = 'guided'
    ),
    marked AS (
        SELECT *,
            CASE
                WHEN previous_row IS NULL
                  OR source_row != previous_row + 1
                  OR label != previous_label
                THEN 1 ELSE 0
            END AS new_segment
        FROM guided
    ),
    segmented AS (
        SELECT *,
            SUM(new_segment) OVER (
                PARTITION BY source_file
                ORDER BY source_row
                ROWS BETWEEN UNBOUNDED PRECEDING
                AND CURRENT ROW
            ) AS segment_id
        FROM marked
    ),
    intervals AS (
        SELECT
            source_file,
            segment_id,
            label,
            t,
            t - LAG(t) OVER (
                PARTITION BY source_file, segment_id
                ORDER BY source_row
            ) AS dt
        FROM segmented
    )
    SELECT
        source_file,
        COUNT(dt) AS intervals,
        MEDIAN(dt) AS median_dt,
        QUANTILE_CONT(dt, 0.05) AS p05_dt,
        QUANTILE_CONT(dt, 0.95) AS p95_dt,
        MIN(dt) AS min_dt,
        MAX(dt) AS max_dt
    FROM intervals
    WHERE dt IS NOT NULL
    GROUP BY source_file
    ORDER BY source_file
""").fetchdf().to_string(index=False))


print("\n========== IMU FLAG DISTRIBUTION ==========")

print(con.execute("""
    SELECT
        dataset_type,
        imu_new,
        COUNT(*) AS observations,
        COUNT(DISTINCT source_file) AS files
    FROM (
        SELECT dataset_type, imu_new, source_file
        FROM raw_train
        UNION ALL
        SELECT dataset_type, imu_new, source_file
        FROM raw_test
    )
    GROUP BY dataset_type, imu_new
    ORDER BY dataset_type, imu_new
""").fetchdf().to_string(index=False))


print("\n========== IMU FLAG TRANSITIONS ==========")

print(con.execute("""
    WITH transitions AS (
        SELECT
            source_file,
            imu_new,
            LAG(imu_new) OVER (
                PARTITION BY source_file
                ORDER BY source_row
            ) AS previous_flag
        FROM raw_test
    )
    SELECT
        source_file,
        COUNT(*) AS observations,
        SUM(
            CASE WHEN imu_new != previous_flag
            THEN 1 ELSE 0 END
        ) AS transitions
    FROM transitions
    WHERE previous_flag IS NOT NULL
    GROUP BY source_file
    ORDER BY source_file
""").fetchdf().to_string(index=False))


con.close()
