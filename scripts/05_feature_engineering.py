
#!/usr/bin/env python3

"""
STAGE 05: FEATURE ENGINEERING
Aura VR EMG Gesture Recognition

Feature families:
1. Time-domain EMG/IMU
2. Fourier and spectral features
3. Nonlinear signal features
4. Time-series analysis (ACF/PACF/AR)
5. Cross-channel correlations
6. Derived motion signals

Outputs:
    data/processed/train_features.parquet
    data/processed/test_features.parquet
    reports/feature_extraction_summary.csv

Memory strategy:
    DuckDB streaming -> action-level extraction -> Parquet
"""

from __future__ import annotations

import logging
import math
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scipy.spatial import cKDTree
from scipy.stats import skew, kurtosis

from statsmodels.tsa.stattools import acf, pacf

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "data/processed/aura.duckdb"
OUTPUT_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "reports"

TRAIN_OUTPUT = OUTPUT_DIR / "train_features.parquet"
TEST_OUTPUT = OUTPUT_DIR / "test_features.parquet"
SUMMARY_OUTPUT = REPORT_DIR / "feature_extraction_summary.csv"

# DuckDB vectorized chunks.
# 32 vectors x 2048 rows = approximately 65k rows.
BATCH_VECTORS = 32

NONLINEAR_MAX_POINTS = 256
AR_LAGS = 5
HIGUCHI_KMAX = 8

SIGNALS = [
    "ch1_centered", "ch2_centered",
    "ch3_centered", "ch4_centered",
    "ch5_centered", "ch6_centered",
    "ch7_centered", "ch8_centered",
    "ax_centered", "ay_centered",
    "az_centered", "gx_centered",
    "gy_centered", "gz_centered",
]

EMG_SIGNALS = SIGNALS[:8]
IMU_SIGNALS = SIGNALS[8:]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("AuraFeatureEngineering")


# ============================================================
# UTILITIES
# ============================================================

def safe_float(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else 0.0
    except (ValueError, TypeError, OverflowError):
        return 0.0


def downsample_signal(x, max_points=NONLINEAR_MAX_POINTS):
    x = np.asarray(x, dtype=np.float64)

    if len(x) <= max_points:
        return x

    indices = np.linspace(
        0, len(x) - 1, max_points
    ).astype(int)

    return x[indices]


def sanitize_signal(x):
    return np.nan_to_num(
        np.asarray(x, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


# ============================================================
# TIME-DOMAIN FEATURES
# ============================================================

def time_domain_features(x):

    x = sanitize_signal(x)
    dx = np.diff(x)

    crossings = np.sum(
        np.diff(np.signbit(x)) != 0
    )

    slope_changes = (
        np.sum(dx[:-1] * dx[1:] < 0)
        if len(dx) > 1 else 0
    )

    return {
        "mean": safe_float(np.mean(x)),
        "std": safe_float(np.std(x)),
        "variance": safe_float(np.var(x)),
        "median": safe_float(np.median(x)),
        "min": safe_float(np.min(x)),
        "max": safe_float(np.max(x)),
        "range": safe_float(np.ptp(x)),
        "q10": safe_float(np.percentile(x, 10)),
        "q25": safe_float(np.percentile(x, 25)),
        "q75": safe_float(np.percentile(x, 75)),
        "q90": safe_float(np.percentile(x, 90)),
        "iqr": safe_float(
            np.percentile(x, 75) -
            np.percentile(x, 25)
        ),
        "rms": safe_float(
            np.sqrt(np.mean(x ** 2))
        ),
        "mav": safe_float(
            np.mean(np.abs(x))
        ),
        "energy": safe_float(
            np.mean(x ** 2)
        ),
        "skewness": safe_float(skew(x)),
        "kurtosis": safe_float(kurtosis(x)),
        "waveform_length": safe_float(
            np.sum(np.abs(dx))
        ),
        "zero_crossings": safe_float(crossings),
        "slope_sign_changes": safe_float(slope_changes),
        "willison_amplitude": safe_float(
            np.sum(np.abs(dx) > 0.01)
        ),
    }


# ============================================================
# FFT / SPECTRAL FEATURES
# ============================================================

def spectral_features(x):

    x = sanitize_signal(x)
    x = x - np.mean(x)

    if np.std(x) < 1e-12:

        names = [
            "dominant_frequency",
            "spectral_centroid",
            "spectral_bandwidth",
            "spectral_entropy",
            "spectral_flatness",
            "spectral_rolloff",
            "spectral_flux",
            "band_power_0",
            "band_power_1",
            "band_power_2",
            "band_power_3",
        ]

        return {name: 0.0 for name in names}

    # Sampling frequency intentionally normalized to 1.
    # These frequencies are cycles/sample, NOT Hz.
    frequencies = np.fft.rfftfreq(
        len(x), d=1.0
    )

    fft_values = np.fft.rfft(x)

    power = np.abs(fft_values) ** 2

    total_power = np.sum(power) + 1e-12
    probability = power / total_power

    dominant_frequency = frequencies[
        np.argmax(power)
    ]

    centroid = np.sum(
        frequencies * probability
    )

    bandwidth = np.sqrt(
        np.sum(
            (frequencies - centroid) ** 2
            * probability
        )
    )

    entropy = -np.sum(
        probability * np.log(probability + 1e-12)
    )

    entropy /= np.log(len(probability) + 1e-12)

    geometric_mean = np.exp(
        np.mean(np.log(power + 1e-12))
    )

    arithmetic_mean = np.mean(power) + 1e-12

    flatness = geometric_mean / arithmetic_mean

    cumulative_power = np.cumsum(power)

    rolloff_idx = np.searchsorted(
        cumulative_power,
        0.85 * total_power,
    )

    rolloff = frequencies[
        min(rolloff_idx, len(frequencies) - 1)
    ]

    band_edges = [
        0.0, 0.05, 0.15, 0.30, 0.50
    ]

    band_powers = []

    for low, high in zip(
        band_edges[:-1],
        band_edges[1:],
    ):

        mask = (
            (frequencies >= low) &
            (frequencies < high)
        )

        band_powers.append(
            np.sum(power[mask]) / total_power
        )

    normalized_power = (
        power / (np.max(power) + 1e-12)
    )

    spectral_flux = (
        np.mean(np.diff(normalized_power) ** 2)
        if len(normalized_power) > 1 else 0.0
    )

    return {
        "dominant_frequency": safe_float(dominant_frequency),
        "spectral_centroid": safe_float(centroid),
        "spectral_bandwidth": safe_float(bandwidth),
        "spectral_entropy": safe_float(entropy),
        "spectral_flatness": safe_float(flatness),
        "spectral_rolloff": safe_float(rolloff),
        "spectral_flux": safe_float(spectral_flux),
        "band_power_0": safe_float(band_powers[0]),
        "band_power_1": safe_float(band_powers[1]),
        "band_power_2": safe_float(band_powers[2]),
        "band_power_3": safe_float(band_powers[3]),
    }


# ============================================================
# NONLINEAR FEATURES
# ============================================================

def sample_entropy(x, m=2, r_factor=0.2):

    x = sanitize_signal(x)

    if len(x) < 30:
        return 0.0

    tolerance = r_factor * np.std(x)

    if tolerance < 1e-12:
        return 0.0

    def count_matches(order):

        embedded = np.array([
            x[i:i + order]
            for i in range(len(x) - order + 1)
        ])

        tree = cKDTree(embedded)

        return len(
            tree.query_pairs(
                tolerance,
                p=np.inf,
            )
        )

    count_m = count_matches(m)
    count_m1 = count_matches(m + 1)

    if count_m == 0 or count_m1 == 0:
        return 0.0

    return safe_float(
        -np.log(count_m1 / count_m)
    )


def permutation_entropy(x, order=3, delay=1):

    x = sanitize_signal(x)

    n = len(x) - delay * (order - 1)

    if n <= 0:
        return 0.0

    patterns = {}

    for i in range(n):

        window = x[
            i:i + delay * order:delay
        ]

        pattern = tuple(np.argsort(window))

        patterns[pattern] = (
            patterns.get(pattern, 0) + 1
        )

    counts = np.array(
        list(patterns.values()),
        dtype=float,
    )

    probabilities = counts / np.sum(counts)

    entropy = -np.sum(
        probabilities *
        np.log(probabilities + 1e-12)
    )

    maximum_entropy = np.log(
        math.factorial(order)
    )

    return safe_float(
        entropy / maximum_entropy
    )


def higuchi_fd(x, kmax=HIGUCHI_KMAX):

    x = sanitize_signal(x)
    n = len(x)

    if n < 30:
        return 0.0

    lengths = []
    scales = []

    for k in range(1, min(kmax, n // 3) + 1):

        sub_lengths = []

        for m in range(k):

            indices = np.arange(m, n, k)

            if len(indices) < 2:
                continue

            differences = np.abs(
                np.diff(x[indices])
            )

            length = (
                np.sum(differences)
                * (n - 1)
                / ((len(indices) - 1) * k)
            )

            sub_lengths.append(length)

        if sub_lengths:

            lengths.append(
                np.mean(sub_lengths)
            )

            scales.append(1.0 / k)

    if len(lengths) < 2:
        return 0.0

    slope = np.polyfit(
        np.log(scales),
        np.log(np.maximum(lengths, 1e-12)),
        1,
    )[0]

    return safe_float(slope)


def dfa_alpha(x):

    x = sanitize_signal(x)

    if len(x) < 40:
        return 0.0

    y = np.cumsum(
        x - np.mean(x)
    )

    scales = np.unique(
        np.floor(
            np.logspace(
                np.log10(4),
                np.log10(max(5, len(x) // 4)),
                8,
            )
        ).astype(int)
    )

    used_scales = []
    fluctuations = []

    for scale in scales:

        segments = len(y) // scale

        if segments < 2:
            continue

        rms_values = []

        for i in range(segments):

            segment = y[
                i * scale:(i + 1) * scale
            ]

            t = np.arange(scale)

            coefficients = np.polyfit(
                t, segment, 1
            )

            trend = np.polyval(
                coefficients, t
            )

            rms_values.append(
                np.sqrt(
                    np.mean(
                        (segment - trend) ** 2
                    )
                )
            )

        used_scales.append(scale)
        fluctuations.append(
            np.mean(rms_values)
        )

    if len(fluctuations) < 2:
        return 0.0

    slope = np.polyfit(
        np.log(used_scales),
        np.log(
            np.maximum(fluctuations, 1e-12)
        ),
        1,
    )[0]

    return safe_float(slope)


def hjorth_parameters(x):

    x = sanitize_signal(x)

    dx = np.diff(x)
    ddx = np.diff(dx)

    activity = np.var(x)

    mobility = np.sqrt(
        np.var(dx) / (activity + 1e-12)
    )

    complexity = (
        np.sqrt(
            np.var(ddx) /
            (np.var(dx) + 1e-12)
        ) /
        (mobility + 1e-12)
    )

    return {
        "hjorth_activity": safe_float(activity),
        "hjorth_mobility": safe_float(mobility),
        "hjorth_complexity": safe_float(complexity),
    }


def nonlinear_features(x):

    x = downsample_signal(x)

    if len(x) >= 3:

        teager = (
            x[1:-1] ** 2 -
            x[:-2] * x[2:]
        )

        teager_energy = np.mean(
            np.abs(teager)
        )

    else:
        teager_energy = 0.0

    result = {
        "sample_entropy": sample_entropy(x),
        "permutation_entropy": permutation_entropy(x),
        "higuchi_fd": higuchi_fd(x),
        "dfa_alpha": dfa_alpha(x),
        "teager_kaiser_energy": safe_float(
            teager_energy
        ),
    }

    result.update(
        hjorth_parameters(x)
    )

    return result


# ============================================================
# TSA FEATURES
# ============================================================

def tsa_features(x):

    x = downsample_signal(
        sanitize_signal(x)
    )

    result = {}

    if len(x) < max(30, 2 * AR_LAGS + 5):

        for i in range(1, AR_LAGS + 1):
            result[f"acf_{i}"] = 0.0
            result[f"pacf_{i}"] = 0.0
            result[f"ar_{i}"] = 0.0

        return result

    x = x - np.mean(x)

    try:

        acf_values = acf(
            x,
            nlags=AR_LAGS,
            fft=True,
        )

        pacf_values = pacf(
            x,
            nlags=AR_LAGS,
            method="ywm",
        )

        for i in range(1, AR_LAGS + 1):

            result[f"acf_{i}"] = safe_float(
                acf_values[i]
            )

            result[f"pacf_{i}"] = safe_float(
                pacf_values[i]
            )

        target = x[AR_LAGS:]

        design = np.column_stack([
            x[
                AR_LAGS - lag - 1:
                len(x) - lag - 1
            ]
            for lag in range(AR_LAGS)
        ])

        coefficients = np.linalg.lstsq(
            design,
            target,
            rcond=None,
        )[0]

        for i, coefficient in enumerate(
            coefficients, 1
        ):

            result[f"ar_{i}"] = safe_float(
                coefficient
            )

    except Exception:

        for i in range(1, AR_LAGS + 1):
            result[f"acf_{i}"] = 0.0
            result[f"pacf_{i}"] = 0.0
            result[f"ar_{i}"] = 0.0

    return result


# ============================================================
# SIGNAL FEATURE EXTRACTION
# ============================================================

def extract_signal_features(x, prefix):

    x = sanitize_signal(x)

    if len(x) == 0:
        return {}

    features = {}

    families = {
        "time": time_domain_features(x),
        "fft": spectral_features(x),
        "nonlinear": nonlinear_features(x),
        "tsa": tsa_features(x),
    }

    for family, values in families.items():

        for name, value in values.items():

            features[
                f"{prefix}_{family}_{name}"
            ] = safe_float(value)

    return features


# ============================================================
# CROSS-CHANNEL FEATURES
# ============================================================

def cross_channel_features(signals):

    features = {}

    names = list(signals.keys())

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            name_a = names[i]
            name_b = names[j]

            a = signals[name_a]
            b = signals[name_b]

            length = min(
                len(a), len(b)
            )

            a = a[:length]
            b = b[:length]

            if (
                length < 3
                or np.std(a) < 1e-12
                or np.std(b) < 1e-12
            ):
                correlation = 0.0

            else:

                correlation = np.corrcoef(
                    a, b
                )[0, 1]

            features[
                f"corr_{name_a}_{name_b}"
            ] = safe_float(correlation)

    return features


# ============================================================
# ACTION EXTRACTION
# ============================================================

def extract_action(group):

    first = group.iloc[0]

    metadata = {
        "action_key": first["action_key"],
        "action_id": first.get("action_id"),
        "dataset_type": first["dataset_type"],
        "participant_id": first["participant_id"],
        "source_file": first["source_file"],
        "label": first.get("label"),
        "n_samples": len(group),
        "duration_t": safe_float(
            group["t"].max() -
            group["t"].min()
        ),
    }

    signals = {}

    for signal in SIGNALS:

        signals[signal] = (
            group[signal]
            .to_numpy(dtype=np.float64)
        )

    # Derived acceleration magnitude.
    signals["acc_magnitude"] = np.sqrt(
        signals["ax_centered"] ** 2 +
        signals["ay_centered"] ** 2 +
        signals["az_centered"] ** 2
    )

    # Derived angular velocity magnitude.
    signals["gyro_magnitude"] = np.sqrt(
        signals["gx_centered"] ** 2 +
        signals["gy_centered"] ** 2 +
        signals["gz_centered"] ** 2
    )

    # Approximate first differences (per sample).
    for name in [
        "acc_magnitude",
        "gyro_magnitude",
    ]:

        signals[f"{name}_derivative"] = np.diff(
            signals[name],
            prepend=signals[name][0],
        )

    features = {}

    for name, values in signals.items():

        features.update(
            extract_signal_features(
                values,
                name,
            )
        )

    # Pairwise correlation across the original 14 channels.
    features.update(
        cross_channel_features({
            name: signals[name]
            for name in SIGNALS
        })
    )

    return metadata | features


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    logger.info("=" * 70)
    logger.info("STAGE 05: FEATURE ENGINEERING")
    logger.info("=" * 70)

    con = duckdb.connect(
        str(DB_PATH)
    )

    columns = [
        "action_key",
        "action_id",
        "dataset_type",
        "participant_id",
        "source_file",
        "label",
        "t",
    ] + SIGNALS

    query = f"""
        SELECT {", ".join(columns)}
        FROM action_samples_processed
        ORDER BY action_key, sample_index
    """

    logger.info("Executing DuckDB query...")

    # Execute once; fetch_df_chunk is the compatible
    # DuckDB DataFrame streaming API.
    con.execute(query)

    feature_rows = []
    pending = pd.DataFrame()

    processed = 0

    def process_complete_groups(df):

        nonlocal processed

        if df.empty:
            return

        for _, group in df.groupby(
            "action_key",
            sort=False,
        ):

            feature_rows.append(
                extract_action(group)
            )

            processed += 1

            if processed % 25 == 0:

                logger.info(
                    "Processed %d actions",
                    processed,
                )

    logger.info("Beginning streaming extraction...")

    while True:

        # DuckDB returns a DataFrame chunk.
        current = con.fetch_df_chunk(
            BATCH_VECTORS
        )

        if current is None or current.empty:
            break

        # A single action can cross a batch boundary.
        if not pending.empty:

            current = pd.concat(
                [pending, current],
                ignore_index=True,
            )

        final_key = current[
            "action_key"
        ].iloc[-1]

        complete = current[
            current["action_key"] != final_key
        ]

        pending = current[
            current["action_key"] == final_key
        ].copy()

        process_complete_groups(
            complete
        )

        del current
        del complete

    # Process the final action.
    process_complete_groups(
        pending
    )

    con.close()

    logger.info(
        "Extraction finished: %d actions",
        processed,
    )

    if not feature_rows:
        raise RuntimeError(
            "No action features were extracted."
        )

    # ========================================================
    # BUILD FEATURE DATAFRAME
    # ========================================================

    logger.info("Building feature dataframe...")

    features = pd.DataFrame(
        feature_rows
    )

    metadata_columns = [
        "action_key",
        "action_id",
        "dataset_type",
        "participant_id",
        "source_file",
        "label",
        "n_samples",
        "duration_t",
    ]

    feature_columns = [
        col for col in features.columns
        if col not in metadata_columns
    ]

    features[feature_columns] = (
        features[feature_columns]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .fillna(0.0)
    )

    # ========================================================
    # SPLIT TRAIN / TEST
    # ========================================================

    train = features[
        features["dataset_type"] == "train"
    ].copy()

    test = features[
        features["dataset_type"] == "test"
    ].copy()

    logger.info(
        "Training actions: %d",
        len(train),
    )

    logger.info(
        "Test actions: %d",
        len(test),
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    assert len(train) == 2099, (
        f"Expected 2099 train actions, got {len(train)}"
    )

    assert len(test) == 348, (
        f"Expected 348 test actions, got {len(test)}"
    )

    assert train["action_key"].is_unique
    assert test["action_key"].is_unique

    assert set(train["action_key"]).isdisjoint(
        set(test["action_key"])
    )

    assert not train[feature_columns].isna().any().any()
    assert not test[feature_columns].isna().any().any()

    # ========================================================
    # EXPORT
    # ========================================================

    logger.info("Exporting Parquet files...")

    train.to_parquet(
        TRAIN_OUTPUT,
        index=False,
        compression="zstd",
    )

    test.to_parquet(
        TEST_OUTPUT,
        index=False,
        compression="zstd",
    )

    # ========================================================
    # FEATURE SUMMARY
    # ========================================================

    summary = pd.DataFrame([

        {
            "dataset": "train",
            "actions": len(train),
            "features": len(feature_columns),
            "missing_values": int(
                train[feature_columns]
                .isna()
                .sum()
                .sum()
            ),
            "output": str(TRAIN_OUTPUT),
        },

        {
            "dataset": "test",
            "actions": len(test),
            "features": len(feature_columns),
            "missing_values": int(
                test[feature_columns]
                .isna()
                .sum()
                .sum()
            ),
            "output": str(TEST_OUTPUT),
        },

    ])

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    # ========================================================
    # FEATURE FAMILY COUNTS
    # ========================================================

    family_counts = {
        "time": sum("_time_" in c for c in feature_columns),
        "fft": sum("_fft_" in c for c in feature_columns),
        "nonlinear": sum("_nonlinear_" in c for c in feature_columns),
        "tsa": sum("_tsa_" in c for c in feature_columns),
        "cross_channel": sum(c.startswith("corr_") for c in feature_columns),
    }

    # ========================================================
    # MLFLOW
    # ========================================================

    try:

        import mlflow

        mlflow.set_experiment(
            "Aura_EMG_Feature_Engineering"
        )

        with mlflow.start_run(
            run_name="Stage_05_Signal_Features"
        ):

            mlflow.log_param(
                "nonlinear_max_points",
                NONLINEAR_MAX_POINTS,
            )

            mlflow.log_param(
                "ar_lags",
                AR_LAGS,
            )

            mlflow.log_param(
                "higuchi_kmax",
                HIGUCHI_KMAX,
            )

            mlflow.log_param(
                "feature_families",
                "time_fft_nonlinear_tsa_cross_channel",
            )

            mlflow.log_metric(
                "train_actions",
                len(train),
            )

            mlflow.log_metric(
                "test_actions",
                len(test),
            )

            mlflow.log_metric(
                "feature_count",
                len(feature_columns),
            )

            mlflow.log_artifact(
                str(SUMMARY_OUTPUT)
            )

    except ImportError:

        logger.warning(
            "MLflow is not installed. Skipping tracking."
        )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 70)
    print("STAGE 05: FEATURE ENGINEERING COMPLETED")
    print("=" * 70)

    print("\nDATASET SUMMARY")
    print(summary.to_string(index=False))

    print("\nFEATURE FAMILY COUNTS")

    for family, count in family_counts.items():

        print(
            f"{family:20s}: {count}"
        )

    print(
        f"\nTotal features: {len(feature_columns)}"
    )

    print(
        f"Training actions: {len(train)}"
    )

    print(
        f"Test actions: {len(test)}"
    )

    print("\nOUTPUT FILES")

    print(TRAIN_OUTPUT)
    print(TEST_OUTPUT)
    print(SUMMARY_OUTPUT)

    print("=" * 70)


if __name__ == "__main__":
    main()
