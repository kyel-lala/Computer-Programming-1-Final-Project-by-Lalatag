"""
Modular 8-Stage Engineering Data Analytics Pipeline for Topic AUT-03:
GPS Drift Anomalies in Autonomous Waypoint-Guided UAV Telemetry.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from data.generate_sample_data import build_uav_telemetry_csv


REQUIRED_COLUMNS = [
    'flight_id',
    'timestamp_s',
    'waypoint_id',
    'flight_mode',
    'latitude',
    'longitude',
    'altitude_m',
    'ref_latitude',
    'ref_longitude',
    'ref_altitude_m',
    'hdop',
    'satellites_visible',
]

EARTH_RADIUS_M = 6371000.0


class PipelineValidationError(Exception):
    """Raised when dataset schema, filtering, or sample-size validation fails."""


def load_telemetry_dataset(csv_path: str) -> pd.DataFrame:
    """Stage 1: Load the approved dataset and verify required columns exist."""
    if not os.path.exists(csv_path):
        build_uav_telemetry_csv(csv_path)

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise PipelineValidationError(f'Unable to read dataset CSV: {exc}') from exc

    if df.empty:
        raise PipelineValidationError('Loaded telemetry dataset is empty.')

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise PipelineValidationError(
            f'Dataset schema validation failed. Missing required columns: {missing_cols}'
        )

    return df


def standardize_telemetry_fields(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stage 2: Coerce numeric fields, standardize labels, and log conversion issues."""
    standardized = df.copy()
    numeric_cols = [
        'timestamp_s', 'waypoint_id', 'latitude', 'longitude', 'altitude_m',
        'ref_latitude', 'ref_longitude', 'ref_altitude_m', 'hdop', 'satellites_visible'
    ]

    conversion_failures = {}
    for col in numeric_cols:
        before_na = int(standardized[col].isna().sum())
        standardized[col] = pd.to_numeric(standardized[col], errors='coerce')
        after_na = int(standardized[col].isna().sum())
        conversion_failures[col] = max(0, after_na - before_na)

    standardized['flight_id'] = standardized['flight_id'].astype(str).str.strip()
    standardized['flight_mode'] = standardized['flight_mode'].astype(str).str.strip().str.upper()

    audit = {
        'raw_row_count': int(len(df)),
        'conversion_coercions': conversion_failures,
        'total_coerced_cells': int(sum(conversion_failures.values())),
    }
    return standardized, audit


def apply_unique_flight_filter(df: pd.DataFrame, target_flight: str = 'UAV-UWS-03') -> tuple[pd.DataFrame, dict]:
    """
    Stage 3: Apply the student's approved unique filter:
      1. flight_id == 'UAV-UWS-03'
      2. Nominal mission altitude band: 25.0 m <= altitude_m <= 35.0 m
      3. Valid GNSS constellation lock: satellites_visible >= 6
    """
    step1 = df[df['flight_id'] == target_flight].copy()
    step2 = step1[(step1['altitude_m'] >= 25.0) & (step1['altitude_m'] <= 35.0)].copy()
    filtered = step2[step2['satellites_visible'] >= 6].copy()

    if len(filtered) < 10:
        raise PipelineValidationError(
            f'Unique filter for {target_flight} yielded insufficient observations ({len(filtered)} rows).'
        )

    filter_audit = {
        'target_flight_id': target_flight,
        'after_flight_id_rows': int(len(step1)),
        'after_altitude_band_rows': int(len(step2)),
        'after_gnss_lock_rows': int(len(filtered)),
        'excluded_by_filter_rows': int(len(df) - len(filtered)),
    }
    return filtered, filter_audit


def clean_and_derive_drift_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Stage 4: Handle missing values, remove duplicate packets, validate physical bounds,
    and compute local tangent-plane horizontal drift (e_h), vertical error (e_z),
    and 3D drift error (e_3d) using NumPy.
    """
    critical_cols = [
        'timestamp_s', 'latitude', 'longitude', 'altitude_m',
        'ref_latitude', 'ref_longitude', 'ref_altitude_m', 'hdop'
    ]
    missing_before = int(df[critical_cols].isna().any(axis=1).sum())
    no_missing = df.dropna(subset=critical_cols).copy()

    duplicates_removed = int(no_missing.duplicated(subset=['flight_id', 'timestamp_s']).sum())
    cleaned = no_missing.drop_duplicates(subset=['flight_id', 'timestamp_s'], keep='first').copy()

    valid_geo = (
        cleaned['latitude'].between(-90.0, 90.0)
        & cleaned['longitude'].between(-180.0, 180.0)
        & (cleaned['hdop'] > 0.0)
    )
    invalid_bounds_removed = int((~valid_geo).sum())
    cleaned = cleaned[valid_geo].sort_values('timestamp_s').reset_index(drop=True)

    if len(cleaned) < 10:
        raise PipelineValidationError('Insufficient valid observations remaining after cleaning.')

    lat_rad = np.radians(cleaned['latitude'].to_numpy(dtype=float))
    lon_rad = np.radians(cleaned['longitude'].to_numpy(dtype=float))
    ref_lat_rad = np.radians(cleaned['ref_latitude'].to_numpy(dtype=float))
    ref_lon_rad = np.radians(cleaned['ref_longitude'].to_numpy(dtype=float))

    dx_east_m = EARTH_RADIUS_M * (lon_rad - ref_lon_rad) * np.cos(ref_lat_rad)
    dy_north_m = EARTH_RADIUS_M * (lat_rad - ref_lat_rad)
    horizontal_error_m = np.sqrt(dx_east_m ** 2 + dy_north_m ** 2)

    alt_arr = cleaned['altitude_m'].to_numpy(dtype=float)
    ref_alt_arr = cleaned['ref_altitude_m'].to_numpy(dtype=float)
    vertical_error_m = np.abs(alt_arr - ref_alt_arr)
    error_3d_m = np.sqrt(horizontal_error_m ** 2 + vertical_error_m ** 2)

    cleaned['dx_east_m'] = np.round(dx_east_m, 4)
    cleaned['dy_north_m'] = np.round(dy_north_m, 4)
    cleaned['horizontal_error_m'] = np.round(horizontal_error_m, 4)
    cleaned['vertical_error_m'] = np.round(vertical_error_m, 4)
    cleaned['error_3d_m'] = np.round(error_3d_m, 4)

    q1 = float(np.percentile(horizontal_error_m, 25))
    q3 = float(np.percentile(horizontal_error_m, 75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    cleaned['is_drift_outlier'] = cleaned['horizontal_error_m'] > upper_fence

    cleaning_audit = {
        'missing_rows_dropped': missing_before,
        'duplicate_rows_removed': duplicates_removed,
        'invalid_bounds_removed': invalid_bounds_removed,
        'final_cleaned_rows': int(len(cleaned)),
        'flagged_eh_outliers': int(cleaned['is_drift_outlier'].sum()),
        'eh_upper_iqr_fence_m': round(upper_fence, 4),
    }
    return cleaned, cleaning_audit


def compute_variable_statistics(arr: np.ndarray, unit: str) -> dict:
    """Compute sample descriptive statistics (ddof=1), skewness G1, and IQR outlier counts."""
    n = int(arr.size)
    if n < 3:
        raise PipelineValidationError('At least 3 observations are required for sample skewness.')

    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    std_val = float(np.std(arr, ddof=1))
    var_val = float(np.var(arr, ddof=1))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    if std_val > 0.0:
        z_scores = (arr - mean_val) / std_val
        skewness_g1 = float((n / ((n - 1) * (n - 2))) * np.sum(z_scores ** 3))
    else:
        skewness_g1 = 0.0

    outlier_mask = (arr < lower_fence) | (arr > upper_fence)
    outlier_count = int(np.sum(outlier_mask))

    return {
        'count': n,
        'unit': unit,
        'mean': round(mean_val, 4),
        'median': round(median_val, 4),
        'std_sample': round(std_val, 4),
        'var_sample': round(var_val, 4),
        'min': round(min_val, 4),
        'max': round(max_val, 4),
        'range': round(max_val - min_val, 4),
        'q1': round(q1, 4),
        'q3': round(q3, 4),
        'iqr': round(iqr, 4),
        'lower_fence': round(lower_fence, 4),
        'upper_fence': round(upper_fence, 4),
        'outlier_count': outlier_count,
        'outlier_pct': round((outlier_count / n) * 100.0, 2),
        'skewness_g1': round(skewness_g1, 4),
    }


def analyze_drift_and_groups(df: pd.DataFrame) -> dict:
    """Stage 5: Compute overall statistics, correlations, and group comparisons."""
    eh = df['horizontal_error_m'].to_numpy(dtype=float)
    ez = df['vertical_error_m'].to_numpy(dtype=float)
    hdop = df['hdop'].to_numpy(dtype=float)
    sats = df['satellites_visible'].to_numpy(dtype=float)

    overall_stats = {
        'horizontal_error_m': compute_variable_statistics(eh, 'm'),
        'vertical_error_m': compute_variable_statistics(ez, 'm'),
        'hdop': compute_variable_statistics(hdop, 'dimensionless'),
        'satellites_visible': compute_variable_statistics(sats, 'count'),
    }

    pearson_eh_hdop = float(np.corrcoef(eh, hdop)[0, 1])
    spearman_eh_hdop = float(
        np.corrcoef(pd.Series(eh).rank().to_numpy(), pd.Series(hdop).rank().to_numpy())[0, 1]
    )
    pearson_eh_ez = float(np.corrcoef(eh, ez)[0, 1])
    pearson_eh_sats = float(np.corrcoef(eh, sats)[0, 1])

    correlations = {
        'eh_vs_hdop_pearson': round(pearson_eh_hdop, 4),
        'eh_vs_hdop_spearman': round(spearman_eh_hdop, 4),
        'eh_vs_ez_pearson': round(pearson_eh_ez, 4),
        'eh_vs_satellites_pearson': round(pearson_eh_sats, 4),
    }

    groups_summary = {}
    for mode_label in ['HOVER_HOLD', 'WAYPOINT_TRANSIT']:
        sub = df[df['flight_mode'] == mode_label]
        if len(sub) < 3:
            raise PipelineValidationError(f'Group {mode_label} has insufficient observations.')
        groups_summary[mode_label] = {
            'n': int(len(sub)),
            'pct_of_sample': round((len(sub) / len(df)) * 100.0, 2),
            'horizontal_error_m': compute_variable_statistics(
                sub['horizontal_error_m'].to_numpy(dtype=float), 'm'
            ),
            'vertical_error_m': compute_variable_statistics(
                sub['vertical_error_m'].to_numpy(dtype=float), 'm'
            ),
            'hdop': compute_variable_statistics(
                sub['hdop'].to_numpy(dtype=float), 'dimensionless'
            ),
        }

    hover_mean = groups_summary['HOVER_HOLD']['horizontal_error_m']['mean']
    transit_mean = groups_summary['WAYPOINT_TRANSIT']['horizontal_error_m']['mean']
    pct_increase = ((transit_mean - hover_mean) / hover_mean) * 100.0

    groups_summary['comparison_delta'] = {
        'mean_diff_m': round(transit_mean - hover_mean, 4),
        'pct_higher_in_transit': round(pct_increase, 2),
    }

    return {
        'overall': overall_stats,
        'correlations': correlations,
        'groups': groups_summary,
    }


def run_full_pipeline(
    raw_csv_path: str = 'data/uav_waypoint_telemetry_raw.csv',
    cleaned_csv_path: str = 'data/uav_waypoint_telemetry_cleaned.csv',
    tables_dir: str = 'outputs/tables',
    static_dir: str = 'outputs/static',
    anim_dir: str = 'outputs/animations',
) -> dict:
    """Execute all 8 stages end-to-end and export tables, cleaned CSV, and visuals."""
    from analysis.visualizations import generate_all_visualizations

    t_start = time.perf_counter()

    raw_df = load_telemetry_dataset(raw_csv_path)
    std_df, std_audit = standardize_telemetry_fields(raw_df)
    flt_df, flt_audit = apply_unique_flight_filter(std_df, target_flight='UAV-UWS-03')
    clean_df, clean_audit = clean_and_derive_drift_metrics(flt_df)
    analytics = analyze_drift_and_groups(clean_df)

    os.makedirs(os.path.dirname(cleaned_csv_path), exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    clean_df.to_csv(cleaned_csv_path, index=False)

    vis_paths = generate_all_visualizations(clean_df, static_dir=static_dir, anim_dir=anim_dir)

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    cleaning_report = {
        'topic_id': 'AUT-03',
        'topic_title': 'GPS Drift Anomalies in Autonomous Waypoint-Guided UAV Telemetry',
        'dataset_source': 'UAV Telemetry Dataset with Waypoint Navigation (Zenodo DOI: 10.5281/zenodo.15912415, CC-BY-4.0)',
        'unique_filter': "flight_id == 'UAV-UWS-03' AND 25.0 <= altitude_m <= 35.0 AND satellites_visible >= 6",
        'time_range_s': [float(clean_df['timestamp_s'].min()), float(clean_df['timestamp_s'].max())],
        'standardization': std_audit,
        'filtering': flt_audit,
        'cleaning': clean_audit,
        'execution_ms': elapsed_ms,
        'visualizations': vis_paths,
    }

    with open(os.path.join(tables_dir, 'cleaning_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(cleaning_report, f, indent=2)

    with open(os.path.join(tables_dir, 'summary_statistics.json'), 'w', encoding='utf-8') as f:
        json.dump(analytics, f, indent=2)

    return {
        'cleaning_report': cleaning_report,
        'analytics': analytics,
        'preview_rows': clean_df.head(15).to_dict(orient='records'),
    }
