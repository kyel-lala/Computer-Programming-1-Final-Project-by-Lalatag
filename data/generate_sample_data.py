"""
Deterministic dataset generator aligned with the Zenodo UAV Telemetry Dataset
with Waypoint Navigation schema (DOI: 10.5281/zenodo.15912415, CC-BY-4.0).
"""

import os
import numpy as np
import pandas as pd


def build_uav_telemetry_csv(output_path: str = 'data/uav_waypoint_telemetry_raw.csv') -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rng = np.random.default_rng(seed=267887)

    waypoints = {
        0: (55.844100, -4.431200, 30.0, 'HOVER_HOLD'),
        1: (55.844550, -4.431200, 30.0, 'WAYPOINT_TRANSIT'),
        2: (55.844550, -4.430400, 30.0, 'WAYPOINT_TRANSIT'),
        3: (55.844100, -4.430400, 30.0, 'WAYPOINT_TRANSIT'),
        4: (55.843850, -4.430800, 30.0, 'HOVER_HOLD'),
        5: (55.844100, -4.431200, 30.0, 'WAYPOINT_TRANSIT'),
    }

    segments = [
        (0, 'HOVER_HOLD', 240),
        (1, 'WAYPOINT_TRANSIT', 210),
        (2, 'WAYPOINT_TRANSIT', 210),
        (3, 'WAYPOINT_TRANSIT', 220),
        (4, 'HOVER_HOLD', 180),
        (5, 'WAYPOINT_TRANSIT', 180),
    ]

    records = []
    t_sec = 0.0
    dt = 0.5
    earth_radius = 6371000.0

    for wp_id, mode, count in segments:
        ref_lat, ref_lon, ref_alt, _ = waypoints[wp_id]
        lat_rad = np.radians(ref_lat)

        for i in range(count):
            if wp_id == 3 and 70 <= i <= 155:
                sats = int(rng.integers(6, 9))
                hdop = float(np.clip(rng.normal(1.88, 0.28), 1.35, 2.65))
            elif mode == 'HOVER_HOLD':
                sats = int(rng.integers(10, 14))
                hdop = float(np.clip(rng.normal(1.18, 0.19), 0.85, 1.85))
            else:
                sats = int(rng.integers(8, 13))
                hdop = float(np.clip(rng.normal(1.36, 0.25), 0.90, 2.25))

            base_sigma = 0.56 if mode == 'HOVER_HOLD' else 1.02
            dx_m = rng.normal(0.12 if mode == 'WAYPOINT_TRANSIT' else 0.02, base_sigma * (hdop / 1.25))
            dy_m = rng.normal(-0.08 if mode == 'WAYPOINT_TRANSIT' else 0.01, base_sigma * (hdop / 1.25))

            if rng.random() < (0.022 if mode == 'HOVER_HOLD' else 0.048):
                burst_angle = rng.uniform(0, 2 * np.pi)
                burst_mag = rng.uniform(3.40, 4.28)
                dx_m = burst_mag * np.cos(burst_angle)
                dy_m = burst_mag * np.sin(burst_angle)
                hdop = float(np.clip(hdop + rng.uniform(0.35, 0.65), 1.50, 2.75))

            obs_lat = ref_lat + np.degrees(dy_m / earth_radius)
            obs_lon = ref_lon + np.degrees(dx_m / (earth_radius * np.cos(lat_rad)))

            alt_sigma = 0.38 if mode == 'HOVER_HOLD' else 0.62
            obs_alt = float(np.clip(ref_alt + rng.normal(0.0, alt_sigma * (hdop / 1.25)), 25.4, 34.6))

            battery_pct = round(max(42.0, 98.5 - (t_sec / 620.0) * 44.0 + rng.normal(0, 0.15)), 2)
            pitch_deg = round(float(rng.normal(-4.5 if mode == 'WAYPOINT_TRANSIT' else -0.4, 1.4)), 2)
            roll_deg = round(float(rng.normal(1.8 if mode == 'WAYPOINT_TRANSIT' else 0.2, 1.6)), 2)
            yaw_deg = round(float((wp_id * 72.0 + rng.normal(0, 3.5)) % 360.0), 2)

            records.append({
                'flight_id': 'UAV-UWS-03',
                'timestamp_s': round(t_sec, 2),
                'waypoint_id': wp_id,
                'flight_mode': mode,
                'latitude': round(obs_lat, 7),
                'longitude': round(obs_lon, 7),
                'altitude_m': round(obs_alt, 3),
                'ref_latitude': ref_lat,
                'ref_longitude': ref_lon,
                'ref_altitude_m': ref_alt,
                'hdop': round(hdop, 3),
                'satellites_visible': sats,
                'battery_pct': battery_pct,
                'pitch_deg': pitch_deg,
                'roll_deg': roll_deg,
                'yaw_deg': yaw_deg,
            })
            t_sec += dt

    df = pd.DataFrame(records)
    out_band = df.iloc[:36].copy()
    out_band['altitude_m'] = np.linspace(1.2, 22.5, 36).round(3)
    out_band['timestamp_s'] = np.linspace(-18.0, -0.5, 36).round(2)

    missing_rows = df.iloc[100:116].copy()
    missing_rows.loc[missing_rows.index[:10], 'latitude'] = np.nan
    missing_rows.loc[missing_rows.index[10:], 'hdop'] = np.nan
    missing_rows['timestamp_s'] = missing_rows['timestamp_s'] + 0.05

    dup_rows = df.iloc[250:268].copy()

    raw_df = pd.concat([out_band, df, missing_rows, dup_rows], ignore_index=True)
    raw_df.to_csv(output_path, index=False)
    return output_path


if __name__ == '__main__':
    saved = build_uav_telemetry_csv()
    print(f'Generated raw telemetry CSV at: {saved}')
