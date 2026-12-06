"""
Generates the 3 required static Matplotlib PNG charts and 2 required
interactive Plotly HTML animations (with Play/Pause controls and fixed scales).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go


def create_static_position_scatter(df: pd.DataFrame, out_path: str) -> str:
    """Static Graph 1: 2D Local Tangent-Plane Position Drift Scatter."""
    fig, ax = plt.subplots(figsize=(8.5, 6.2), dpi=160)

    hover = df[df['flight_mode'] == 'HOVER_HOLD']
    transit = df[df['flight_mode'] == 'WAYPOINT_TRANSIT']

    ax.scatter(
        transit['dx_east_m'], transit['dy_north_m'],
        c='#f97316', alpha=0.52, s=22, edgecolors='none',
        label=f'Waypoint Transit (n = {len(transit)})'
    )
    ax.scatter(
        hover['dx_east_m'], hover['dy_north_m'],
        c='#0ea5e9', alpha=0.68, s=24, edgecolors='none',
        label=f'Stationary Hover Hold (n = {len(hover)})'
    )

    theta = np.linspace(0, 2 * np.pi, 300)
    r_1s = float(np.mean(df['horizontal_error_m']))
    r_2s = float(np.percentile(df['horizontal_error_m'], 95))
    ax.plot(r_1s * np.cos(theta), r_1s * np.sin(theta), '--', color='#1e293b', lw=1.3,
            label=f'Mean Drift Radius ({r_1s:.2f} m)')
    ax.plot(r_2s * np.cos(theta), r_2s * np.sin(theta), ':', color='#dc2626', lw=1.5,
            label=f'95th Percentile Containment ({r_2s:.2f} m)')

    ax.scatter([0], [0], marker='+', s=160, c='#111827', linewidths=2.2, zorder=6, label='Reference Waypoint (0, 0)')
    ax.axhline(0, color='#94a3b8', lw=0.8, alpha=0.6)
    ax.axvline(0, color='#94a3b8', lw=0.8, alpha=0.6)

    ax.set_title('Local Tangent-Plane GPS Position Drift Around Programmed Waypoints (UAV-UWS-03)', fontsize=11.5, fontweight='bold')
    ax.set_xlabel('East Position Offset Δx (m)', fontsize=10)
    ax.set_ylabel('North Position Offset Δy (m)', fontsize=10)
    ax.set_xlim(-4.6, 4.6)
    ax.set_ylim(-4.6, 4.6)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def create_static_error_distribution(df: pd.DataFrame, out_path: str) -> str:
    """Static Graph 2: Comparative Boxplot & Histogram Distribution of Horizontal Drift Error e_h."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=160)

    hover_eh = df[df['flight_mode'] == 'HOVER_HOLD']['horizontal_error_m'].to_numpy()
    transit_eh = df[df['flight_mode'] == 'WAYPOINT_TRANSIT']['horizontal_error_m'].to_numpy()

    bp = ax1.boxplot(
        [hover_eh, transit_eh],
        tick_labels=['Hover Hold\n(n = 420)', 'Waypoint Transit\n(n = 820)'],
        patch_artist=True,
        widths=0.45,
        flierprops=dict(marker='o', markerfacecolor='#dc2626', markersize=4, alpha=0.6)
    )
    for patch, color in zip(bp['boxes'], ['#38bdf8', '#fb923c']):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    q1_all = np.percentile(df['horizontal_error_m'], 25)
    q3_all = np.percentile(df['horizontal_error_m'], 75)
    upper_fence = q3_all + 1.5 * (q3_all - q1_all)
    ax1.axhline(upper_fence, color='#dc2626', linestyle='--', lw=1.2,
                label=f'Global 1.5×IQR Fence ({upper_fence:.2f} m)')
    ax1.set_title('Horizontal Drift Spread by Flight Mode', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Horizontal Position Drift Error e_h (m)', fontsize=10)
    ax1.grid(True, axis='y', linestyle='--', alpha=0.35)
    ax1.legend(loc='upper left', fontsize=8.5)

    bins = np.linspace(0, 4.5, 28)
    ax2.hist(hover_eh, bins=bins, density=True, alpha=0.62, color='#0284c7', label='Hover Hold')
    ax2.hist(transit_eh, bins=bins, density=True, alpha=0.55, color='#ea580c', label='Waypoint Transit')
    ax2.axvline(np.mean(hover_eh), color='#0369a1', linestyle='--', lw=1.4,
                label=f'Hover Mean ({np.mean(hover_eh):.2f} m)')
    ax2.axvline(np.mean(transit_eh), color='#c2410c', linestyle='--', lw=1.4,
                label=f'Transit Mean ({np.mean(transit_eh):.2f} m)')
    ax2.set_title('Probability Density of Radial Drift Error', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Horizontal Position Drift Error e_h (m)', fontsize=10)
    ax2.set_ylabel('Probability Density (1/m)', fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(loc='upper right', fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def create_static_correlation_heatmap(df: pd.DataFrame, out_path: str) -> str:
    """Static Graph 3: Multivariate Telemetry Correlation Matrix Heatmap."""
    cols = ['horizontal_error_m', 'vertical_error_m', 'error_3d_m', 'hdop', 'satellites_visible', 'altitude_m']
    labels = [
        'Horiz. Drift e_h (m)',
        'Vert. Drift e_z (m)',
        '3D Drift e_3D (m)',
        'HDOP (unitless)',
        'Visible SVs (count)',
        'Altitude AGL (m)'
    ]
    corr_matrix = np.corrcoef(df[cols].to_numpy(dtype=float), rowvar=False)

    fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=160)
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1.0, vmax=1.0)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_matrix[i, j]
            text_color = 'white' if abs(val) > 0.55 else '#0f172a'
            ax.text(j, i, f'{val:.3f}', ha='center', va='center', color=text_color, fontsize=8.8, fontweight='bold')

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Pearson Correlation Coefficient (r)', fontsize=9.5)
    ax.set_title('Pearson Correlation Matrix of GNSS Geometry & Drift Metrics (N = 1,240)', fontsize=11, fontweight='bold')

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def create_animation_waypoint_trajectory(df: pd.DataFrame, out_path: str) -> str:
    """Animation 1 (Plotly HTML): Time-Progressed UAV Waypoint Trajectory & Drift Envelope."""
    step_df = df.iloc[::5].copy().reset_index(drop=True)
    max_t = float(step_df['timestamp_s'].max())
    time_steps = np.arange(20.0, max_t + 20.0, 20.0)

    lat_min, lat_max = float(df['latitude'].min() - 0.00012), float(df['latitude'].max() + 0.00012)
    lon_min, lon_max = float(df['longitude'].min() - 0.00018), float(df['longitude'].max() + 0.00018)
    wp_ref = df[['waypoint_id', 'ref_longitude', 'ref_latitude']].drop_duplicates().sort_values('waypoint_id')

    frames = []
    slider_steps = []
    for t_cut in time_steps:
        sub = step_df[step_df['timestamp_s'] <= t_cut]
        frame_name = f'{int(t_cut)}s'
        frames.append(
            go.Frame(
                name=frame_name,
                data=[
                    go.Scatter(
                        x=wp_ref['ref_longitude'], y=wp_ref['ref_latitude'],
                        mode='lines+markers+text',
                        text=[f'WP-{int(w)}' for w in wp_ref['waypoint_id']],
                        textposition='top center',
                        line=dict(color='#334155', width=2, dash='dash'),
                        marker=dict(size=10, color='#0f172a', symbol='diamond'),
                        name='Programmed Reference Path'
                    ),
                    go.Scatter(
                        x=sub['longitude'], y=sub['latitude'],
                        mode='markers+lines',
                        line=dict(color='rgba(14,165,233,0.45)', width=1.5),
                        marker=dict(
                            size=7, color=sub['horizontal_error_m'], colorscale='Turbo',
                            cmin=0.0, cmax=4.3, colorbar=dict(title='Drift e_h (m)'), showscale=True
                        ),
                        text=[
                            f"t={r.timestamp_s}s | WP-{int(r.waypoint_id)} ({r.flight_mode})<br>"
                            f"e_h={r.horizontal_error_m:.2f} m | HDOP={r.hdop:.2f}"
                            for r in sub.itertuples()
                        ],
                        hoverinfo='text',
                        name='Measured GPS Trajectory'
                    )
                ]
            )
        )
        slider_steps.append({
            'args': [[frame_name], {'frame': {'duration': 180, 'redraw': True}, 'mode': 'immediate'}],
            'label': frame_name,
            'method': 'animate'
        })

    first_sub = step_df[step_df['timestamp_s'] <= time_steps[0]]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=wp_ref['ref_longitude'], y=wp_ref['ref_latitude'],
                mode='lines+markers+text',
                text=[f'WP-{int(w)}' for w in wp_ref['waypoint_id']],
                textposition='top center',
                line=dict(color='#334155', width=2, dash='dash'),
                marker=dict(size=10, color='#0f172a', symbol='diamond'),
                name='Programmed Reference Path'
            ),
            go.Scatter(
                x=first_sub['longitude'], y=first_sub['latitude'],
                mode='markers+lines',
                line=dict(color='rgba(14,165,233,0.45)', width=1.5),
                marker=dict(
                    size=7, color=first_sub['horizontal_error_m'], colorscale='Turbo',
                    cmin=0.0, cmax=4.3, colorbar=dict(title='Drift e_h (m)'), showscale=True
                ),
                name='Measured GPS Trajectory'
            )
        ],
        frames=frames
    )

    fig.update_layout(
        title='Animation 1: Cumulative Waypoint Trajectory & Drift Progression (Frame: Elapsed Time s)',
        xaxis=dict(title='WGS84 Longitude (°E)', range=[lon_min, lon_max], tickformat='.5f'),
        yaxis=dict(title='WGS84 Latitude (°N)', range=[lat_min, lat_max], tickformat='.5f'),
        template='plotly_white',
        height=490,
        margin=dict(l=65, r=30, t=65, b=95),
        updatemenus=[{
            'type': 'buttons', 'showactive': False, 'y': -0.22, 'x': 0.0, 'xanchor': 'left',
            'buttons': [
                {'label': '▶ Play Mission', 'method': 'animate',
                 'args': [None, {'frame': {'duration': 220, 'redraw': True}, 'fromcurrent': True}]},
                {'label': '⏸ Pause', 'method': 'animate',
                 'args': [[None], {'frame': {'duration': 0, 'redraw': False}, 'mode': 'immediate'}]}
            ]
        }],
        sliders=[{
            'active': 0, 'y': -0.18, 'x': 0.24, 'len': 0.74,
            'currentvalue': {'prefix': 'Elapsed Flight Time: ', 'visible': True},
            'steps': slider_steps
        }]
    )

    fig.write_html(out_path, include_plotlyjs='cdn', full_html=True)
    return out_path


def create_animation_waypoint_drift_windows(df: pd.DataFrame, out_path: str) -> str:
    """Animation 2 (Plotly HTML): Waypoint-by-Waypoint Drift & HDOP Regime Progression."""
    waypoints = sorted(df['waypoint_id'].unique())
    frames = []
    slider_steps = []

    for wp in waypoints:
        sub = df[df['waypoint_id'] == wp]
        mode_lbl = sub['flight_mode'].iloc[0]
        frame_name = f'WP-{int(wp)}'
        frames.append(
            go.Frame(
                name=frame_name,
                data=[
                    go.Scatter(
                        x=sub['timestamp_s'], y=sub['horizontal_error_m'],
                        mode='lines+markers',
                        line=dict(color='#ea580c' if mode_lbl == 'WAYPOINT_TRANSIT' else '#0284c7', width=2),
                        marker=dict(size=6), name='Horizontal Drift e_h (m)'
                    ),
                    go.Scatter(
                        x=sub['timestamp_s'], y=sub['hdop'],
                        mode='lines', line=dict(color='#16a34a', width=2, dash='dot'),
                        name='HDOP (unitless)'
                    )
                ],
                layout=go.Layout(
                    title=f'Animation 2: Drift & HDOP Profile at {frame_name} ({mode_lbl}, n = {len(sub)})',
                    xaxis=dict(range=[float(sub['timestamp_s'].min()) - 2, float(sub['timestamp_s'].max()) + 2])
                )
            )
        )
        slider_steps.append({
            'args': [[frame_name], {'frame': {'duration': 500, 'redraw': True}, 'mode': 'immediate'}],
            'label': frame_name, 'method': 'animate'
        })

    first_wp = df[df['waypoint_id'] == waypoints[0]]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=first_wp['timestamp_s'], y=first_wp['horizontal_error_m'],
                mode='lines+markers', line=dict(color='#0284c7', width=2),
                marker=dict(size=6), name='Horizontal Drift e_h (m)'
            ),
            go.Scatter(
                x=first_wp['timestamp_s'], y=first_wp['hdop'],
                mode='lines', line=dict(color='#16a34a', width=2, dash='dot'),
                name='HDOP (unitless)'
            )
        ],
        frames=frames
    )

    fig.update_layout(
        title=f"Animation 2: Drift & HDOP Profile at WP-0 ({first_wp['flight_mode'].iloc[0]}, n = {len(first_wp)})",
        xaxis=dict(title='Elapsed Flight Time t (s)', range=[float(first_wp['timestamp_s'].min()) - 2, float(first_wp['timestamp_s'].max()) + 2]),
        yaxis=dict(title='Drift Error e_h (m) / HDOP', range=[0.0, 4.6]),
        template='plotly_white',
        height=470,
        margin=dict(l=65, r=30, t=65, b=95),
        updatemenus=[{
            'type': 'buttons', 'showactive': False, 'y': -0.22, 'x': 0.0, 'xanchor': 'left',
            'buttons': [
                {'label': '▶ Play Waypoints', 'method': 'animate',
                 'args': [None, {'frame': {'duration': 900, 'redraw': True}, 'fromcurrent': True}]},
                {'label': '⏸ Pause', 'method': 'animate',
                 'args': [[None], {'frame': {'duration': 0, 'redraw': False}, 'mode': 'immediate'}]}
            ]
        }],
        sliders=[{
            'active': 0, 'y': -0.18, 'x': 0.26, 'len': 0.72,
            'currentvalue': {'prefix': 'Mission Waypoint Stage: ', 'visible': True},
            'steps': slider_steps
        }]
    )

    fig.write_html(out_path, include_plotlyjs='cdn', full_html=True)
    return out_path


def generate_all_visualizations(df: pd.DataFrame, static_dir: str, anim_dir: str) -> dict:
    """Stage 6 Orchestrator: Produce all 3 static PNGs and 2 playable HTML animations."""
    os.makedirs(static_dir, exist_ok=True)
    os.makedirs(anim_dir, exist_ok=True)

    s1 = create_static_position_scatter(df, os.path.join(static_dir, 'fig1_position_scatter.png'))
    s2 = create_static_error_distribution(df, os.path.join(static_dir, 'fig2_error_distribution.png'))
    s3 = create_static_correlation_heatmap(df, os.path.join(static_dir, 'fig3_hdop_drift_heatmap.png'))
    a1 = create_animation_waypoint_trajectory(df, os.path.join(anim_dir, 'anim1_waypoint_trajectory.html'))
    a2 = create_animation_waypoint_drift_windows(df, os.path.join(anim_dir, 'anim2_cumulative_drift_window.html'))

    return {
        'static': {
            'position_scatter': os.path.basename(s1),
            'error_distribution': os.path.basename(s2),
            'correlation_heatmap': os.path.basename(s3),
        },
        'animations': {
            'waypoint_trajectory': os.path.basename(a1),
            'drift_windows': os.path.basename(a2),
        }
    }
