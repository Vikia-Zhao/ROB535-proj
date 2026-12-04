"""Vector plots from a saved MuJoCo trajectory and its time-aligned forecast."""

import gzip
import json

import numpy as np
from matplotlib.patches import Polygon, Rectangle


def draw_recorded_predictions(fig, root, width, height):
    folder = root / 'data/maneuvers/lane_change/23000/code-as-world'
    trace = np.genfromtxt(folder / 'trajectory.csv', delimiter=',', names=True)
    with gzip.open(folder / 'forecasts.json.gz', 'rt') as handle:
        record = next(item for item in json.load(handle) if abs(item['time'] - 4.0) < 1e-8)
    # This is a fresh prediction, not an older forecast retained at a later update.
    assert record['issued_at'] == record['prediction_issued_at'] == record['time'] == 4.0
    offsets = np.asarray(record['offsets'])
    centers = np.asarray(record['centers'])
    half_sizes = np.asarray(record['half_sizes'])
    mean = np.asarray(record['hypotheses']).mean(axis=0)
    index = int(np.flatnonzero(np.isclose(offsets, 2.0))[0])
    states = [trace[np.argmin(abs(trace['time'] - time))] for time in (4.0, 6.0)]
    assert all(abs(float(state['time']) - time) < 1e-8 for state, time in zip(states, (4.0, 6.0)))
    blue, purple, ink = '#087fa6', '#8653a2', '#16242e'

    def axes(x, y, w, h):
        result = fig.add_axes([x / width, (height - y - h) / height, w / width, h / height])
        result.tick_params(labelsize=22, colors=ink, pad=5)
        for edge in ('top', 'right'):
            result.spines[edge].set_visible(False)
        for edge in ('bottom', 'left'):
            result.spines[edge].set_color('#aab4ba')
        return result

    road = axes(160, 2900, 1035, 285)
    road.set_xlim(16, 53)
    road.set_ylim(-5.1, 5.1)
    road.set_aspect('equal', adjustable='box')
    road.add_patch(Rectangle((16, -4.5), 37, 9, facecolor='#f0f3f5', edgecolor='#c6cdd3', lw=1))
    road.axhline(0, color='#aab4ba', ls=(0, (7, 5)), lw=1.5)
    road.set_yticks([])
    road.set_xticks([20, 30, 40, 50])
    road.set_xlabel('Road position x (m)', fontsize=24, labelpad=7, color=ink)

    def car(center, yaw, color, filled=True):
        # Same 4.30 x 1.72 m vehicle footprint as the recorded simulator.
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        body = np.array([[-2.15, -.86], [2.15, -.86], [2.15, .86], [-2.15, .86]])
        road.add_patch(Polygon(body @ rotation.T + center, closed=True,
                               facecolor=color if filled else 'white', edgecolor=color,
                               linewidth=2.4, zorder=5))
        glass = np.array([[.8, -.65], [1.35, -.65], [1.35, .65], [.8, .65]])
        road.add_patch(Polygon(glass @ rotation.T + center, closed=True,
                               facecolor='white', edgecolor=color, lw=.8, zorder=6))

    # Every filled uncertainty region is for one declared time: 6 s.
    future = centers[index, 1]
    radius = half_sizes[index, 1]
    road.add_patch(Rectangle(future - radius, *(2 * radius), facecolor=purple,
                            edgecolor=purple, alpha=.23, lw=2, zorder=2))
    road.plot(mean[:index + 1, 1, 0], mean[:index + 1, 1, 1], '--', color=purple, lw=2.5, zorder=3)
    road.plot(*mean[index, 1], marker='o', ms=6, color=purple, zorder=4)
    segment = trace[(trace['time'] >= 4.0 - 1e-8) & (trace['time'] <= 6.0 + 1e-8)]
    road.plot(segment['x'], segment['y'], color=blue, lw=3.5, zorder=4)
    for state, filled in zip(states, (True, False)):
        car(np.array([state['x'], state['y']]), state['yaw'], blue, filled)
    car(centers[0, 1], 0, purple)
    car(centers[0, 0], 0, '#ce942f')
    label = dict(fontsize=21, ha='center', va='center', color=ink,
                 bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1.2), zorder=7)
    road.text(21.0, -4.15, 'Our car, 4 s', **label)
    road.text(22.0, 4.1, 'Traffic, 4 s', **label)
    road.text(31.7, 4.1, 'Our car, 6 s', **label)
    road.text(36.0, -4.15, 'Stopped', **label)
    road.text(44.5, 4.1, 'Occupancy, 6 s', **label)

    prediction = axes(235, 3345, 955, 140)
    mask = offsets <= 4.0 + 1e-8
    prediction.fill_between(offsets[mask], centers[mask, 1, 0] - half_sizes[mask, 1, 0],
                            centers[mask, 1, 0] + half_sizes[mask, 1, 0], color=purple, alpha=.23)
    prediction.plot(offsets[mask], mean[mask, 1, 0], '--', color=purple, lw=2.5)
    prediction.axvline(2, color='#aab4ba', lw=1, zorder=0)
    prediction.set_xlim(0, 4)
    prediction.set_xticks([0, 1, 2, 3, 4])
    prediction.set_yticks([20, 40, 60])
    prediction.set_ylabel('x (m)', fontsize=24, labelpad=9, color=ink)
    prediction.set_xlabel('Time after forecast (s)', fontsize=24, labelpad=6, color=ink)
    return {
        'episode': str(folder.relative_to(root)),
        'forecast_issue_s': 4.0,
        'occupancy_snapshot_s': 6.0,
        'ego_trace_interval_s': [4.0, 6.0],
        'prediction_chart_offsets_s': [0.0, 4.0],
        'ego_states': [{name: float(state[name]) for name in ('time', 'x', 'y', 'yaw')}
                       for state in states],
        'passing_car_occupancy_center_xy': future.tolist(),
        'passing_car_occupancy_half_sizes_xy': radius.tolist(),
        'source_files': ['trajectory.csv', 'forecasts.json.gz'],
    }
