"""Three compact road views from saved MuJoCo trajectories and traffic forecasts."""

import gzip
import json

import numpy as np
from matplotlib.patches import Polygon, Rectangle


def draw_recorded_predictions(fig, root, width, height):
    # Each view shows a declared interval from a completed held-out episode.
    # Aggregate outcomes in the poster still include the two failed runs.
    examples = [
        ('intersection', 23000, 6.6, 1.0, 1, (5, 90), (-8.7, 5.05)),
        ('lane_change', 23000, 4.0, 2.0, 1, (10, 60), (-4.25, 4.25)),
        ('overtaking', 23001, 6.0, 6.0, 0, (24, 82), (-4.25, 4.25)),
    ]
    blue, purple, ink = '#087fa6', '#8653a2', '#16242e'
    evidence = []
    for row, (kind, seed, issued, horizon, actor, xlim, ylim) in enumerate(examples):
        folder = root / f'data/maneuvers/{kind}/{seed}/code-as-world'
        trace = np.genfromtxt(folder / 'trajectory.csv', delimiter=',', names=True)
        with gzip.open(folder / 'forecasts.json.gz', 'rt') as handle:
            record = next(item for item in json.load(handle) if abs(item['time'] - issued) < 1e-8)
        assert all(abs(record[key] - issued) < 1e-8 for key in ('issued_at', 'prediction_issued_at'))
        assert json.loads((folder / 'metrics.json').read_text())['goal']
        offsets = np.asarray(record['offsets'])
        centers = np.asarray(record['centers'])
        half_sizes = np.asarray(record['half_sizes'])
        mean = np.asarray(record['hypotheses']).mean(axis=0)
        index = int(np.flatnonzero(np.isclose(offsets, horizon))[0])
        times = (issued, issued + horizon)
        states = [trace[np.argmin(abs(trace['time'] - t))] for t in times]
        assert all(abs(float(state['time']) - t) < 1e-8 for state, t in zip(states, times))

        top = (2935, 3157, 3379)[row]
        plot_height = 160
        # Retain equal x/y scales while making room for larger text.
        road = fig.add_axes([116 / width, (height - top - plot_height) / height,
                             1100 / width, plot_height / height])
        road.set_xlim(*xlim)
        road.set_ylim(*ylim)
        road.set_aspect('equal', adjustable='box')
        road.set_xticks([])
        road.set_yticks([])
        road.set_axis_off()
        road.add_patch(Rectangle((xlim[0], -4.5), xlim[1] - xlim[0], 9,
                                 facecolor='#f0f3f5', edgecolor='#c6cdd3', lw=1))
        if kind == 'intersection':
            road.add_patch(Rectangle((30.5, ylim[0]), 9, ylim[1] - ylim[0],
                                     facecolor='#f0f3f5', edgecolor='#c6cdd3', lw=1))
            road.plot([0, 30.5], [0, 0], '--', color='#aab4ba', lw=1)
            road.plot([39.5, 95], [0, 0], '--', color='#aab4ba', lw=1)
            road.plot([35, 35], [ylim[0], -4.5], '--', color='#aab4ba', lw=1)
            road.plot([35, 35], [4.5, ylim[1]], '--', color='#aab4ba', lw=1)
        else:
            road.axhline(0, color='#cba83d' if kind == 'overtaking' else '#aab4ba',
                         ls=(0, (7, 5)), lw=1.5)

        def car(center, yaw, color, filled=True):
            rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            body = np.array([[-2.15, -.86], [2.15, -.86], [2.15, .86], [-2.15, .86]])
            road.add_patch(Polygon(body @ rotation.T + center, closed=True,
                                   facecolor=color if filled else 'white', edgecolor=color,
                                   linewidth=2, zorder=5))
            glass = np.array([[.8, -.65], [1.35, -.65], [1.35, .65], [.8, .65]])
            road.add_patch(Polygon(glass @ rotation.T + center, closed=True,
                                   facecolor='white', edgecolor=color, lw=.8, zorder=6))

        # Purple occupancy always belongs to the end of this panel's interval.
        future, radius = centers[index, actor], half_sizes[index, actor]
        road.add_patch(Rectangle(future - radius, *(2 * radius), facecolor=purple,
                                edgecolor=purple, alpha=.23, lw=2, zorder=2))
        road.plot(mean[:index + 1, actor, 0], mean[:index + 1, actor, 1],
                  '--', color=purple, lw=2, zorder=3)
        road.plot(*mean[index, actor], marker='o', ms=4, color=purple, zorder=4)
        segment = trace[(trace['time'] >= times[0] - 1e-8) & (trace['time'] <= times[1] + 1e-8)]
        road.plot(segment['x'], segment['y'], color=blue, lw=3, zorder=4)
        for state, filled in zip(states, (True, False)):
            car(np.array([state['x'], state['y']]), state['yaw'], blue, filled)
        car(centers[0, actor], np.pi / 2 if kind == 'intersection' else 0, purple)
        if kind == 'lane_change':
            car(centers[0, 0], 0, '#ce942f')
        road.text(states[0]['x'] - (2 if kind == 'intersection' else 0), -4.0,
                  'Our car', fontsize=25.2, ha='center', va='center', color=blue,
                  bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1), zorder=7)
        evidence.append({
            'kind': kind, 'episode': str(folder.relative_to(root)),
            'forecast_issue_s': issued, 'occupancy_snapshot_s': times[1],
            'ego_trace_interval_s': list(times), 'traffic_actor_index': actor,
            'ego_states': [{name: float(state[name]) for name in ('time', 'x', 'y', 'yaw')}
                           for state in states],
            'occupancy_center_xy': future.tolist(),
            'occupancy_half_sizes_xy': radius.tolist(),
            'source_files': ['trajectory.csv', 'forecasts.json.gz', 'metrics.json'],
            'display_limits_xy': [list(xlim), list(ylim)],
            'display_points_per_metre': min(1100 / (xlim[1] - xlim[0]),
                                            plot_height / (ylim[1] - ylim[0])),
            'display_scale_vs_70e339d': (plot_height / (ylim[1] - ylim[0])) / (160 / (15 if kind == 'intersection' else 10.2)),
        })
    return evidence
