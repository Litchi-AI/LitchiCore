"""Optional raw-particle equilibrium checks for the upright receiving cup."""
from __future__ import annotations

import numpy as np


def equilibrium_options(cfg):
    options = cfg.get('verification', {}).get('water_equilibrium')
    if options is None:
        return None
    if not isinstance(options, dict) or set(options) != {'core_radius_m', 'window_s'}:
        raise ValueError('water_equilibrium requires core_radius_m and window_s')
    spacing = float(cfg['particles']['grid_spacing'])
    core, window = float(options['core_radius_m']), float(options['window_s'])
    if (not np.isfinite([spacing, core, window]).all() or spacing <= 0
            or core < 6*spacing or window < .5
            or core + spacing > (cfg['cups']['collision']['inner_radius_bottom']
                                - cfg['cups']['collision'].get('particle_clearance', 0.))):
        raise ValueError('water equilibrium needs a populated core clear of the wall and >=0.5s')
    return dict(core_radius_m=core, window_s=window, spacing_m=spacing,
                max_speed_p95_m_s=.05, max_height_range_m=2*spacing,
                max_plane_rms_m=spacing, max_tilt_deg=2., max_radial_difference_m=spacing)


def measure_equilibrium(local_points, relative_velocity, options):
    """Use raw column maxima at fixed phases; never smooth the measured surface."""
    q, v = np.asarray(local_points), np.asarray(relative_velocity)
    if q.ndim != 2 or q.shape[1:] != (3,) or v.shape != q.shape or not len(q):
        raise ValueError('equilibrium requires nonempty receiving-cup particles and velocities')
    if not np.isfinite(q).all() or not np.isfinite(v).all():
        raise ValueError('nonfinite equilibrium observation')
    core, spacing = options['core_radius_m'], options['spacing_m']
    columns = []
    for width, phase in ((2*spacing, 0.), (2*spacing, .5), (3*spacing, 0.)):
        indices = np.floor(q[:, :2]/width-phase).astype(int)
        radius = int(np.ceil(core/width))+1
        tops, centers, unresolved = [], [], 0
        for ix in range(-radius, radius+1):
            for iy in range(-radius, radius+1):
                center = (np.array([ix, iy])+phase+.5)*width
                if np.linalg.norm(center) > core:
                    continue
                z = q[np.all(indices == (ix, iy), axis=1), 2]
                if len(z) < 3:
                    unresolved += 1
                else:
                    tops.append(float(z.max()))
                    centers.append(center)
        row = dict(width_m=width, phase=phase, populated_columns=len(tops),
                   unresolved_columns=unresolved)
        if len(tops) >= 3:
            x = np.column_stack([np.asarray(centers), np.ones(len(tops))])
            plane = np.linalg.lstsq(x, tops, rcond=None)[0]
            row.update(height_range_m=float(np.ptp(np.quantile(tops, [.05, .95]))),
                plane_rms_m=float(np.sqrt(np.mean((np.asarray(tops)-x@plane)**2))),
                tilt_deg=float(np.degrees(np.arctan(np.linalg.norm(plane[:2])))))
        columns.append(row)
    r = np.linalg.norm(q[:, :2], axis=1)
    center = q[r < core*4/9, 2]
    annulus = q[(r >= core*7/9) & (r < core), 2]
    radial = (float(abs(np.quantile(center, .95)-np.quantile(annulus, .95)))
              if len(center) >= 3 and len(annulus) >= 3 else None)
    return dict(speed_p95_m_s=float(np.quantile(np.linalg.norm(v, axis=1), .95)),
                radial_difference_m=radial, columns=columns)


def check_equilibrium(samples, options, *, end_time_s):
    """Check an entire final quiet window, retaining unresolved observations."""
    times = np.array([row['time_s'] for row in samples])
    errors = []
    if (len(times) < 6 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or np.max(np.diff(times), initial=0.) > .100001
            or not np.isclose(times[-1], end_time_s)
            or times[-1]-times[0] < options['window_s']-1e-6):
        errors.append('incomplete equilibrium observation window')
    for sample in samples:
        if (not np.isfinite(sample['speed_p95_m_s'])
                or sample['speed_p95_m_s'] > options['max_speed_p95_m_s']):
            errors.append('receiving pool is still moving')
        radial = sample['radial_difference_m']
        if radial is None or not np.isfinite(radial) or radial > options['max_radial_difference_m']:
            errors.append('persistent radial bowl/dome or unresolved radial profile')
        spacing = options['spacing_m']
        expected_columns = {(2*spacing, 0.), (2*spacing, .5), (3*spacing, 0.)}
        actual_columns = [(row['width_m'], row['phase']) for row in sample['columns']]
        if len(actual_columns) != 3 or set(actual_columns) != expected_columns:
            errors.append('incomplete column widths or phases')
        for row in sample['columns']:
            if row['unresolved_columns'] or row['populated_columns'] < 3:
                errors.append('missing or underpopulated receiving-pool column')
                continue
            for metric, limit in (('height_range_m', 'max_height_range_m'),
                                  ('plane_rms_m', 'max_plane_rms_m'),
                                  ('tilt_deg', 'max_tilt_deg')):
                if not np.isfinite(row[metric]) or row[metric] > options[limit]:
                    errors.append('receiving free surface exceeds '+metric)
    errors = sorted(set(errors))
    return dict(status='failed' if errors else 'passed', options=options, errors=errors,
                observations=samples,
                boundary='Finite particle equilibrium screen; no mesh, smoothing, density or continuum-convergence claim')
