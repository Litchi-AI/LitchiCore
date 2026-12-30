"""An extensible, volume-preserving material strand with finite-radius contact."""

import numpy as np
from scipy.linalg import solve_banded
from scipy.spatial import cKDTree


def norm(vector):
    return np.linalg.norm(vector, axis=-1)


def closest_segments(a, b, c, d):
    u, v, delta = b-a, d-c, a-c
    uu, vv = (u*u).sum(1), (v*v).sum(1)
    uv, ud, vd = (u*v).sum(1), (u*delta).sum(1), (v*delta).sum(1)
    det = uu*vv-uv*uv
    s = np.clip(np.divide(uv*vd-vv*ud, det, out=np.zeros_like(det), where=det>1e-18), 0, 1)
    t = (uv*s+vd)/np.maximum(vv, 1e-12)
    outside = (t < 0) | (t > 1)
    t = np.clip(t, 0, 1)
    s[outside] = np.clip(((uv*t-ud)/np.maximum(uu, 1e-12))[outside], 0, 1)
    return s, t, delta+s[:, None]*u-t[:, None]*v


class Strand:
    def __init__(self, cfg, nodes, segment_radii, *, floor_velocity_retention=0.7, radial_compression=False):
        """Start from rest at the supplied world-space nodes and radii (metres)."""
        self.radial_compression = radial_compression
        self.cfg = cfg
        if any(not np.isfinite(cfg[k]) or cfg[k] <= 0 for k in ('density_kg_m3', 'young_pa')):
            raise ValueError("density and Young's modulus must be finite and positive")
        if cfg['iterations'] < 1 or min(cfg['yield_strain'], cfg['flow_s'], cfg['damping_s']) < 0:
            raise ValueError("invalid strand iteration count, yield strain, flow or damping")
        self.q = np.array(nodes, dtype=float, copy=True)
        if self.q.ndim != 2 or self.q.shape[1] != 3 or len(self.q) < 2 or not np.isfinite(self.q).all():
            raise ValueError("a strand needs at least two finite 3D nodes")
        self.n = len(self.q) - 1
        self.v = np.zeros_like(self.q)
        self.rest = norm(np.diff(self.q, axis=0))
        self.initial_rest = self.rest.copy()
        r = np.asarray(segment_radii, dtype=float)
        if r.shape != (self.n,) or not np.isfinite(r).all() or np.any(r <= 0) or np.any(self.rest <= 0):
            raise ValueError("each segment needs positive length and radius")
        if not 0 <= floor_velocity_retention <= 1:
            raise ValueError("floor velocity retention must be between zero and one")
        self.floor_velocity_retention = floor_velocity_retention
        self.volume = np.pi*r*r*self.rest
        mass = self.volume*cfg['density_kg_m3']
        self.mass = .5*(np.r_[mass, 0]+np.r_[0, mass])
        self.initial_volume = float(self.volume.sum())
        self.max_grip_error = 0.

    def radii(self):
        return np.sqrt(self.volume/(np.pi*np.maximum(norm(np.diff(self.q, axis=0)), 1e-8)))

    def elastic_step(self, q, target, free, stiffness):
        """Take a projected Newton step on the implicit axial spring energy."""
        delta = np.diff(q, axis=0)
        length = np.maximum(norm(delta), 1e-8)
        direction = delta/length[:, None]
        strain = length-self.rest

        # Retain the transverse stiffness under tension. Under compression
        # that term is negative, so project it out to get a descent direction.
        identity = np.eye(3)
        axial = direction[:, :, None]*direction[:, None, :]
        transverse = np.maximum(0., strain)/length
        blocks = stiffness[:, None, None]*(axial+transverse[:, None, None]*(identity-axial))
        force = (stiffness*strain)[:, None]*direction
        distance = q-target
        gradient = self.mass[:, None]*distance
        gradient[:-1] -= force
        gradient[1:] += force
        gradient[~free] = 0.

        diagonal = self.mass[:, None, None]*identity
        diagonal[:-1] += blocks
        diagonal[1:] += blocks
        diagonal[~free] = identity
        blocks[~(free[:-1] & free[1:])] = 0.

        # Only adjacent nodes couple. Pack the 3x3 blocks in scalar bands.
        matrix = np.zeros((11, q.size))
        node_start = 3*np.arange(len(q))
        for row in range(3):
            for col in range(3):
                band = 5+row-col
                matrix[band, node_start+col] = diagonal[:, row, col]
                matrix[band-3, node_start[1:]+col] = -blocks[:, row, col]
                matrix[band+3, node_start[:-1]+col] = -blocks[:, row, col]
        change = solve_banded((5, 5), matrix, -gradient.ravel(), check_finite=False).reshape(q.shape)

        # Check the full nonlinear energy before accepting the correction.
        edge_change = np.diff(change, axis=0)
        energy = self.mass @ (distance*distance).sum(1) + stiffness @ (strain*strain)
        for scale in (1., .5, .25, .125, .0625):
            trial_strain = norm(delta+scale*edge_change)-self.rest
            trial_distance = distance+scale*change
            trial_energy = (self.mass @ (trial_distance*trial_distance).sum(1)
                + stiffness @ (trial_strain*trial_strain))
            if trial_energy <= energy:
                q += scale*change
                return

    def contact(self, q, inverse_mass, radius, radial=None):
        edges = np.diff(q, axis=0)
        lengths = norm(edges)
        mid = .5*(q[:-1]+q[1:])
        pairs = cKDTree(mid).query_pairs(float((lengths+2*radius).max()), output_type='ndarray')
        if not len(pairs):
            return
        i, j = pairs.T
        r = radius[i]+radius[j]
        arc = np.cumsum(lengths)-.5*lengths
        valid = (j-i > 2) & ((arc[j]-arc[i]) > 1.6*r+.5*(lengths[i]+lengths[j]))
        valid &= norm(mid[i]-mid[j]) < r+.5*(lengths[i]+lengths[j])
        i, j, r = i[valid], j[valid], r[valid]
        if not len(i):
            return
        s, t, normal = closest_segments(q[i], q[i+1], q[j], q[j+1])
        distance = norm(normal)
        if radial is not None:
            # For coincident centrelines recover the incoming normal at the
            # same material points. Do not silently discard an overlap.
            close = (distance < r) & (distance <= 1e-8)
            if close.any():
                a, b = i[close], j[close]
                prev = (self.q[a] - self.q[b]
                        + s[close, None]*(self.q[a+1] - self.q[a])
                        - t[close, None]*(self.q[b+1] - self.q[b]))
                magnitude = norm(prev)
                if (magnitude <= 1e-8).any():
                    raise RuntimeError("coincident strands without an incoming contact normal")
                normal[close] = prev / magnitude[:, None]
            hit = distance < r
        else:
            hit = (distance < r) & (distance > 1e-8)
        if not hit.any():
            return
        i, j, r, s, t, normal, distance = (value[hit] for value in (i, j, r, s, t, normal, distance))
        indices = np.column_stack((i, i+1, j, j+1))
        blend = np.column_stack((1-s, s, t-1, -t))
        inverse = inverse_mass[indices]
        denominator = (inverse*blend**2).sum(1)
        if radial is not None:
            denominator += radial[i] + radial[j]
        correction = .75*(r-distance)/np.maximum(denominator, 1e-8)
        moves = (inverse*blend*correction[:, None])[:, :, None]*(normal/np.where(distance > 1e-8, distance, 1.)[:, None])[:, None]
        shift = np.zeros_like(q)
        np.add.at(shift, indices.ravel(), moves.reshape(-1, 3))
        contacts = np.bincount(indices.ravel(), minlength=len(q))
        q += shift/np.maximum(1, np.sqrt(contacts))[:, None]

    def step(self, dt, grip_ids, grip_points, floor):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("strand timestep must be finite and positive")
        previous = self.q
        q = previous+self.v*dt
        q[:, 2] -= 9.81*dt*dt
        q[1:-1] += self.cfg['bending']*(previous[:-2]+previous[2:]-2*previous[1:-1])
        q[grip_ids] = grip_points
        inverse_mass = 1/self.mass
        inverse_mass[grip_ids] = 0
        free = inverse_mass > 0
        radius = self.radii()
        node_radius = .5*(np.r_[radius, radius[-1]]+np.r_[radius[0], radius])
        # Strain hardening limits runaway necking where the grips carry the
        # weight of the rest of the strand.
        hardening = (self.rest/self.initial_rest)**2.25
        compliance = self.rest**2/(self.cfg['young_pa']*hardening*self.volume*dt*dt)
        stiffness = 1/compliance
        radial = None
        if self.radial_compression:
            lengths = np.maximum(norm(np.diff(previous, axis=0)), 1e-8)
            radial = 1 / (self.cfg['young_pa'] * dt * dt * lengths)
        target = q.copy()
        for _ in range(self.cfg['iterations']):
            self.elastic_step(q, target, free, stiffness)
            before_contact = q.copy()
            self.contact(q, inverse_mass, radius, radial)
            q[free, 2] = np.maximum(q[free, 2], floor+node_radius[free])
            # Keep each contact correction in the inertial target so the
            # following elastic iteration does not pull it back into contact.
            target += q-before_contact
        self.v = (q-previous)*(np.exp(-self.cfg['damping_s']*dt)/dt)
        floor_contact = free & (q[:, 2] <= floor+node_radius+1e-6)
        self.v[floor_contact, :2] *= self.floor_velocity_retention
        self.q = q
        length = norm(np.diff(q, axis=0))
        excess = np.maximum(0., length-(1+self.cfg['yield_strain'])*self.rest)
        self.rest += (1-np.exp(-self.cfg['flow_s']*dt))*excess
        self.max_grip_error = max(self.max_grip_error, float(norm(q[grip_ids]-grip_points).max(initial=0)))
