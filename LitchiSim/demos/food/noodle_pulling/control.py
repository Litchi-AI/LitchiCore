"""Pull, gather, hand off the ends, and pick up the solved fold."""

import numpy as np

from .physics import Strand, norm


def smooth(value):
    u = np.clip(value, 0., 1.)
    return u*u*(3.-2.*u)


class Pulling:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dt = cfg['sim']['dt']
        self.floor = cfg['scene']['worktop_m']
        self.motion = cfg['motion']
        span = self.motion['initial_span_m']
        self.hands = np.array([[-span/2, 0., self.motion['pull_height_m']],
                               [span/2, 0., self.motion['pull_height_m']]])
        self.strand = Strand(cfg['dough'], *self.hands)
        self.held = [np.array([0]), np.array([self.strand.n])]
        self.offsets = [np.zeros((1, 3)), np.zeros((1, 3))]
        self.packed = [value.copy() for value in self.offsets]
        self.events = []
        self.samples = []
        self.folds = 0
        self.time = 0.
        self.phase = 'pull'
        self.phase_time = 0.
        self.start = self.hands.copy()
        self.duration = (self.motion['pull_s']+self.motion['hold_s']
            + self.motion['folds']*sum(self.motion[key] for key in
                ('gather_s','settle_s','catch_s','pull_s','hold_s')) + self.motion['display_s'])

    def _next(self, phase):
        self.phase = phase
        self.phase_time = 0.
        self.start = self.hands.copy()

    def _capture(self, hand, ids):
        q = self.strand.q
        self.held[hand] = ids
        self.offsets[hand] = q[ids]-self.hands[hand]
        radius = self.strand.radii()
        node_radius = .5*(np.r_[radius, radius[-1]]+np.r_[radius[0], radius])
        order = np.argsort(q[ids, 2], kind='stable')
        r = node_radius[ids[order]]
        height = np.r_[0., np.cumsum(1.07*(r[:-1]+r[1:]))]
        packed = np.zeros_like(self.offsets[hand])
        packed[order, 2] = height-.5*(height[0]+height[-1])
        self.packed[hand] = packed

    def _start_fold(self):
        ids = np.sort(np.concatenate(self.held))
        self.bights = (ids[:-1]+ids[1:])//2
        self.gather = np.asarray(self.motion['gather_points_m'])
        self._next('gather')

    def _control(self, t):
        if self.phase == 'pull':
            u = smooth(t/self.motion['pull_s'])
            span, z = self.motion['pull_span_m'], self.motion['pull_height_m']
            target = np.array([[-span/2, 0., z], [span/2, 0., z]])
            self.hands[:] = self.start+(target-self.start)*u
            return u
        if self.phase == 'gather':
            u = smooth(t/self.motion['gather_s'])
            self.hands[:] = self.start+(self.gather-self.start)*u
        elif self.phase == 'catch':
            u = smooth(t/self.motion['catch_s'])
            centre = self.strand.q[self.bights].mean(axis=0)
            self.hands[1] = self.start[1]+u*(centre-self.start[1])
        return 0.

    def _transition(self):
        if self.phase == 'pull':
            self.offsets = [o.copy() for o in self.packed]
            self.samples.append(self.measure())
            self._next('hold')
        elif self.phase == 'hold':
            if self.folds < self.motion['folds']:
                self._start_fold()
            else:
                self._next('display')
        elif self.phase == 'gather':
            self._next('settle')
        elif self.phase == 'settle':
            q = self.strand.q
            ends = np.sort(np.concatenate(self.held))
            extent = float(norm(q[ends]-self.hands[0]).max())
            if extent > self.motion['handoff_reach_m']:
                raise RuntimeError(f'ends escaped the handoff at t={self.time:.2f}s ({extent:.3f} m)')
            self._capture(0, ends)
            self.held[1] = np.empty(0, dtype=int)
            self.offsets[1] = self.packed[1] = np.empty((0, 3))
            self.handoff_extent = extent
            self._next('catch')
        elif self.phase == 'catch':
            extent = float(norm(self.strand.q[self.bights]-self.hands[1]).max())
            if extent > self.motion['catch_reach_m']:
                raise RuntimeError(f'fold missed the catching jaw at t={self.time:.2f}s ({extent:.3f} m)')
            self._capture(1, self.bights)
            self.folds += 1
            self.events.append(dict(time_s=self.time, strands=len(self.held[0])+len(self.held[1])-1,
                handoff_extent_m=self.handoff_extent, catch_extent_m=extent))
            self._next('pull')

    def step(self):
        substeps = self.cfg['sim']['substeps']
        dt = self.dt/substeps
        for _ in range(substeps):
            self.phase_time += dt
            self.time += dt
            u = self._control(self.phase_time)
            indices = np.concatenate(self.held)
            points = np.vstack([p+(1-u)*old+u*new
                for p,old,new in zip(self.hands,self.offsets,self.packed)])
            self.strand.step(dt, indices, points, self.floor)
            if self.phase != 'display' and self.phase_time+1e-9 >= self.motion[self.phase+'_s']:
                self._transition()

    def jaw_half_gap(self, hand):
        if not len(self.held[hand]):
            return .027
        r = self.strand.radii()
        ids = self.held[hand]
        width = abs(self.strand.q[ids, 1]-self.hands[hand, 1])
        return float(np.clip((width+r[np.minimum(ids, len(r)-1)]).max(), .002, .050))

    def measure(self):
        s = self.strand
        length = norm(np.diff(s.q, axis=0))
        radius = s.radii()
        grips = np.sort(np.concatenate(self.held))
        ranges = [(a+(b-a)//5, b-(b-a)//5) for a, b in zip(grips[:-1], grips[1:])]
        diameter = [2*float(np.median(radius[a:b])) for a, b in ranges]
        return dict(time_s=self.time, phase=self.phase, folds=self.folds, strands=len(diameter),
            material_length_m=float(length.sum()), diameter_mm=[1000*d for d in diameter],
            volume_cm3=float((np.pi*radius*radius*length).sum()*1e6),
            grip_error_m=s.max_grip_error, grip_span_m=float(norm(self.hands[1]-self.hands[0])))

    def cross_section(self):
        q = self.strand.q
        indices = np.flatnonzero((q[:-1, 0] < 0) != (q[1:, 0] < 0))
        delta = q[indices+1]-q[indices]
        centre = q[indices]-delta*(q[indices, 0]/delta[:, 0])[:, None]
        radius = self.strand.radii()[indices]
        i, j = np.triu_indices(len(indices), k=1)
        gap = norm(centre[i]-centre[j])-radius[i]-radius[j]
        return len(indices), float(gap.min(initial=0.))

    def verify(self):
        result = self.measure()
        expected = 2**self.motion['folds']
        checks = dict(finite=bool(np.isfinite(self.strand.q).all() and np.isfinite(self.strand.v).all()),
            volume=abs(result['volume_cm3']-self.strand.initial_volume*1e6) < .01,
            grip=result['grip_error_m'] < 1e-8)
        if self.time+.02 >= self.duration:
            crossings, gap = self.cross_section()
            result.update(midplane_strands=crossings, midplane_gap_m=gap)
            checks.update(folds=[e['strands'] for e in self.events] == [2**i for i in range(1,self.motion['folds']+1)],
                thin=result['strands'] == expected and max(result['diameter_mm']) < self.motion['max_diameter_mm'],
                span=result['grip_span_m'] >= self.motion['pull_span_m']*.98,
                separation=crossings == expected and gap > -.0025)
        result.update(checks=checks, fold_events=self.events, pull_samples=self.samples)
        if not all(checks.values()):
            raise RuntimeError(f'noodle pulling failed: {result}')
        return result
