"""Deterministic walk, turn and wave reference; SI, Z-up, radians."""
from __future__ import annotations

import math
import numpy as np


def smooth(value):
    s = float(np.clip(value, 0., 1.))
    return s*s*s*(10+s*(-15+6*s))


class Behavior:
    def __init__(self, human, distance=1.6):
        if not np.isfinite(distance) or not 0 < distance <= 3.:
            raise ValueError('task.distance must be in (0, 3] metres')
        self.human = human
        self.distance = float(distance)
        self.start_y = .8
        self.height = human.pelvis_height

    @staticmethod
    def phase(t):
        if t < .8: return 'stand'
        if t < 4.8: return 'walk'
        if t < 5.8: return 'turn'
        if t < 8.4: return 'wave'
        return 'stand_finished'

    def sample(self, t):
        q = np.zeros(69, dtype=np.float32)
        walk_time = float(np.clip(t-.8, 0., 4.))
        progress = walk_time/4.
        # Integrate a ramped speed analytically: smooth starts and stops.
        ease = progress - math.sin(2*math.pi*progress)/(2*math.pi)
        q[:3] = (0., self.start_y-self.distance*ease, self.height)
        q[5] = .55*smooth((t-4.8)/1.)
        body = q[6:].reshape(21, 3)
        body[16-1, 2] = -1.32
        body[17-1, 2] = 1.32
        body[18-1, 1] = -.12
        body[19-1, 1] = .12
        envelope = math.sin(math.pi*progress)**2
        speed = self.distance/4.*(1-math.cos(2*math.pi*progress))
        cycle = walk_time/.9
        for side, hip, knee, ankle in ((0, 1, 4, 7), (.5, 2, 5, 8)):
            phase = (cycle+side) % 1.
            stance = .62
            stride = speed*.9*stance
            if phase < stance:
                forward = stride*(.5-phase/stance)
                lift = 0.
            else:
                s = (phase-stance)/(1-stance)
                forward = stride*(-.5+smooth(s))
                lift = .075*math.sin(math.pi*s)**2*envelope
            j = self.human.joints
            l1 = np.linalg.norm(j[knee]-j[hip])
            l2 = np.linalg.norm(j[ankle]-j[knee])
            # Ankle height follows the rest mesh's sole, with clearance in swing.
            vertical = -(j[ankle, 2]-j[hip, 2])-.018-lift
            reach = min(math.hypot(vertical, forward), (l1+l2)*.999)
            bend = math.acos(np.clip((reach*reach-l1*l1-l2*l2)/(2*l1*l2), -1., 1.))
            thigh = math.atan2(-forward, vertical)-math.atan2(l2*math.sin(bend), l1+l2*math.cos(bend))
            body[hip-1, 0] = thigh
            body[knee-1, 0] = bend
            body[ankle-1, 0] = -thigh-bend
        arm_swing = .22*envelope*math.sin(2*math.pi*cycle)
        body[16-1, 1] += arm_swing
        body[17-1, 1] += arm_swing
        wave = smooth((t-5.8)/.45)*(1-smooth((t-8.0)/.4))
        body[17-1, 2] = 1.32*(1-wave)+.12*wave
        body[19-1, 2] = -1.85*wave
        body[21-1, 2] = .32*math.sin(2*math.pi*2.*max(t-6.2, 0))*wave
        body[15-1, 1] = -.12*wave
        return q
