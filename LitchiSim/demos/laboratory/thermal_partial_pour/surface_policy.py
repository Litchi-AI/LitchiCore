"""Fixed policy. Surface-threshold baseline, not a learned bulk estimator."""
from dataclasses import dataclass
import math
import numpy as np


def actor_observation(observation, arm_q, previous_action):
    """Explicit allowlist; simulator depth, particle temperatures and metrics stay out."""
    return {'time_s':float(observation['metadata']['time_s']),
            'temperature_c':np.asarray(observation['temperature_c']).copy(),
            'valid':np.asarray(observation['valid'],dtype=bool).copy(),
            'arm_q_rad':np.concatenate([arm_q['left'],arm_q['right']]).copy(),
            'previous_action':np.asarray(previous_action).copy()}


@dataclass
class SurfaceFeedbackPolicy:
    target_temperature_c: float
    receiver_roi: tuple[int,int,int,int]  # y0,y1,x0,x1, fixed calibrated/provisional image ROI
    start_s: float = .4
    max_pour_duration_s: float = 6.
    minimum_valid_pixels: int = 16
    return_threshold_offset_c: float = 0.
    temperature_quantile: float | None = None
    sweep_action_amplitude: float = 0.
    sweep_frequency_hz: float = .5
    minimum_contrast_c: float | None = None

    def __post_init__(self):
        values=(self.target_temperature_c,self.start_s,self.max_pour_duration_s,self.return_threshold_offset_c,self.sweep_action_amplitude,self.sweep_frequency_hz)
        if not all(math.isfinite(v) for v in values) or self.start_s<0 or self.max_pour_duration_s<=0 or not 0<=self.sweep_action_amplitude<=1 or self.sweep_frequency_hz<=0:
            raise ValueError('surface-policy parameters are invalid')
        if type(self.minimum_valid_pixels) is not int or self.minimum_valid_pixels<=0:
            raise ValueError('minimum valid pixels must be a positive integer')
        if self.minimum_contrast_c is not None and (
            not math.isfinite(self.minimum_contrast_c) or self.minimum_contrast_c <= 0
        ):
            raise ValueError("minimum thermal contrast must be finite and positive")
        if (self.temperature_quantile is not None
                and (not math.isfinite(self.temperature_quantile)
                     or not 0.0 <= self.temperature_quantile <= 1.0)):
            raise ValueError('temperature_quantile must lie in [0,1] when configured')
        if len(self.receiver_roi)!=4 or any(type(v) is not int for v in self.receiver_roi):
            raise ValueError('receiver ROI needs four integer image bounds')
        self.reset()

    def reset(self):
        self.returning = False
        self.last_time_s = None
        self.last_decision = None
        self.return_cause = None
        self.return_started_s = None
        self.pour_started = False

    @staticmethod
    def _time_reached(time_s, boundary_s):
        # One-nanosecond tolerance removes accumulated clock roundoff, not a
        # policy-period delay or an independently tunable task threshold.
        return time_s >= boundary_s or math.isclose(
            time_s, boundary_s, rel_tol=0., abs_tol=1e-9
        )

    def act(self, observation):
        t = float(observation["time_s"])
        temp = np.asarray(observation["temperature_c"])
        mask = np.asarray(observation["valid"], dtype=bool)
        if (not math.isfinite(t) or t < 0
                or self.last_time_s is not None and t <= self.last_time_s):
            raise ValueError("policy observation times must strictly increase")
        if temp.ndim != 2 or temp.shape != mask.shape or not np.isfinite(temp[mask]).all():
            raise ValueError("surface image must have finite valid pixels and a matching mask")
        y0, y1, x0, x1 = self.receiver_roi
        if not 0 <= y0 < y1 <= temp.shape[0] or not 0 <= x0 < x1 <= temp.shape[1]:
            raise ValueError("receiver ROI lies outside image")
        valid = mask[y0:y1, x0:x1]
        values = temp[y0:y1, x0:x1][valid]
        count = int(values.size)
        contrast_count = None
        if self.minimum_contrast_c is not None:
            # An immediate surround provides a deployable ambient reference. A
            # finite sample alone says nothing about visibility of the receiver.
            margin = 3
            top, bottom = max(0, y0-margin), min(temp.shape[0], y1+margin)
            left, right = max(0, x0-margin), min(temp.shape[1], x1+margin)
            ring = mask[top:bottom, left:right].copy()
            ring[y0-top:y1-top, x0-left:x1-left] = False
            ambient = temp[top:bottom, left:right][ring]
            contrast_count = 0
            if ambient.size >= self.minimum_valid_pixels:
                contrast_count = int(np.count_nonzero(
                    np.abs(values-np.median(ambient)) >= self.minimum_contrast_c
                ))
        mean = float(values.mean()) if count else None
        statistic = (
            mean if self.temperature_quantile is None or not count else
            float(np.quantile(values, self.temperature_quantile))
        )
        threshold = self.target_temperature_c + self.return_threshold_offset_c
        enough_pixels = count >= self.minimum_valid_pixels
        visible = contrast_count is None or contrast_count >= self.minimum_valid_pixels
        threshold_reached = enough_pixels and visible and statistic >= threshold
        start_reached = self._time_reached(t, self.start_s)
        deadline_reached = self._time_reached(t, self.start_s + self.max_pour_duration_s)

        if self.returning:
            trigger = "return_latched"
            action = [-1., 0., 0.]
        elif deadline_reached:
            trigger = "deadline"
            self.returning = True
            self.return_cause = "deadline"
            self.return_started_s = t
            action = [-1., 0., 0.]
        elif not start_reached:
            trigger = "start_hold"
            action = [0., 0., 0.]
        elif not visible and self.pour_started:
            trigger = "thermal_contrast_lost"
            self.returning = True
            self.return_cause = trigger
            self.return_started_s = t
            action = [-1., 0., 0.]
        elif not visible:
            trigger = "insufficient_thermal_contrast"
            action = [0., 0., 0.]
        elif not enough_pixels:
            trigger = "insufficient_surface"
            action = [0., 0., 0.]
        elif threshold_reached:
            trigger = "surface_threshold"
            self.returning = True
            self.return_cause = "surface_threshold"
            self.return_started_s = t
            action = [-1., 0., 0.]
        else:
            trigger = "pour"
            self.pour_started = True
            sweep = self.sweep_action_amplitude * math.sin(
                2 * math.pi * self.sweep_frequency_hz * max(0., t - self.start_s)
            )
            action = [1., 0., sweep]
        self.last_time_s = t
        self.last_decision = {
            "observation_time_s": t,
            "trigger": trigger,
            "roi_valid_pixels": count,
            "roi_contrast_pixels": contrast_count,
            "roi_mean_temperature_c": mean,
            "roi_temperature_c": statistic,
            "roi_temperature_statistic": (
                "mean" if self.temperature_quantile is None
                else f"quantile_{self.temperature_quantile:g}"
            ),
            "surface_threshold_c": threshold,
            "surface_threshold_reached": bool(threshold_reached),
            "start_reached": start_reached,
            "deadline_reached": deadline_reached,
            "return_cause": self.return_cause,
            "return_started_s": self.return_started_s,
        }
        return np.asarray(action, dtype=float)
