"""Thermal profile postprocessing without image transfer to the host."""
from __future__ import annotations

import warp as wp
from .profile import ExposureClock


@wp.kernel
def _observe(temperature: wp.array2d[float], liquid: wp.array2d[wp.bool],
             fill: int, background: wp.array2d[float], noise_std: float, seed: int, frame: wp.array[int],
             output: wp.array2d[float], valid: wp.array2d[wp.bool], error: wp.array[int]):
    y, x = wp.tid()
    sample = temperature[y, x]
    observed = liquid[y, x]
    if observed and not wp.isfinite(sample):
        wp.atomic_max(error, 0, 1)
    if not observed:
        sample = background[y, x] if fill != 0 else 0.0
    finite = observed or fill != 0
    if finite and noise_std > 0.0:
        rng = wp.rand_init(seed, frame[0] * output.shape[0] * output.shape[1] + y * output.shape[1] + x)
        sample = sample + noise_std * wp.randn(rng)
    output[y, x] = sample if finite else 0.0
    valid[y, x] = finite


@wp.kernel
def _advance_frame(frame: wp.array[int]):
    frame[0] = frame[0] + 1


class DeviceThermalObservation:
    def __init__(self, model, device):
        self.model = model
        self.device = wp.get_device(device)
        self.shape = (model.profile.policy_height, model.profile.policy_width)
        self.temperature = wp.empty(self.shape, dtype=wp.float32, device=self.device)
        self.valid = wp.empty(self.shape, dtype=wp.bool, device=self.device)
        self.error = wp.zeros(1, dtype=int, device=self.device)
        self.clock = ExposureClock(model.profile.sample_period_s if model.profile.sample_hold else None)
        self.background = wp.array(model.background_field_c, dtype=float, device=self.device)
        self.frame = wp.zeros(1, dtype=int, device=self.device)

    def observe(self, temperature, liquid, time_s):
        time_s = float(time_s)
        if (temperature.dtype != wp.float32 or liquid.dtype != wp.bool
                or temperature.shape != self.shape or liquid.shape != self.shape
                or temperature.device != self.device or liquid.device != self.device):
            raise ValueError('thermal profile inputs must match image shape, dtype and device')
        reused, same_time = self.clock.poll(time_s)
        if not reused:
            model = self.model
            wp.launch(_observe, self.shape, inputs=[temperature, liquid,
                int(model.fill_non_liquid), self.background,
                model.profile.measurement_noise_std_c if model.apply_episode_noise else 0.0,
                model._device_seed, self.frame, self.temperature, self.valid, self.error], device=self.device)
            wp.launch(_advance_frame, 1, inputs=[self.frame], device=self.device)
        return self.temperature, self.valid, self.model._metadata(self.clock, reused=reused, same_time=same_time)

    def validate(self):
        """Explicit synchronized check, outside the observation hot path."""
        if self.error.numpy()[0]:
            raise ValueError('ideal thermal image contains a nonfinite liquid pixel')
