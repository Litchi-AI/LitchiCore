"""Check complete stirred parcel rollouts, mass, heat and distinct control responses."""

import argparse
import json

import torch
import warp as wp

from demos.laboratory.thermal_partial_pour.training import TrainingBatch


def check(device):
    wp.init()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        batch = TrainingBatch(5, device)
        u = torch.tensor([[0., 0.], [-1., 0.], [1., 0.], [0., -1.], [0., .5]], device=device)
        worst = torch.zeros(2, device=device)
        early = torch.zeros(5, dtype=torch.bool, device=device)
        reports = []
        for tick in range(1, batch.horizon + 1):
            reward, ok, fail = batch.step(u)
            if tick < batch.horizon:
                early |= fail | ok | ~torch.isfinite(reward)
            source = batch.src + batch.flight + batch.spill
            mass = (source + batch.dose - batch.s0).abs().amax()
            energy = ((batch.d0+batch.dose) * batch.mean - batch.cold*batch.d0
                      - batch.glass.hot * batch.dose).abs().amax()
            worst = torch.maximum(worst, torch.stack((mass, energy)))
            if tick in (300, 600, 1236, batch.horizon):
                reports.append(dict(t=tick*batch.dt, dose_g=(batch.dose*1000).tolist(),
                                    mean=batch.mean.tolist(), low=batch.low.tolist(), high=batch.high.tolist()))
        report = dict(extrema=reports, passed=ok.tolist(), failed=fail.tolist(),
                      mass_error_kg=float(worst[0]), heat_error_kg_K=float(worst[1]))
        print(json.dumps(report, allow_nan=False))
        assert not early.any()
        assert report["mass_error_kg"] < 1.e-6 and report["heat_error_kg_K"] < 1.e-4
        assert ok.tolist() == [True, False, False, False, True]
        assert (ok ^ fail).all()
        assert batch.dose[1] < batch.dose[0] < batch.dose[2]
        assert batch.high[3]-batch.low[3] > batch.high[0]-batch.low[0]
        assert batch.high[0]-batch.low[0] > batch.high[4]-batch.low[4]
        saved = batch.observe().clone()
        batch.reset(ok)
        torch.testing.assert_close(saved[fail], batch.observe()[fail], rtol=0., atol=0.)
        assert not batch.held[ok].any() and not batch.dose[ok].any()
        batch.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    check(parser.parse_args().device)
