"""Impact-synchronous sound from the contact history and shaft bending modes."""

import subprocess
from pathlib import Path

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, sosfilt

from litchisim.engine.backend.custom.beam import free_bending_modes

SR = 48000


def shaft():
    r = 0.00725
    area = np.pi * r * r
    moment = area * r * r / 4
    rho = 0.115 / (0.762 * area)
    young = 12.0e9
    return free_bending_modes(
        np.linspace(0, 0.762, 65),
        bending_rigidity_nm2=young * moment,
        shear_rigidity_n=5.0 / 6 * young * area / 2.6,
        line_mass_kg_m=rho * area,
        rotary_inertia_kg_m=rho * moment,
        count=12,
    )


def audio(data):
    a = data["trace"]
    hz = int(data["hz"])
    snd = np.zeros((round(len(a) / hz * SR), 2))
    rng = np.random.default_rng(3392)
    modes = shaft()

    def add(i, s, pan):
        n = round(i * SR / hz)
        n2 = min(len(snd), n + len(s))
        if n < n2:
            snd[n:n2] += s[: n2 - n, None] * np.sqrt([0.5 - 0.4 * pan, 0.5 + 0.4 * pan])

    def burst(t, low, high, d):
        sos = butter(2, [low, high], btype="bandpass", fs=SR, output="sos")
        noise = sosfilt(sos, rng.normal(size=len(t)))
        return noise / np.std(noise) * np.exp(-t / d)

    def tone(t, f, decay):
        return np.sin(2 * np.pi * f * t) * np.exp(-t / decay)

    t = np.arange(round(0.28 * SR)) / SR
    for kind in (6, 7, 8, 9, 10):
        ids = np.flatnonzero(a[:, kind] > 3.0)
        if not len(ids):
            continue
        for event in np.split(ids, np.where(np.diff(ids) > hz * 0.009)[0] + 1):
            i = event[0]
            impulse = a[event, kind].sum() / hz
            if impulse < 0.001:
                continue
            if kind == 6:
                # Use the measured transverse force, including its direction
                # changes within the strike, to excite the free shaft modes.
                lateral = a[event, 40:42] @ np.array([0.34, 0.94])
                ring = np.zeros_like(t)
                for j, (f, p) in enumerate(
                    zip(modes.frequencies_hz, modes.transverse_shapes[0], strict=True)
                ):
                    u = np.dot(lateral, np.exp(-2j * np.pi * f * (event - i) / hz)) / hz
                    ring += (
                        p
                        * p
                        * (u * np.exp(2j * np.pi * f * t)).real
                        * np.exp(-t * (33 + j * 8))
                        * min(1.0, f / 370)
                    )
                hit = (
                    0.25 * burst(t, 850, 5500, 0.0038)
                    + 0.7 * tone(t, 1260, 0.006)
                    + 0.37 * tone(t, 259, 0.019)
                )
                s = impulse * 2.4 * hit + 0.028 * ring
                pan = -0.18
            elif kind == 7:
                s = (
                    4.7
                    * impulse
                    * (
                        0.28 * burst(t, 1750, 11000, 0.0038)
                        + 0.78 * tone(t, 2580, 0.007)
                        + 0.6 * tone(t, 4210, 0.0038)
                        + 0.3 * tone(t, 865, 0.008)
                    )
                )
                pan = 0.10
            elif kind in (8, 9):
                s = (
                    2.4
                    * impulse
                    * (
                        tone(t, 205, 0.018)
                        + 0.43 * tone(t, 504, 0.011)
                        + 0.29 * burst(t, 270, 1650, 0.008)
                    )
                )
                pan = 0.21
            else:
                s = (
                    1.15
                    * impulse
                    * (
                        tone(t, 128, 0.027)
                        + 0.38 * tone(t, 342, 0.022)
                        + 0.24 * burst(t, 110, 920, 0.016)
                    )
                )
                pan = 0.50
            add(i, s * (1 - np.exp(-t / 0.00015)), pan)
    # Rolling and sliding on cloth. Below the lip the cloth is silent.
    for col, h, pan in [(23, 16, -0.19), (26, 19, 0.32)]:
        speed = np.linalg.norm(a[:, col : col + 2], axis=1) * (a[:, h] > 20)
        env = np.interp(np.arange(len(snd)) * hz / SR, np.arange(len(a)), speed)
        noise = sosfilt(
            butter(2, [112, 1100], fs=SR, btype="bandpass", output="sos"),
            rng.normal(size=len(snd)),
        )
        add(0, 0.037 * noise * env, pan)
    echo = snd.copy()
    for delay, amp in [
        (0.018, 0.097),
        (0.029, 0.068),
        (0.061, 0.048),
        (0.077, 0.031),
        (0.103, 0.018),
    ]:
        n = int(delay * SR)
        snd[n:] += amp * echo[:-n, ::-1]
    return (0.93 * np.tanh(1.45 * snd)).astype(np.float32)


def movie(data, video, out):
    import imageio_ffmpeg

    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    wav = out.with_suffix(".wav")
    write(wav, SR, audio(data))
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-i",
            str(wav),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )
    return out
