#!/usr/bin/env python3
"""Make the alarm's tones in components/alarm_clock/sounds/: synthesised here, nothing downloaded.

Each is a WAV of 16 kHz, mono, 16 bits, as the screen's sound player wants it. A tone plays back to back while the alarm
rings, so each ends in its own pause. Nothing under 400 Hz (the small speakers cannot play it), the ends fade over 8 ms
so a loop does not click, and the loudest sample sits at half of full scale, as Tessera's own sounds do.

    python3 tools/make_sounds.py
"""
import wave
from pathlib import Path

import numpy as np

RATE = 16000
OUT = Path(__file__).resolve().parent.parent / "components" / "alarm_clock" / "sounds"


def silence(seconds):
    return np.zeros(int(RATE * seconds))


def place(track, sound, at):
    start = int(RATE * at)
    end = min(len(track), start + len(sound))
    track[start:end] += sound[: end - start]


def bell(freq, seconds, decay):
    """A struck bell: a few inharmonic partials, each dying away on its own."""
    t = np.arange(int(RATE * seconds)) / RATE
    partials = [(1.0, 1.0, 1.0), (2.0, 0.5, 1.6), (2.76, 0.35, 2.2), (5.4, 0.15, 3.0)]
    s = sum(a * np.sin(2 * np.pi * freq * r * t) * np.exp(-t * decay * d) for r, a, d in partials if freq * r < RATE / 2.2)
    return s * np.minimum(1, t / 0.004)


def marimba(freq, seconds):
    """A wooden bar: the fundamental and its fourth partial, a quick knock and a short ring."""
    t = np.arange(int(RATE * seconds)) / RATE
    s = np.sin(2 * np.pi * freq * t) * np.exp(-t * 7) + 0.3 * np.sin(2 * np.pi * freq * 3.93 * t) * np.exp(-t * 22)
    return s * np.minimum(1, t / 0.002)


def swell(freq, seconds):
    """A soft note that comes up and goes down again, with a touch of its octave."""
    t = np.arange(int(RATE * seconds)) / RATE
    env = np.sin(np.pi * t / seconds) ** 2
    return env * (np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(2 * np.pi * 2 * freq * t))


def chirp(f0, f1, seconds):
    """A bird's chirp: a quick sweep with a little trill on it."""
    n = int(RATE * seconds)
    t = np.arange(n) / RATE
    sweep = f0 + (f1 - f0) * (t / seconds) ** 0.7
    trill = 1 + 0.04 * np.sin(2 * np.pi * 38 * t)
    phase = 2 * np.pi * np.cumsum(sweep * trill) / RATE
    env = np.sin(np.pi * t / seconds) ** 1.5
    return env * np.sin(phase)


def highpass(s, cutoff=400.0):
    # A simple one-pole high pass, twice: enough to keep the bass out of a small speaker.
    a = RATE / (RATE + 2 * np.pi * cutoff)
    for _ in range(2):
        out = np.zeros_like(s)
        prev_x = prev_y = 0.0
        for i, x in enumerate(s):
            prev_y = a * (prev_y + x - prev_x)
            prev_x = x
            out[i] = prev_y
        s = out
    return s


def finish(s):
    s = highpass(s)
    fade = int(RATE * 0.008)
    s[:fade] *= np.linspace(0, 1, fade)
    s[-fade:] *= np.linspace(1, 0, fade)
    return s / np.max(np.abs(s)) * 0.5


def write(name, s):
    data = (finish(s) * 32767).astype("<i2").tobytes()
    with wave.open(str(OUT / name), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(data)
    print(f"{name}: {len(data) // 1024} kB")


def chime():
    track = silence(2.4)
    for i, f in enumerate([1318.5, 1046.5, 784.0]):     # E6, C6, G5
        place(track, bell(f, 1.4, 3.0), i * 0.32)
    return track


def wood():
    track = silence(2.0)
    for i, f in enumerate([523.3, 659.3, 784.0, 1046.5, 784.0, 1046.5]):   # C5 E5 G5 C6 G5 C6
        place(track, marimba(f, 0.6), i * 0.16 if i < 4 else 0.64 + (i - 3) * 0.2)
    return track


def gentle():
    track = silence(2.8)
    place(track, swell(659.3, 1.1), 0.0)     # E5
    place(track, swell(880.0, 1.3), 0.8)     # A5
    return track


def birds():
    track = silence(2.4)
    for at, f0, f1, d in [(0.0, 2800, 4200, 0.09), (0.13, 2900, 4300, 0.09), (0.26, 3000, 4500, 0.1),
                          (0.75, 4200, 2600, 0.16), (1.0, 3400, 5000, 0.07), (1.1, 3400, 5000, 0.07),
                          (1.2, 3500, 5200, 0.07), (1.3, 3600, 5300, 0.08)]:
        place(track, chirp(f0, f1, d), at)
    return track


if __name__ == "__main__":
    write("chime.wav", chime())
    write("wood.wav", wood())
    write("gentle.wav", gentle())
    write("birds.wav", birds())
