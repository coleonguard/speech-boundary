"""Map detector sample offsets to a stereo edit and a pair of playback clocks."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

RATE = 44100
FADE = round(0.003 * RATE)


class Span(NamedTuple):
    start: int
    stop: int
    out_start: int
    out_stop: int


class Position(NamedTuple):
    source: int
    edited: int
    index: int  # -1 while playing a removed gap
    start: int
    stop: int


@dataclass(frozen=True)
class Recording:
    name: str
    title: str
    method: str
    source: int
    spans: tuple[Span, ...]

    @property
    def edited(self):
        return self.spans[-1].out_stop if self.spans else 0

    def position(self, output, sample):
        """Both clocks use [start, stop). At a join, choose the incoming span."""
        t = min(max(0, sample), self.edited if output else self.source)
        previous = 0
        for i, span in enumerate(self.spans):
            a, b, c, _ = span
            if not output and t < a:
                return Position(t, c, -1, previous, a)
            offset = t - (c if output else a)
            if offset < b - a:
                return Position(a + offset, c + offset, i, a, b)
            previous = b
        if self.spans and (output or previous == self.source):
            last = self.spans[-1]
            return Position(
                last.stop, last.out_stop, len(self.spans) - 1, last.start, last.stop
            )
        return Position(t, self.edited, -1, previous, self.source)


def map_spans(prediction, size):
    """Snap once to playback samples and accumulate lengths without time drift."""
    if not isinstance(prediction, dict) or not isinstance(
        prediction.get("segments"), list
    ):
        raise TypeError("Expected detector JSON with a segments array")
    rate = prediction.get("sample_rate")
    if type(rate) is not int or rate <= 0:
        raise ValueError("Expected a positive integer sample_rate")
    spans = []
    end = cursor = 0
    for i, row in enumerate(prediction["segments"], 1):
        if not isinstance(row, dict):
            raise TypeError(f"Invalid segment {i}")
        first, last = row.get("start_sample"), row.get("stop_sample")
        if type(first) is not int or type(last) is not int or not end <= first < last:
            raise ValueError(f"Unordered, overlapping or empty interval at segment {i}")
        # Independent FFmpeg resamplers can differ by one detector sample at EOF.
        if last * RATE > size * rate + max(rate, RATE):
            raise ValueError(f"Segment {i} runs past the end of the recording")
        a, b = round(first * RATE / rate), min(size, round(last * RATE / rate))
        if b <= a:
            raise ValueError(f"Segment {i} is shorter than one playback sample")
        spans.append(Span(a, b, cursor, cursor + b - a))
        cursor += b - a
        end = last
    return tuple(spans)


def join(source, spans):
    """Taper only cut edges. Preserve sample counts and the original speed."""
    size = spans[-1].out_stop if spans else 0
    result = np.empty((size, 2), np.float32)
    for i, (a, b, c, d) in enumerate(spans):
        piece = result[c:d]
        piece[:] = source[a:b]
        n = min(FADE, len(piece) // 2)
        if n < 2:
            continue
        ramp = np.square(np.sin(np.linspace(0, np.pi / 2, n))).astype(np.float32)[
            :, None
        ]
        if a > (spans[i - 1].stop if i else 0):
            piece[:n] *= ramp
        if b < (spans[i + 1].start if i + 1 < len(spans) else len(source)):
            piece[-n:] *= ramp[::-1]
    return result


@dataclass(frozen=True)
class Chapter:
    index: int
    output: bool
    start: int
    pre: int
    run: int
    post: int
    fps: int

    @property
    def end(self):
        return self.start + self.pre + self.run + self.post

    @property
    def step(self):
        return RATE // self.fps

    def sample(self, frame):
        # Offset relative to the first PCM sample, at the center of a video frame.
        return (frame - self.pre) * self.step + self.step // 2


def chapter(index, output, start, samples, fps):
    if fps <= 0 or RATE % fps:
        raise ValueError("The frame rate must divide the playback sample rate")
    pre, post = (34, 35) if output else (39, 24)
    step = RATE // fps
    run = (samples + step - 1) // step
    return Chapter(
        index, output, start, round(pre * fps / 60), run, round(post * fps / 60), fps
    )
