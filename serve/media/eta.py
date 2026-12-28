"""How long a running generation still takes: the pace of its sampling steps, then what the model's last one took after them."""
from __future__ import annotations

import time


class Pace:
    """What a model's ended generations say of the next one."""

    def __init__(self):
        self.steps: dict[tuple, float] = {}             # seconds a step takes, by the size of the generation
        self.after: float | None = None                 # seconds from the last step to the file, for each pixel


class Eta:
    """One generation's. `shape` is (width, height, frames), and `passes` how many times it samples: once for each image."""

    def __init__(self, pace: Pace, shape: tuple[int, int, int], passes: int = 1, clock=time.monotonic):
        self.pace, self.shape, self.passes, self.clock = pace, shape, passes, clock
        self.at_pass, self.done = 0, 0                  # the sampling pass, and its steps so far
        self.began = 0.0                                # when that pass did
        self.first: tuple[int, float] | None = None     # the first step seen to end: the one before it also loads weights
        self.step_s: float | None = pace.steps.get(shape)
        self.sampled: float | None = None               # when the last step ends, as far as known
        self.over: float | None = None                  # when it did end

    @property
    def pixels(self) -> int:
        w, h, frames = self.shape
        return w * h * frames * self.passes

    def sampling(self, done: int, total: int, at_pass: int = 1) -> None:
        """`done` of the `total` steps of a pass have ended."""
        now, self.over = self.clock(), None
        new = at_pass != self.at_pass
        if new:
            self.at_pass, self.done, self.began, self.first = at_pass, 0, now, None
        if done > self.done:
            if self.first is None:
                self.first = done, now
                if now > self.began and self.step_s is None:
                    self.step_s = (now - self.began) / done
            else:
                self.step_s = (now - self.first[1]) / (done - self.first[0])
            self.done, new = done, True
        if new and self.step_s is not None:
            left = total - done + max(0, self.passes - at_pass) * total
            self.sampled = now + left * self.step_s

    def after(self) -> None:
        """The steps are over: what is left decodes and writes."""
        if self.over is None:
            self.over = self.clock()

    def ended(self) -> None:
        """The generation has its result."""
        if self.step_s is not None:
            self.pace.steps[self.shape] = self.step_s
        if self.over is not None and self.pixels:
            self.pace.after = (self.clock() - self.over) / self.pixels

    def left(self) -> int | None:
        """The seconds left, or None while nothing says. Until a generation has ended, what follows the steps counts as one more."""
        now, after = self.clock(), self.step_s if self.pace.after is None else self.pace.after * self.pixels
        end = max(now, self.sampled) if self.over is None and self.sampled is not None else self.over
        if end is None or after is None or end + after <= now:
            return None
        return max(1, round(end + after - now))


def clock_time(seconds: int) -> str:
    """90 as "1:30"."""
    minutes, s = divmod(seconds, 60)
    hours, m = divmod(minutes, 60)
    return f"{hours}:{m:02}:{s:02}" if hours else f"{m}:{s:02}"
