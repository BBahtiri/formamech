"""Load steps that get smaller where the solver fails and grow back afterwards."""

from __future__ import annotations

# A load step that fails is tried again at half its size, this many times over: a step
# 32 times smaller than asked for that still fails is not a matter of step size.
MAX_LOAD_STEP_HALVINGS = 5


class LoadStepper:
    """Picks the next load factor on the way from ``start`` to 1.

    Without a failure it gives the ``n_steps`` equal steps that were asked for. After a
    failed step it goes on from the last solved load with half the step, and doubles the
    step again, up to the size asked for, once a step is solved at the first attempt.
    Every load factor of the plan is still visited, so results at those loads stay
    comparable between a solve that needed smaller steps and one that did not.
    """

    __slots__ = ("_max_step", "_min_step", "_plan", "_step", "reached", "retrying")

    def __init__(
        self,
        n_steps: int,
        *,
        max_halvings: int = MAX_LOAD_STEP_HALVINGS,
        first_step: float | None = None,
    ) -> None:
        """``first_step``: start with a step that is smaller than the planned one."""
        if n_steps < 1:
            raise ValueError("a load path needs at least one step")
        self._plan = [float(i) / float(n_steps) for i in range(1, n_steps + 1)]
        self._max_step = self._plan[0]
        self._min_step = self._max_step / 2.0**max_halvings
        self._step = (
            self._max_step
            if first_step is None
            else min(max(first_step, self._min_step), self._max_step)
        )
        self.reached = 0.0
        self.retrying = False

    @property
    def done(self) -> bool:
        return self.reached >= 1.0

    @property
    def step(self) -> float:
        return self._step

    @property
    def reduced(self) -> bool:
        return self._step < self._max_step

    def next_factor(self) -> float:
        """The load factor to solve for next."""
        planned = next(f for f in self._plan if f > self.reached)
        factor = self.reached + self._step
        # A planned load just ahead is solved in this step rather than in a tiny next one.
        return planned if factor > planned - 1.0e-3 * self._step else factor

    def accept(self, factor: float) -> None:
        """``factor`` is solved."""
        self.reached = factor
        if self.retrying:
            self.retrying = False
        else:
            self._step = min(2.0 * self._step, self._max_step)

    def halve(self) -> bool:
        """Halve the step after a failure; ``False`` when it is as small as it may get."""
        if 0.5 * self._step < self._min_step:
            return False
        self._step *= 0.5
        self.retrying = True
        return True
