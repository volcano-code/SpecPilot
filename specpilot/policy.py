"""Bounded cost-based selection over an explicitly permitted action set."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from .rounds import finite_number, integer


@dataclass(frozen=True)
class Observation:
    batch_size: int
    padded_batch_size: int
    context_mean: float
    context_max: float
    recent_accept: float | None
    current_step: int
    dwell_rounds: int

    def __post_init__(self) -> None:
        batch = integer(self.batch_size, "batch_size", minimum=1)
        integer(self.padded_batch_size, "padded_batch_size", minimum=batch)
        mean = finite_number(self.context_mean, "context_mean")
        finite_number(self.context_max, "context_max", minimum=mean)
        if self.recent_accept is not None:
            finite_number(self.recent_accept, "recent_accept")
        integer(self.current_step, "current_step", minimum=1)
        integer(self.dwell_rounds, "dwell_rounds")


@dataclass(frozen=True)
class Prediction:
    round_ms: float
    committed_tokens: float
    support: int
    # Relative empirical uncertainty, not a formal coverage guarantee.
    uncertainty: float = 0.0
    in_distribution: bool = True

    def __post_init__(self) -> None:
        finite_number(self.round_ms, "round_ms")
        finite_number(self.committed_tokens, "committed_tokens")
        integer(self.support, "support")
        finite_number(self.uncertainty, "uncertainty")
        if not isinstance(self.in_distribution, bool):
            raise ValueError("in_distribution must be a boolean")


@dataclass(frozen=True)
class Decision:
    step: int
    reason: str
    estimated_ms_per_token: float | None
    fallback: bool


class Predictor(Protocol):
    def predict(self, observation: Observation, step: int) -> Prediction: ...


class CostAwarePolicy:
    """Choose the cheapest supported action, with dwell and switching guards.

    Unknown/low-confidence current states return the fixed fallback action even
    during minimum dwell. This exception prevents dwell from locking in an
    unsupported action. No candidate is submitted to a GPU by this class.
    """

    def __init__(
        self, predictor: Predictor, steps: Sequence[int] = (1, 3, 5), *,
        fallback_step: int = 1, min_support: int = 3,
        max_uncertainty: float = 0.5, min_dwell_rounds: int = 4,
        switch_penalty_ms: float = 0.0, min_relative_gain: float = 0.03,
    ) -> None:
        actions = tuple(steps)
        for action in actions:
            integer(action, "step", minimum=1)
        if not actions or len(set(actions)) != len(actions):
            raise ValueError("steps must be a nonempty sequence of unique positive integers")
        integer(fallback_step, "fallback_step", minimum=1)
        if fallback_step not in actions:
            raise ValueError("fallback_step must belong to steps")
        self.predictor = predictor
        self.steps = tuple(sorted(actions))
        self.fallback_step = fallback_step
        self.min_support = integer(min_support, "min_support", minimum=1)
        self.max_uncertainty = finite_number(max_uncertainty, "max_uncertainty")
        self.min_dwell_rounds = integer(min_dwell_rounds, "min_dwell_rounds")
        self.switch_penalty_ms = finite_number(switch_penalty_ms, "switch_penalty_ms")
        self.min_relative_gain = finite_number(min_relative_gain, "min_relative_gain")
        if self.min_relative_gain >= 1:
            raise ValueError("min_relative_gain must be < 1")

    def _usable(self, result: Prediction) -> bool:
        return (
            isinstance(result, Prediction) and result.in_distribution
            and result.support >= self.min_support
            and result.uncertainty <= self.max_uncertainty
            and result.round_ms > 0 and result.committed_tokens > 0
        )

    def choose(self, observation: Observation) -> Decision:
        if not isinstance(observation, Observation):
            raise TypeError("choose requires an Observation")
        predictions: dict[int, Prediction] = {}
        for step in self.steps:
            try:
                candidate = self.predictor.predict(observation, step)
                if self._usable(candidate):
                    predictions[step] = candidate
            except Exception:
                # Runtime predictor failure is contained by the explicit fallback.
                # KeyboardInterrupt/SystemExit are not swallowed.
                continue

        def rate(step: int, *, switching: bool = False) -> float | None:
            predicted = predictions.get(step)
            if predicted is None:
                return None
            penalty = self.switch_penalty_ms if switching else 0.0
            result = (predicted.round_ms + penalty) / predicted.committed_tokens
            return result if math.isfinite(result) and result > 0 else None

        current = observation.current_step
        if current not in self.steps:
            return Decision(self.fallback_step, "unsupported_current_step",
                            rate(self.fallback_step, switching=True), True)
        if current not in predictions or rate(current) is None:
            return Decision(self.fallback_step, "low_confidence_fallback",
                            rate(self.fallback_step, switching=current != self.fallback_step), True)
        current_cost = rate(current)
        assert current_cost is not None
        if observation.dwell_rounds < self.min_dwell_rounds:
            return Decision(current, "minimum_dwell", current_cost, False)
        costs = {
            step: cost for step in predictions
            if (cost := rate(step, switching=step != current)) is not None
        }
        best = min(costs, key=lambda step: (costs[step], step != current, step))
        if best == current:
            return Decision(current, "lowest_estimated_cost", current_cost, False)
        if (current_cost - costs[best]) / current_cost < self.min_relative_gain:
            return Decision(current, "insufficient_gain", current_cost, False)
        return Decision(best, "lower_estimated_cost", costs[best], False)
