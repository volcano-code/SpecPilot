import unittest

from specpilot.policy import CostAwarePolicy, Observation, Prediction


def observation(**changes):
    values = dict(batch_size=1, padded_batch_size=1, context_mean=512.0,
                  context_max=512.0, recent_accept=2.0, current_step=1, dwell_rounds=10)
    values.update(changes)
    return Observation(**values)


class FakePredictor:
    def __init__(self, predictions):
        self.predictions = predictions
        self.calls = []

    def predict(self, obs, step):
        self.calls.append(step)
        result = self.predictions.get(step, Prediction(0, 0, 0, 1, False))
        if isinstance(result, BaseException):
            raise result
        return result


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.predictions = {
            1: Prediction(10, 1, 20, 0.1),
            3: Prediction(18, 3, 20, 0.1),
            5: Prediction(35, 5, 20, 0.1),
        }

    def test_minimizes_complete_round_cost_per_committed_token(self):
        decision = CostAwarePolicy(FakePredictor(self.predictions)).choose(observation())
        self.assertEqual(decision.step, 3)
        self.assertEqual(decision.estimated_ms_per_token, 6.0)
        self.assertFalse(decision.fallback)

    def test_only_configured_legal_candidates_are_queried(self):
        self.predictions[7] = Prediction(1, 100, 100)
        predictor = FakePredictor(self.predictions)
        decision = CostAwarePolicy(predictor, steps=(3, 1)).choose(observation())
        self.assertEqual(decision.step, 3)
        self.assertEqual(predictor.calls, [1, 3])

    def test_minimum_dwell_keeps_supported_current_step(self):
        decision = CostAwarePolicy(FakePredictor(self.predictions)).choose(observation(dwell_rounds=3))
        self.assertEqual(decision.step, 1)
        self.assertEqual(decision.reason, "minimum_dwell")

    def test_switching_penalty_can_prevent_an_apparent_gain(self):
        policy = CostAwarePolicy(FakePredictor(self.predictions), switch_penalty_ms=30)
        self.assertEqual(policy.choose(observation()).step, 1)
        policy = CostAwarePolicy(FakePredictor(self.predictions), switch_penalty_ms=3)
        decision = policy.choose(observation())
        self.assertEqual(decision.step, 3)
        self.assertEqual(decision.estimated_ms_per_token, 7)

    def test_relative_gain_guard_avoids_small_switches(self):
        predictions = {1: Prediction(10, 1, 10), 3: Prediction(29.4, 3, 10)}
        decision = CostAwarePolicy(FakePredictor(predictions), steps=(1, 3)).choose(observation())
        self.assertEqual(decision.step, 1)
        self.assertEqual(decision.reason, "insufficient_gain")

    def test_cost_tie_prefers_current_step(self):
        predictions = {1: Prediction(5, 1, 10), 3: Prediction(15, 3, 10)}
        decision = CostAwarePolicy(FakePredictor(predictions), steps=(1, 3)).choose(observation(current_step=3))
        self.assertEqual(decision.step, 3)
        self.assertFalse(decision.fallback)

    def test_low_confidence_current_action_falls_back_even_during_dwell(self):
        for invalid in (Prediction(1, 20, 2), Prediction(1, 20, 10, 0.8),
                        Prediction(1, 20, 10, 0.1, False)):
            with self.subTest(invalid=invalid):
                predictions = dict(self.predictions, **{})
                predictions[5] = invalid
                decision = CostAwarePolicy(FakePredictor(predictions)).choose(
                    observation(current_step=5, dwell_rounds=0))
                self.assertEqual(decision.step, 1)
                self.assertEqual(decision.reason, "low_confidence_fallback")
                self.assertTrue(decision.fallback)

    def test_unconfident_cheaper_candidate_is_ignored(self):
        predictions = {1: Prediction(10, 1, 10), 3: Prediction(1, 100, 1)}
        decision = CostAwarePolicy(FakePredictor(predictions), steps=(1, 3)).choose(observation())
        self.assertEqual(decision.step, 1)
        self.assertFalse(decision.fallback)

    def test_unknown_current_action_returns_legal_fallback(self):
        decision = CostAwarePolicy(FakePredictor(self.predictions), switch_penalty_ms=2).choose(
            observation(current_step=99))
        self.assertEqual(decision.step, 1)
        self.assertTrue(decision.fallback)
        self.assertEqual(decision.reason, "unsupported_current_step")
        self.assertEqual(decision.estimated_ms_per_token, 12)

    def test_predictor_failures_and_wrong_types_produce_explicit_fallback(self):
        predictor = FakePredictor({1: RuntimeError("broken model"), 3: None, 5: "invalid"})
        decision = CostAwarePolicy(predictor).choose(observation())
        self.assertEqual(decision.step, 1)
        self.assertTrue(decision.fallback)
        self.assertIsNone(decision.estimated_ms_per_token)

    def test_interrupt_is_not_swallowed(self):
        with self.assertRaises(KeyboardInterrupt):
            CostAwarePolicy(FakePredictor({1: KeyboardInterrupt()})).choose(observation())

    def test_unknown_history_is_valid_but_invalid_state_is_rejected(self):
        self.assertIsNone(observation(recent_accept=None).recent_accept)
        for changes in ({"recent_accept": float("nan")}, {"context_mean": float("inf")},
                        {"context_max": 1}, {"padded_batch_size": 0}, {"dwell_rounds": -1}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    observation(**changes)

    def test_invalid_policy_configuration_is_rejected(self):
        predictor = FakePredictor(self.predictions)
        for steps in ((), (1, 1), (1, 0), (1, True), (1, [])):
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    CostAwarePolicy(predictor, steps)
        for config in ({"fallback_step": 7}, {"min_relative_gain": 1},
                       {"switch_penalty_ms": -1}, {"max_uncertainty": float("inf")},
                       {"min_support": 0}, {"min_dwell_rounds": -1}):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    CostAwarePolicy(predictor, **config)


if __name__ == "__main__":
    unittest.main()
