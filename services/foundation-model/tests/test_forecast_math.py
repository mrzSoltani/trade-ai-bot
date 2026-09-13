import unittest

import numpy as np

from app.forecast import (
    _category_probabilities,
    _normalize_quantile_outputs,
    _pipeline_family,
    _validate_closes,
)


class ForecastMathTests(unittest.TestCase):
    def test_upside_distribution_produces_bullish_probability(self) -> None:
        probabilities = _category_probabilities(
            np.asarray(
                [-0.0001, 0.0, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007]
            ),
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            0.00005,
        )
        self.assertGreater(probabilities["1"], probabilities["-1"])
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=8)

    def test_rejects_too_short_context(self) -> None:
        with self.assertRaisesRegex(ValueError, "CLOSE_CONTEXT_LENGTH"):
            _validate_closes([1.0] * 20)

    def test_selects_chronos_2_without_breaking_bolt(self) -> None:
        self.assertEqual(_pipeline_family("amazon/chronos-2"), "chronos_2")
        self.assertEqual(
            _pipeline_family("amazon/chronos-bolt-tiny"),
            "chronos_bolt",
        )
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED_CHRONOS_MODEL_ID"):
            _pipeline_family("vendor/unknown-model")

    def test_normalizes_chronos_2_univariate_list_outputs(self) -> None:
        quantiles = [
            np.zeros((1, 4, 9), dtype=np.float32),
            np.ones((1, 4, 9), dtype=np.float32),
        ]
        means = [
            np.zeros((1, 4), dtype=np.float32),
            np.ones((1, 4), dtype=np.float32),
        ]
        normalized_quantiles, normalized_means = _normalize_quantile_outputs(
            quantiles,
            means,
            family="chronos_2",
            expected_batch=2,
        )
        self.assertEqual(normalized_quantiles.shape, (2, 4, 9))
        self.assertEqual(normalized_means.shape, (2, 4))

    def test_rejects_chronos_2_multivariate_until_contract_is_causal(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "CHRONOS_2_REQUIRES_ONE_TARGET_VARIATE",
        ):
            _normalize_quantile_outputs(
                [np.zeros((2, 4, 9), dtype=np.float32)],
                [np.zeros((2, 4), dtype=np.float32)],
                family="chronos_2",
                expected_batch=1,
            )


if __name__ == "__main__":
    unittest.main()
