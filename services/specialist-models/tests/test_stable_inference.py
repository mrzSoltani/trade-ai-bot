from __future__ import annotations

import math
import subprocess
import sys
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from app.causal_specialists import (
    GNN_INPUT_CONTRACT,
    GNN_PORTABLE_ARTIFACT_CONTRACT,
    VISION_INPUT_CONTRACT,
    VISION_PORTABLE_ARTIFACT_CONTRACT,
    _baseline_candle_features,
    _canonical_hash,
    _model_hash,
    _patch_attention,
    _render_candles,
)
from app.diffusion_scenario import DIFFUSION_CONTRACT, PORTABLE_ARTIFACT_CONTRACT
from app.stable_inference import run_stable_specialist_inference


SYMBOLS = ["EURUSD", "GBPUSD", "XAUUSD"]


def _assets(count: int = 180) -> list[dict]:
    start = datetime(2026, 8, 7, 16, tzinfo=timezone.utc)
    timestamps = [
        (start + timedelta(minutes=index)).isoformat().replace("+00:00", "Z")
        for index in range(count)
    ]
    result: list[dict] = []
    for symbol_index, symbol in enumerate(SYMBOLS):
        price = 100.0 + symbol_index * 25
        opens: list[float] = []
        highs: list[float] = []
        lows: list[float] = []
        closes: list[float] = []
        volumes: list[float] = []
        for index in range(count):
            opened = price
            price *= math.exp(
                0.00015 * math.sin(index / 9 + symbol_index)
                + 0.00005 * math.cos(index / 13)
            )
            opens.append(opened)
            closes.append(price)
            highs.append(max(opened, price) * 1.00005)
            lows.append(min(opened, price) * 0.99995)
            volumes.append(100 + ((index * 7 + symbol_index * 11) % 80))
        result.append(
            {
                "symbol": symbol,
                "timestamps": timestamps,
                "opens": opens,
                "highs": highs,
                "lows": lows,
                "closes": closes,
                "tickVolumes": volumes,
            }
        )
    return result


def _checked(payload: dict) -> dict:
    return {**payload, "artifactChecksum": _canonical_hash(payload)}


class StableSpecialistInferenceTests(unittest.TestCase):
    def test_current_inference_import_does_not_eagerly_load_sklearn(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import app.stable_inference; "
                "print('loaded' if 'sklearn' in sys.modules else 'not-loaded')",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(completed.stdout.strip(), "not-loaded")

    def setUp(self) -> None:
        self.assets = _assets()
        terminal = datetime.fromisoformat(
            self.assets[0]["timestamps"][-1].replace("Z", "+00:00")
        ) + timedelta(minutes=1)
        self.now = terminal.isoformat().replace("+00:00", "Z")
        self.contracts = {
            symbol: {
                "symbol": symbol,
                "timeframe": "M1",
                "timestamp": self.now,
                "horizonMinutes": 5,
                "labelContractVersion": "cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3",
                "feedbackContractVersion": "cost_adjusted_first_passage_feedback_v1",
                "fillPolicy": "next_m1_open_after_decision_v1",
                "costModelVersion": "spread_plus_max_25pct_spread_3pct_risk_v1",
                "transactionCost": 0.00005,
                "riskDistance": 0.01,
                "targetDistance": 0.021,
                "minimumRiskReward": 2,
            }
            for symbol in SYMBOLS
        }

    def test_all_three_portable_models_reuse_stable_version_on_current_state(self) -> None:
        diffusion_version = "diffusion-ridge-ddpm-dual-timescale-v2-teststable000001"
        diffusion_payload = {
            "contractVersion": PORTABLE_ARTIFACT_CONTRACT,
            "algorithm": "diffusion_scenarios",
            "modelVersion": diffusion_version,
            "symbol": "EURUSD",
            "contextLength": 64,
            "horizon": 5,
            "steps": 4,
            "scenarioCount": 32,
            "seed": 42,
            "betas": np.linspace(0.015, 0.16, 4).tolist(),
            "denoisers": [
                {
                    "coefficient": np.zeros((5, 45)).tolist(),
                    "intercept": np.zeros(5).tolist(),
                }
                for _ in range(4)
            ],
        }

        symbols = sorted(SYMBOLS)
        adjacency = np.eye(len(symbols))
        gnn_coefficient = np.zeros(88)
        gnn_intercept = 0.0001
        gnn_parameters = {
            "symbols": symbols,
            "target": "GBPUSD",
            "context": 32,
            "horizon": 5,
            "alpha": 1.0,
        }
        gnn_checksum = _model_hash(
            adjacency,
            gnn_coefficient,
            np.asarray([gnn_intercept]),
            contract=GNN_INPUT_CONTRACT,
            parameters=gnn_parameters,
        )
        gnn_version = f"cross-asset-sgc-v1-{gnn_checksum[:16]}"
        gnn_payload = {
            "contractVersion": GNN_PORTABLE_ARTIFACT_CONTRACT,
            "algorithm": "cross_asset_gnn",
            "modelVersion": gnn_version,
            "symbol": "GBPUSD",
            "symbols": symbols,
            "targetIndex": symbols.index("GBPUSD"),
            "contextLength": 32,
            "horizon": 5,
            "alpha": 1.0,
            "adjacency": adjacency.tolist(),
            "coefficient": gnn_coefficient.tolist(),
            "intercept": gnn_intercept,
            "residualSigma": 0.001,
            "modelChecksum": gnn_checksum,
        }

        vision_asset = next(value for value in self.assets if value["symbol"] == "XAUUSD")
        selected = slice(-64, None)
        baseline = _baseline_candle_features(
            np.asarray(vision_asset["opens"])[selected],
            np.asarray(vision_asset["highs"])[selected],
            np.asarray(vision_asset["lows"])[selected],
            np.asarray(vision_asset["closes"])[selected],
            np.asarray(vision_asset["tickVolumes"])[selected],
        )
        vision_features = np.concatenate(
            (
                baseline,
                _patch_attention(
                    _render_candles(
                        np.asarray(vision_asset["opens"])[selected],
                        np.asarray(vision_asset["highs"])[selected],
                        np.asarray(vision_asset["lows"])[selected],
                        np.asarray(vision_asset["closes"])[selected],
                        np.asarray(vision_asset["tickVolumes"])[selected],
                    )
                ),
            )
        )
        vision_coefficient = np.zeros(len(vision_features))
        vision_intercept = -0.0001
        vision_parameters = {
            "symbol": "XAUUSD",
            "context": 64,
            "horizon": 5,
            "alpha": 1.0,
            "image": [3, 32, 64],
            "patch": [8, 8],
            "sampleStride": 2,
        }
        vision_checksum = _model_hash(
            vision_coefficient,
            np.asarray([vision_intercept]),
            contract=VISION_INPUT_CONTRACT,
            parameters=vision_parameters,
        )
        vision_version = f"candle-patch-attention-v1-{vision_checksum[:16]}"
        vision_payload = {
            "contractVersion": VISION_PORTABLE_ARTIFACT_CONTRACT,
            "algorithm": "candlestick_vision",
            "modelVersion": vision_version,
            "symbol": "XAUUSD",
            "contextLength": 64,
            "horizon": 5,
            "sampleStride": 2,
            "alpha": 1.0,
            "coefficient": vision_coefficient.tolist(),
            "intercept": vision_intercept,
            "residualSigma": 0.001,
            "modelChecksum": vision_checksum,
        }

        sources = [
            {
                "algorithm": "diffusion_scenarios",
                "symbol": "EURUSD",
                "modelVersion": diffusion_version,
                "modelType": "diffusion_scenario_5m",
                "architecture": "conditional_ridge_denoiser_ddpm_cpu_dual_timescale_v2",
                "inputContract": {
                    "version": DIFFUSION_CONTRACT,
                    "pointInTimeSafe": True,
                    "contextLength": 64,
                    "horizon": 5,
                },
                "portableArtifact": _checked(diffusion_payload),
            },
            {
                "algorithm": "cross_asset_gnn",
                "symbol": "GBPUSD",
                "modelVersion": gnn_version,
                "modelType": "cross_asset_sgc_5m",
                "architecture": "train_only_signed_adjacency_two_hop_sgc_ridge_cpu_v1",
                "inputContract": {
                    "version": GNN_INPUT_CONTRACT,
                    "pointInTimeSafe": True,
                    "contextLength": 32,
                    "horizon": 5,
                },
                "portableArtifact": _checked(gnn_payload),
            },
            {
                "algorithm": "candlestick_vision",
                "symbol": "XAUUSD",
                "modelVersion": vision_version,
                "modelType": "candlestick_patch_attention_5m",
                "architecture": "causal_raster_frozen_patch_self_attention_ridge_cpu_v1",
                "inputContract": {
                    "version": VISION_INPUT_CONTRACT,
                    "pointInTimeSafe": True,
                    "contextLength": 64,
                    "horizon": 5,
                },
                "portableArtifact": _checked(vision_payload),
            },
        ]
        result = run_stable_specialist_inference(
            {
                "operation": "specialist_stable_inference_bundle",
                "now": self.now,
                "maxStateAgeSeconds": 180,
                "assets": self.assets,
                "decisionContracts": self.contracts,
                "artifacts": sources,
            }
        )
        self.assertFalse(result["executionAllowed"])
        self.assertEqual(len(result["outputs"]), 3)
        self.assertTrue(all(value["status"] == "predicted" for value in result["outputs"]))
        self.assertEqual(
            [value["modelVersion"] for value in result["outputs"]],
            [diffusion_version, gnn_version, vision_version],
        )
        self.assertTrue(all(value["timestamp"] == self.now for value in result["outputs"]))

    def test_tampered_artifact_fails_closed(self) -> None:
        source = {
            "algorithm": "diffusion_scenarios",
            "symbol": "EURUSD",
            "modelVersion": "diffusion-test",
            "modelType": "diffusion_scenario_5m",
            "inputContract": {
                "version": DIFFUSION_CONTRACT,
                "pointInTimeSafe": True,
            },
            "portableArtifact": {
                "contractVersion": PORTABLE_ARTIFACT_CONTRACT,
                "artifactChecksum": "0" * 64,
            },
        }
        result = run_stable_specialist_inference(
            {
                "now": self.now,
                "assets": self.assets,
                "decisionContracts": self.contracts,
                "artifacts": [source],
            }
        )
        self.assertEqual(result["outputs"][0]["status"], "blocked")
        self.assertFalse(result["outputs"][0]["executionAllowed"])


if __name__ == "__main__":
    unittest.main()
