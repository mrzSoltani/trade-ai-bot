import unittest
from unittest.mock import patch

from app.training_progress import (
    begin_training_progress,
    checkpoint_training_progress,
    current_training_progress,
    finish_training_progress,
    update_training_progress,
)


class TrainingProgressTests(unittest.TestCase):
    def test_progress_is_bounded_and_reports_eta(self) -> None:
        with patch("app.training_progress.monotonic", side_effect=[10.0, 20.0, 25.0]):
            begin_training_progress(
                run_id="patchtst-xau-5m",
                algorithm="patchtst",
                model_type="unified_market_5m",
                training_symbol="XAUUSD",
            )
            update_training_progress(
                stage="walk_forward_fit",
                percent=25.0,
                fold=1,
                totalFolds=3,
                seedIndex=2,
                totalSeeds=5,
                epoch=10,
                totalEpochs=20,
            )
            row = current_training_progress()
            self.assertIsNotNone(row)
            assert row is not None
            self.assertEqual(row["runId"], "patchtst-xau-5m")
            self.assertEqual(row["percent"], 25.0)
            self.assertEqual(row["etaSeconds"], 30)
            finish_training_progress("completed")
            completed = current_training_progress()
            assert completed is not None
            self.assertEqual(completed["percent"], 100.0)
            self.assertEqual(completed["stage"], "completed")
            self.assertEqual(completed["etaSeconds"], 0)

    def test_checkpoint_pause_retains_global_percent(self) -> None:
        with patch("app.training_progress.monotonic", side_effect=[10.0, 20.0, 21.0]):
            begin_training_progress(
                run_id="patchtst-eurusd-5m",
                algorithm="patchtst",
                model_type="unified_market_5m",
                training_symbol="EURUSD",
            )
            update_training_progress(
                stage="walk_forward_fit",
                percent=18.75,
                completedEvaluations=3,
                totalEvaluations=16,
            )
            checkpoint_training_progress()

            paused = current_training_progress()
            assert paused is not None
            self.assertEqual(paused["stage"], "chunk_checkpointed")
            self.assertEqual(paused["percent"], 18.75)
            self.assertIsNone(paused["etaSeconds"])


if __name__ == "__main__":
    unittest.main()
