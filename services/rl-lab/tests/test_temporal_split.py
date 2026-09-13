import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import unittest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from app.temporal_split import (
    TEMPORAL_SPLIT_CONTRACT_VERSION,
    TemporalSplitError,
    build_chronological_split_plan,
)


def temporal_rows(
    windows: int = 10,
    rows_per_window: int = 100,
) -> tuple[list[str], list[str], list[bool]]:
    cursor = datetime(2025, 1, 1, tzinfo=timezone.utc)
    timestamps: list[str] = []
    episode_ids: list[str] = []
    continuity: list[bool] = []
    for window in range(windows):
        for row in range(rows_per_window):
            timestamps.append((cursor + timedelta(minutes=row)).isoformat())
            episode_ids.append(f"EURUSD:history-window:{window}:segment:0")
            continuity.append(row < rows_per_window - 1)
        cursor += timedelta(minutes=rows_per_window + 30)
    continuity[-1] = False
    return timestamps, episode_ids, continuity


class ChronologicalSplitTests(unittest.TestCase):
    def test_builds_three_disjoint_roles_with_two_window_embargoes(self) -> None:
        timestamps, episode_ids, continuity = temporal_rows()
        plan = build_chronological_split_plan(
            timestamps=timestamps,
            episode_ids=episode_ids,
            next_is_contiguous=continuity,
            validation_fraction=0.2,
        )
        self.assertEqual(plan.contract_version, TEMPORAL_SPLIT_CONTRACT_VERSION)
        self.assertGreaterEqual(plan.train.samples, 400)
        self.assertGreaterEqual(plan.selection_validation.samples, 100)
        self.assertGreaterEqual(plan.locked_holdout.samples, 100)
        self.assertEqual(len(plan.embargo_source_windows), 2)
        roles = [
            set(plan.train_source_windows),
            set(plan.selection_source_windows),
            set(plan.locked_source_windows),
            set(plan.embargo_source_windows),
        ]
        for left in range(len(roles)):
            for right in range(left + 1, len(roles)):
                self.assertFalse(roles[left] & roles[right])
        self.assertLess(plan.train.end, plan.selection_validation.start)
        self.assertLess(plan.selection_validation.end, plan.locked_holdout.start)
        self.assertEqual(
            plan.purged_samples,
            sum(value.samples for value in plan.embargoes),
        )

    def test_single_source_episode_cannot_be_sliced_into_fake_evidence(self) -> None:
        timestamps, _, continuity = temporal_rows(windows=1, rows_per_window=800)
        with self.assertRaisesRegex(
            TemporalSplitError,
            "INSUFFICIENT_TEMPORALLY_INDEPENDENT_SOURCE_WINDOWS",
        ):
            build_chronological_split_plan(
                timestamps=timestamps,
                episode_ids=["one:segment:0"] * 800,
                next_is_contiguous=continuity,
                validation_fraction=0.2,
            )

    def test_nonchronological_rows_fail_closed(self) -> None:
        timestamps, episode_ids, continuity = temporal_rows()
        timestamps[501], timestamps[502] = timestamps[502], timestamps[501]
        with self.assertRaisesRegex(
            TemporalSplitError,
            "TEMPORAL_TIMESTAMPS_NOT_CHRONOLOGICAL",
        ):
            build_chronological_split_plan(
                timestamps=timestamps,
                episode_ids=episode_ids,
                next_is_contiguous=continuity,
                validation_fraction=0.2,
            )

    def test_reappearing_source_window_fails_closed(self) -> None:
        timestamps, episode_ids, continuity = temporal_rows()
        for index in range(200, 300):
            episode_ids[index] = "EURUSD:history-window:0:segment:1"
        # Preserve truthful continuity flags at the changed source boundaries.
        continuity[199] = False
        continuity[299] = False
        with self.assertRaisesRegex(
            TemporalSplitError,
            "TEMPORAL_SOURCE_WINDOW_NOT_CHRONOLOGICALLY_CONTIGUOUS",
        ):
            build_chronological_split_plan(
                timestamps=timestamps,
                episode_ids=episode_ids,
                next_is_contiguous=continuity,
                validation_fraction=0.2,
            )

    def test_transition_marked_across_window_boundary_is_rejected(self) -> None:
        timestamps, episode_ids, continuity = temporal_rows()
        continuity[99] = True
        with self.assertRaisesRegex(
            TemporalSplitError,
            "TEMPORAL_EPISODE_CONTINUITY_MISMATCH",
        ):
            build_chronological_split_plan(
                timestamps=timestamps,
                episode_ids=episode_ids,
                next_is_contiguous=continuity,
                validation_fraction=0.2,
            )

    def test_missing_temporal_metadata_fails_closed(self) -> None:
        with self.assertRaisesRegex(
            TemporalSplitError,
            "TEMPORAL_SPLIT_METADATA_MISSING",
        ):
            build_chronological_split_plan(
                timestamps=None,
                episode_ids=None,
                next_is_contiguous=None,
                validation_fraction=0.2,
            )


if __name__ == "__main__":
    unittest.main()
