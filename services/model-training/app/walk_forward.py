from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence


WindowMode = Literal["expanding", "rolling"]


@dataclass(frozen=True)
class IndexWindow:
    start: int
    stop: int

    @property
    def sample_count(self) -> int:
        return self.stop - self.start

    def as_slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True)
class WalkForwardFold:
    index: int
    train: IndexWindow
    purge: IndexWindow
    calibration: IndexWindow
    embargo: IndexWindow
    validation: IndexWindow


@dataclass(frozen=True)
class WalkForwardPlan:
    folds: tuple[WalkForwardFold, ...]
    development: IndexWindow
    final_training: IndexWindow
    holdout_purge: IndexWindow
    holdout_embargo: IndexWindow
    locked_holdout: IndexWindow
    timestamp_group_count: int
    purge_groups: int
    embargo_groups: int
    window_mode: WindowMode


def _group_boundaries(timestamps: Sequence[str]) -> list[int]:
    if not timestamps:
        raise ValueError("WALK_FORWARD_TIMESTAMPS_REQUIRED")
    boundaries = [0]
    for index in range(1, len(timestamps)):
        if timestamps[index] != timestamps[index - 1]:
            boundaries.append(index)
    boundaries.append(len(timestamps))
    return boundaries


def _window(boundaries: Sequence[int], start_group: int, stop_group: int) -> IndexWindow:
    return IndexWindow(boundaries[start_group], boundaries[stop_group])


def _assert_non_overlapping(plan: WalkForwardPlan) -> None:
    for fold in plan.folds:
        windows = (
            fold.train,
            fold.purge,
            fold.calibration,
            fold.embargo,
            fold.validation,
        )
        if any(window.sample_count <= 0 for window in windows):
            raise ValueError("EMPTY_WALK_FORWARD_WINDOW")
        if any(left.stop > right.start for left, right in zip(windows, windows[1:])):
            raise ValueError("WALK_FORWARD_WINDOW_OVERLAP")
        if fold.validation.stop > plan.development.stop:
            raise ValueError("WALK_FORWARD_ESCAPES_DEVELOPMENT_SET")
    final_windows = (
        plan.development,
        plan.holdout_purge,
        plan.holdout_embargo,
        plan.locked_holdout,
    )
    if any(left.stop > right.start for left, right in zip(final_windows, final_windows[1:])):
        raise ValueError("LOCKED_HOLDOUT_WINDOW_OVERLAP")
    if (
        plan.final_training.start < plan.development.start
        or plan.final_training.stop > plan.development.stop
        or plan.final_training.sample_count <= 0
    ):
        raise ValueError("FINAL_TRAINING_WINDOW_ESCAPES_DEVELOPMENT_SET")


def build_walk_forward_plan(
    timestamps: Sequence[str],
    *,
    fold_count: int,
    holdout_fraction: float,
    purge_groups: int,
    embargo_groups: int,
    window_mode: WindowMode,
    rolling_train_groups: int | None = None,
    minimum_initial_train_groups: int = 2,
) -> WalkForwardPlan:
    """Create causal, group-aware rolling evaluation windows.

    Equal timestamps are treated as one indivisible group, so observations for
    different symbols at the same market instant cannot cross a boundary.
    Every fold has a calibration window that is separate from its truly
    out-of-sample validation window.  The tail holdout is excluded from every
    fold and from the final artifact fit.
    """

    if fold_count < 1:
        raise ValueError("WALK_FORWARD_FOLD_COUNT_MUST_BE_POSITIVE")
    if not 0 < holdout_fraction < 0.5:
        raise ValueError("INVALID_LOCKED_HOLDOUT_FRACTION")
    if purge_groups < 1:
        raise ValueError("PURGE_MUST_BE_AT_LEAST_ONE_TIMESTAMP_GROUP")
    if embargo_groups < 1:
        raise ValueError("EMBARGO_MUST_BE_AT_LEAST_ONE_TIMESTAMP_GROUP")
    if window_mode not in ("expanding", "rolling"):
        raise ValueError("INVALID_WALK_FORWARD_WINDOW_MODE")
    if window_mode == "rolling" and (
        rolling_train_groups is None or rolling_train_groups < 2
    ):
        raise ValueError("ROLLING_TRAIN_GROUPS_MUST_BE_AT_LEAST_TWO")
    if minimum_initial_train_groups < 2:
        raise ValueError("MINIMUM_INITIAL_TRAIN_GROUPS_MUST_BE_AT_LEAST_TWO")

    boundaries = _group_boundaries(timestamps)
    group_count = len(boundaries) - 1
    holdout_groups = max(1, int(group_count * holdout_fraction))
    holdout_start_group = group_count - holdout_groups
    development_stop_group = holdout_start_group - purge_groups - embargo_groups

    # We need one initial training block and, for each fold, distinct
    # calibration and validation blocks plus their causal gaps.
    minimum_groups = (
        2
        + (fold_count * (purge_groups + embargo_groups + 2))
        + purge_groups
        + embargo_groups
        + holdout_groups
    )
    if group_count < minimum_groups or development_stop_group < 2:
        raise ValueError("INSUFFICIENT_TIMESTAMP_GROUPS_FOR_WALK_FORWARD")

    # Reserve every causal gap before sizing calibration/validation blocks.
    # The previous formula sized evaluation windows from the whole
    # development range and only subtracted purge/embargo afterwards. Large
    # sequence-overlap gaps (63 + horizon bars) could therefore consume the
    # entire initial training block even when the dataset had ample timestamp
    # groups. Dividing the non-gap budget preserves all gaps and retains
    # roughly one quarter of usable groups for the initial expanding fit.
    fold_gap_groups = fold_count * (purge_groups + embargo_groups)
    non_gap_development_groups = development_stop_group - fold_gap_groups
    evaluation_groups = max(
        1,
        non_gap_development_groups // ((2 * fold_count) + 2),
    )
    # Rare directional labels can appear after the default warm-up boundary.
    # A model cannot be fit on a training window that has never observed one
    # of its declared classes.  The caller may therefore require a larger
    # *causal* initial training prefix.  Shrink only the later calibration and
    # validation blocks; locked holdout and every purge/embargo gap remain
    # unchanged.  The requirement is derived from the first chronological
    # prefix containing all classes, never from a future validation score.
    if minimum_initial_train_groups > 2:
        maximum_evaluation_groups = (
            development_stop_group
            - fold_gap_groups
            - minimum_initial_train_groups
        ) // (2 * fold_count)
        if maximum_evaluation_groups < 1:
            raise ValueError(
                "INSUFFICIENT_GROUPS_AFTER_LABEL_COMPLETE_TRAINING_PREFIX"
            )
        evaluation_groups = min(
            evaluation_groups,
            maximum_evaluation_groups,
        )
    required_tail = fold_count * (
        purge_groups + evaluation_groups + embargo_groups + evaluation_groups
    )
    first_train_stop = development_stop_group - required_tail
    if first_train_stop < minimum_initial_train_groups:
        raise ValueError("INSUFFICIENT_INITIAL_TRAINING_GROUPS")

    folds: list[WalkForwardFold] = []
    cursor = first_train_stop
    for index in range(fold_count):
        train_stop = cursor
        train_start = (
            0
            if window_mode == "expanding"
            else max(0, train_stop - int(rolling_train_groups or 0))
        )
        purge_start = train_stop
        calibration_start = purge_start + purge_groups
        calibration_stop = calibration_start + evaluation_groups
        embargo_start = calibration_stop
        validation_start = embargo_start + embargo_groups
        validation_stop = validation_start + evaluation_groups
        folds.append(
            WalkForwardFold(
                index=index,
                train=_window(boundaries, train_start, train_stop),
                purge=_window(boundaries, purge_start, calibration_start),
                calibration=_window(
                    boundaries,
                    calibration_start,
                    calibration_stop,
                ),
                embargo=_window(boundaries, embargo_start, validation_start),
                validation=_window(boundaries, validation_start, validation_stop),
            )
        )
        cursor = validation_stop

    if cursor != development_stop_group:
        raise ValueError("WALK_FORWARD_PLAN_DID_NOT_CONSUME_DEVELOPMENT_SET")

    plan = WalkForwardPlan(
        folds=tuple(folds),
        development=_window(boundaries, 0, development_stop_group),
        final_training=_window(
            boundaries,
            (
                0
                if window_mode == "expanding"
                else max(
                    0,
                    development_stop_group - int(rolling_train_groups or 0),
                )
            ),
            development_stop_group,
        ),
        holdout_purge=_window(
            boundaries,
            development_stop_group,
            development_stop_group + purge_groups,
        ),
        holdout_embargo=_window(
            boundaries,
            development_stop_group + purge_groups,
            holdout_start_group,
        ),
        locked_holdout=_window(boundaries, holdout_start_group, group_count),
        timestamp_group_count=group_count,
        purge_groups=purge_groups,
        embargo_groups=embargo_groups,
        window_mode=window_mode,
    )
    _assert_non_overlapping(plan)
    return plan
