from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Sequence

import numpy as np


TEMPORAL_SPLIT_CONTRACT_VERSION = (
    "chronological-source-window-purged-locked-holdout-v2"
)


class TemporalSplitError(ValueError):
    """Raised when independent chronological evidence cannot be constructed."""


@dataclass(frozen=True)
class TemporalRange:
    start: int
    end: int

    @property
    def samples(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class ChronologicalSplitPlan:
    train: TemporalRange
    selection_validation: TemporalRange
    locked_holdout: TemporalRange
    embargoes: tuple[TemporalRange, TemporalRange]
    train_source_windows: tuple[str, ...]
    selection_source_windows: tuple[str, ...]
    locked_source_windows: tuple[str, ...]
    embargo_source_windows: tuple[str, ...]
    train_transitions: int
    selection_transitions: int
    locked_transitions: int
    contract_version: str = TEMPORAL_SPLIT_CONTRACT_VERSION

    @property
    def purged_samples(self) -> int:
        return sum(value.samples for value in self.embargoes)

    def metadata(self, timestamps: Sequence[str]) -> dict[str, object]:
        def describe(value: TemporalRange) -> dict[str, object]:
            return {
                "startIndex": value.start,
                "endIndexExclusive": value.end,
                "samples": value.samples,
                "firstTimestamp": timestamps[value.start],
                "lastTimestamp": timestamps[value.end - 1],
            }

        return {
            "contractVersion": self.contract_version,
            "chronological": True,
            "sourceWindowDisjoint": True,
            "transitionBoundaryPolicy": (
                "same-source-episode-and-exact-cadence-only"
            ),
            "selectionPolicy": "train-and-selection-validation-only",
            "finalEvaluationPolicy": "frozen-policy-on-locked-holdout-once",
            "stressPolicy": "locked-holdout-with-multiplied-friction-only",
            "train": {
                **describe(self.train),
                "transitions": self.train_transitions,
                "sourceWindows": list(self.train_source_windows),
            },
            "selectionValidation": {
                **describe(self.selection_validation),
                "transitions": self.selection_transitions,
                "sourceWindows": list(self.selection_source_windows),
            },
            "lockedHoldout": {
                **describe(self.locked_holdout),
                "transitions": self.locked_transitions,
                "sourceWindows": list(self.locked_source_windows),
            },
            "purgeEmbargo": {
                "samples": self.purged_samples,
                "sourceWindows": list(self.embargo_source_windows),
                "ranges": [describe(value) for value in self.embargoes],
            },
        }


@dataclass(frozen=True)
class _SourceWindowGroup:
    key: str
    start: int
    end: int


_SEGMENT_SUFFIX = re.compile(r":segment:\d+$")


def _source_window_key(episode_id: str) -> str:
    value = _SEGMENT_SUFFIX.sub("", episode_id.strip())
    if not value:
        raise TemporalSplitError("TEMPORAL_SOURCE_WINDOW_ID_INVALID")
    return value


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as error:
        raise TemporalSplitError("TEMPORAL_TIMESTAMP_INVALID") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _source_window_groups(episode_ids: Sequence[str]) -> list[_SourceWindowGroup]:
    groups: list[_SourceWindowGroup] = []
    seen: set[str] = set()
    start = 0
    current = _source_window_key(episode_ids[0])
    for index in range(1, len(episode_ids)):
        candidate = _source_window_key(episode_ids[index])
        if candidate == current:
            continue
        groups.append(_SourceWindowGroup(current, start, index))
        seen.add(current)
        if candidate in seen:
            # A source window that disappears and later reappears cannot be
            # allocated to one chronological partition without duplicating its
            # evidence across train/selection/holdout.
            raise TemporalSplitError(
                "TEMPORAL_SOURCE_WINDOW_NOT_CHRONOLOGICALLY_CONTIGUOUS"
            )
        current = candidate
        start = index
    groups.append(_SourceWindowGroup(current, start, len(episode_ids)))
    return groups


def _valid_transition_count(
    continuity: np.ndarray,
    value: TemporalRange,
) -> int:
    if value.samples < 2:
        return 0
    # The final row has no forward transition inside this partition even if a
    # malformed caller marked it true.  It is therefore deliberately excluded.
    return int(np.count_nonzero(continuity[value.start : value.end - 1]))


def build_chronological_split_plan(
    *,
    timestamps: Sequence[str] | None,
    episode_ids: Sequence[str] | None,
    next_is_contiguous: Sequence[bool] | np.ndarray | None,
    validation_fraction: float,
    minimum_train_samples: int = 400,
    minimum_selection_samples: int = 100,
    minimum_locked_samples: int = 100,
) -> ChronologicalSplitPlan:
    """Build disjoint train/selection/locked partitions with window embargoes.

    The two complete source windows between the three partitions are discarded.
    This is intentionally more conservative than clearing one boundary flag:
    no source window can contribute observations to two evidence roles, and no
    transition can bridge a source-window reset or a market-data gap.
    """

    if timestamps is None or episode_ids is None or next_is_contiguous is None:
        raise TemporalSplitError("TEMPORAL_SPLIT_METADATA_MISSING")
    length = len(timestamps)
    if length == 0 or len(episode_ids) != length or len(next_is_contiguous) != length:
        raise TemporalSplitError("TEMPORAL_SPLIT_METADATA_LENGTH_MISMATCH")
    if not 0.05 < validation_fraction < 0.5:
        raise TemporalSplitError("TEMPORAL_VALIDATION_FRACTION_INVALID")

    parsed_timestamps = [_parse_utc(value) for value in timestamps]
    if any(
        following < current
        for current, following in zip(parsed_timestamps, parsed_timestamps[1:])
    ):
        raise TemporalSplitError("TEMPORAL_TIMESTAMPS_NOT_CHRONOLOGICAL")

    continuity = np.asarray(next_is_contiguous, dtype=bool)
    if bool(continuity[-1]):
        raise TemporalSplitError("FINAL_TRANSITION_MUST_NOT_BE_CONTIGUOUS")
    for index in range(length - 1):
        same_episode = episode_ids[index] == episode_ids[index + 1]
        if bool(continuity[index]) != same_episode:
            raise TemporalSplitError("TEMPORAL_EPISODE_CONTINUITY_MISMATCH")
        if not continuity[index]:
            continue
        cadence = (parsed_timestamps[index + 1] - parsed_timestamps[index]).total_seconds()
        if cadence != 60:
            raise TemporalSplitError("TEMPORAL_EPISODE_TIMESTAMP_GAP")

    groups = _source_window_groups(episode_ids)
    # At least one source window per evidence partition plus two independent
    # embargo windows are mandatory.  A single long episode must fail closed;
    # slicing it three ways would make the locked tail correlated with training.
    if len(groups) < 5:
        raise TemporalSplitError(
            "INSUFFICIENT_TEMPORALLY_INDEPENDENT_SOURCE_WINDOWS"
        )

    target_train = length * (1.0 - (2.0 * validation_fraction))
    target_selection = length * validation_fraction
    target_locked = length * validation_fraction
    candidates: list[tuple[float, int, int, TemporalRange, TemporalRange, TemporalRange]] = []
    # `first` and `second` are entire source-window groups reserved as the
    # purge/embargo between train->selection and selection->locked evidence.
    for first in range(1, len(groups) - 3):
        for second in range(first + 2, len(groups) - 1):
            train = TemporalRange(0, groups[first].start)
            selection = TemporalRange(groups[first].end, groups[second].start)
            locked = TemporalRange(groups[second].end, length)
            if (
                train.samples < minimum_train_samples
                or selection.samples < minimum_selection_samples
                or locked.samples < minimum_locked_samples
            ):
                continue
            train_transitions = _valid_transition_count(continuity, train)
            selection_transitions = _valid_transition_count(continuity, selection)
            locked_transitions = _valid_transition_count(continuity, locked)
            if min(train_transitions, selection_transitions, locked_transitions) < 1:
                continue
            # Partitions must be strictly ordered in event time. Equal boundary
            # timestamps are duplicate evidence and cannot define a locked set.
            if not (
                parsed_timestamps[train.end - 1]
                < parsed_timestamps[selection.start]
                < parsed_timestamps[locked.start]
            ):
                continue
            score = (
                abs(train.samples - target_train) / max(1.0, target_train)
                + abs(selection.samples - target_selection) / max(1.0, target_selection)
                + abs(locked.samples - target_locked) / max(1.0, target_locked)
            )
            candidates.append((score, first, second, train, selection, locked))

    if not candidates:
        raise TemporalSplitError("TEMPORAL_PURGED_SPLIT_NOT_FEASIBLE")
    _, first, second, train, selection, locked = min(
        candidates,
        key=lambda value: (value[0], value[1], value[2]),
    )
    first_embargo = TemporalRange(groups[first].start, groups[first].end)
    second_embargo = TemporalRange(groups[second].start, groups[second].end)

    def keys(start: int, end: int) -> tuple[str, ...]:
        return tuple(group.key for group in groups[start:end])

    plan = ChronologicalSplitPlan(
        train=train,
        selection_validation=selection,
        locked_holdout=locked,
        embargoes=(first_embargo, second_embargo),
        train_source_windows=keys(0, first),
        selection_source_windows=keys(first + 1, second),
        locked_source_windows=keys(second + 1, len(groups)),
        embargo_source_windows=(groups[first].key, groups[second].key),
        train_transitions=_valid_transition_count(continuity, train),
        selection_transitions=_valid_transition_count(continuity, selection),
        locked_transitions=_valid_transition_count(continuity, locked),
    )
    evidence_sets = [
        set(plan.train_source_windows),
        set(plan.selection_source_windows),
        set(plan.locked_source_windows),
        set(plan.embargo_source_windows),
    ]
    if any(
        evidence_sets[left] & evidence_sets[right]
        for left in range(len(evidence_sets))
        for right in range(left + 1, len(evidence_sets))
    ):
        raise TemporalSplitError("TEMPORAL_SOURCE_WINDOW_LEAKAGE_DETECTED")
    return plan
