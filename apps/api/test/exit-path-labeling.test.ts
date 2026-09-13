import assert from 'node:assert/strict';
import test from 'node:test';
import {
  EXIT_PATH_LABEL_CONTRACT_VERSION,
  labelExitPath
} from '../src/execution/exit-path-labeling';

const at = (minute: number): string =>
  new Date(Date.UTC(2026, 0, 1, 0, minute)).toISOString();

test('labels adverse giveback before recovery as exit-now', () => {
  const labels = labelExitPath([
    { observationKey: 'a', observedAt: at(0), currentR: .70 },
    { observationKey: 'b', observedAt: at(1), currentR: .58 },
    { observationKey: 'c', observedAt: at(2), currentR: .40 },
    { observationKey: 'd', observedAt: at(3), currentR: .78 }
  ], .75);
  assert.equal(labels[0]?.label, 'exit_now');
  assert.equal(labels[0]?.firstPassageEvent, 'adverse_giveback');
  assert.ok((labels[0]?.exitAdvantageR ?? 0) > .25);
  assert.equal(labels[0]?.labelContractVersion, EXIT_PATH_LABEL_CONTRACT_VERSION);
});

test('labels favorable recovery before giveback as hold', () => {
  const labels = labelExitPath([
    { observationKey: 'a', observedAt: at(0), currentR: .30 },
    { observationKey: 'b', observedAt: at(1), currentR: .47 },
    { observationKey: 'c', observedAt: at(2), currentR: .05 }
  ], .05);
  assert.equal(labels[0]?.label, 'hold');
  assert.equal(labels[0]?.firstPassageEvent, 'favorable_recovery');
});

test('uses horizon value when neither barrier is reached', () => {
  const labels = labelExitPath([
    { observationKey: 'a', observedAt: at(0), currentR: .40 },
    { observationKey: 'b', observedAt: at(1), currentR: .36 },
    { observationKey: 'c', observedAt: at(2), currentR: .31 }
  ], .28, { adverseMoveR: .30, recoveryMoveR: .20 });
  assert.equal(labels[0]?.label, 'exit_now');
  assert.equal(labels[0]?.firstPassageEvent, 'terminal_value');
});

test('excludes paths with missing minute observations', () => {
  const labels = labelExitPath([
    { observationKey: 'a', observedAt: at(0), currentR: .50 },
    { observationKey: 'b', observedAt: at(3), currentR: .10 }
  ], .10);
  assert.equal(labels[0]?.maturity, 'excluded');
  assert.equal(labels[0]?.firstPassageEvent, 'data_gap');
  assert.equal(labels[0]?.exclusionReason, 'EXIT_PATH_MINUTE_GAP');
});

test('uses interval extremes and resolves an ambiguous dual barrier adversely', () => {
  const labels = labelExitPath([
    { observationKey: 'a', observedAt: '2026-01-01T00:00:00Z', currentR: .50 },
    {
      observationKey: 'b',
      observedAt: '2026-01-01T00:01:00Z',
      currentR: .55,
      intervalLowR: .20,
      intervalHighR: .80
    }
  ], .55);
  assert.equal(labels[0]?.label, 'exit_now');
  assert.equal(labels[0]?.firstPassageEvent, 'adverse_giveback');
});

test('keeps a first-passage event that occurs before a later data gap', () => {
  const labels = labelExitPath([
    { observationKey: 'a', observedAt: '2026-01-01T00:00:00Z', currentR: .50 },
    { observationKey: 'b', observedAt: '2026-01-01T00:01:00Z', currentR: .20 },
    { observationKey: 'c', observedAt: '2026-01-01T00:04:00Z', currentR: .60 }
  ], .60);
  assert.equal(labels[0]?.maturity, 'matured');
  assert.equal(labels[0]?.firstPassageEvent, 'adverse_giveback');
});
