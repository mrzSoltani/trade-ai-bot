import assert from 'node:assert/strict';
import test from 'node:test';
import { buildNumericEventContext } from '../src/numeric-event-context';

test('numeric event context exposes a causal post-release surprise and prior', () => {
  const featureNames = [
    'cal_post_high_5m',
    'cal_last_actual_known',
    'cal_last_surprise_z_oriented',
    'cal_last_surprise_z_abs',
    'cal_last_revision_z',
    'cal_last_event_importance',
    'cal_last_data_quality',
    'cal_hist_mean_move_5m',
    'cal_hist_hit_rate_5m',
    'cal_hist_abs_move_5m',
    'cal_hist_sample_confidence',
    'cal_hist_mean_move_15m',
    'cal_hist_hit_rate_15m',
    'cal_last_actual_revision_delta'
  ];
  const context = buildNumericEventContext({
    featureNames,
    features: [1, 1, .8, .8, .1, 1, 1, .2, .65, .3, 1, .1, .6, .05],
    calendarQuality: 'observed',
    calendarEventTypeId: 'USD_NONFARM_PAYROLLS',
    isNewsBlackout: true
  });
  assert.equal(context.phase, 'post_release_5m');
  assert.equal(context.actualKnown, true);
  assert.equal(context.eventTypeId, 'USD_NONFARM_PAYROLLS');
  assert.ok(context.directionalSupport > 0);
  assert.equal(context.blackout, true);
});

test('pre-release and missing contexts never invent directional support', () => {
  const pre = buildNumericEventContext({
    featureNames: [
      'cal_upcoming_high_5m',
      'cal_last_actual_known',
      'cal_last_surprise_z_oriented'
    ],
    features: [1, 1, 1],
    calendarQuality: 'observed'
  });
  assert.equal(pre.phase, 'pre_release_5m');
  assert.equal(pre.directionalSupport, 0);

  const missing = buildNumericEventContext({
    featureNames: [],
    features: [],
    calendarQuality: 'missing'
  });
  assert.equal(missing.phase, 'missing');
  assert.equal(missing.actualKnown, false);
  assert.equal(missing.directionalSupport, 0);
});
