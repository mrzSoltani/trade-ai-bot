import assert from 'node:assert/strict';
import test from 'node:test';
import { applySessionFactorCalibration } from '../src/adaptive-factor-calibrator';

const evidence = (samples = 120, independentDays = 8) => [{
  symbol: 'EURUSD',
  session: 'london',
  samples,
  independentDays,
  factors: [{
    factor: 'momentumSupport',
    samples,
    status: 'reviewable',
    reliability: .75,
    score: .20
  }]
}];

test('session factor calibration preserves no-trade mass and stays bounded', () => {
  const result = applySessionFactorCalibration({
    enabled: true,
    symbol: 'EURUSD',
    session: 'london',
    buyProbability: .36,
    sellProbability: .24,
    buySnapshot: { factors: { momentumSupport: .8 } },
    sellSnapshot: { factors: { momentumSupport: -.8 } },
    sessions: evidence()
  });
  assert.equal(result.applied, true);
  assert.ok(Math.abs(result.buyProbability + result.sellProbability - .60) < 1e-9);
  assert.ok(result.conditionalShift > 0);
  assert.ok(result.conditionalShift <= .040000001);
});

test('session factor calibration remains inert without independent evidence', () => {
  const result = applySessionFactorCalibration({
    enabled: true,
    symbol: 'EURUSD',
    session: 'london',
    buyProbability: .36,
    sellProbability: .24,
    buySnapshot: { factors: { momentumSupport: .8 } },
    sellSnapshot: { factors: { momentumSupport: -.8 } },
    sessions: evidence(120, 2)
  });
  assert.equal(result.applied, false);
  assert.equal(result.reason, 'SESSION_EVIDENCE_NOT_READY');
  assert.equal(result.buyProbability, .36);
  assert.equal(result.sellProbability, .24);
});

test('one symbol cannot borrow another symbol calibration evidence', () => {
  const result = applySessionFactorCalibration({
    enabled: true,
    symbol: 'EURUSD',
    session: 'london',
    buyProbability: .36,
    sellProbability: .24,
    buySnapshot: { factors: { momentumSupport: .8 } },
    sellSnapshot: { factors: { momentumSupport: -.8 } },
    sessions: [{ ...evidence()[0]!, symbol: 'XAUUSD' }]
  });
  assert.equal(result.applied, false);
  assert.equal(result.reason, 'SESSION_EVIDENCE_NOT_READY');
  assert.equal(result.symbol, 'EURUSD');
});

test('direction-relative trap timing can calibrate only after the evidence gate', () => {
  const result = applySessionFactorCalibration({
    enabled: true,
    symbol: 'EURUSD',
    session: 'london',
    buyProbability: .36,
    sellProbability: .24,
    buySnapshot: { factors: { marketTrapRiskProxy: .9 } },
    sellSnapshot: { factors: { marketTrapRiskProxy: .1 } },
    sessions: [{
      symbol: 'EURUSD',
      session: 'london',
      samples: 140,
      independentDays: 9,
      factors: [{
        factor: 'marketTrapRiskProxy',
        samples: 140,
        status: 'reviewable',
        reliability: .8,
        score: -.2
      }]
    }]
  });

  assert.equal(result.applied, true);
  assert.ok(result.conditionalShift < 0);
  assert.ok(result.conditionalShift >= -.040000001);
  assert.ok(Math.abs(result.buyProbability + result.sellProbability - .60) < 1e-9);
});

test('source reliability is telemetry and cannot become a directional vote', () => {
  const result = applySessionFactorCalibration({
    enabled: true,
    symbol: 'EURUSD',
    session: 'london',
    buyProbability: .36,
    sellProbability: .24,
    buySnapshot: { factors: { evidenceReliability: .9 } },
    sellSnapshot: { factors: { evidenceReliability: .2 } },
    sessions: [{
      symbol: 'EURUSD',
      session: 'london',
      samples: 140,
      independentDays: 9,
      factors: [{
        factor: 'evidenceReliability',
        samples: 140,
        status: 'reviewable',
        reliability: .9,
        score: .4
      }]
    }]
  });

  assert.equal(result.applied, false);
  assert.equal(result.reason, 'NO_ELIGIBLE_FACTORS');
  assert.equal(result.buyProbability, .36);
  assert.equal(result.sellProbability, .24);
});

test('missing factor scores or one-sided snapshots are not converted to zero evidence', () => {
  const base = {
    enabled: true,
    symbol: 'EURUSD',
    session: 'london',
    buyProbability: .36,
    sellProbability: .24,
    sessions: [{
      symbol: 'EURUSD',
      session: 'london',
      samples: 140,
      independentDays: 9,
      factors: [{
        factor: 'momentumSupport',
        samples: 140,
        status: 'reviewable',
        reliability: .8,
        score: null
      }]
    }]
  };
  const missingScore = applySessionFactorCalibration({
    ...base,
    buySnapshot: { factors: { momentumSupport: .8 } },
    sellSnapshot: { factors: { momentumSupport: -.8 } }
  });
  const missingSellValue = applySessionFactorCalibration({
    ...base,
    sessions: evidence(),
    buySnapshot: { factors: { momentumSupport: .8 } },
    sellSnapshot: { factors: {} }
  });

  assert.equal(missingScore.reason, 'NO_ELIGIBLE_FACTORS');
  assert.equal(missingScore.applied, false);
  assert.equal(missingSellValue.reason, 'NO_ELIGIBLE_FACTORS');
  assert.equal(missingSellValue.applied, false);
});
