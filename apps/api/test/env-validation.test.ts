import assert from 'node:assert/strict';
import test from 'node:test';

import { validateEnvironment } from '../src/config/env.validation';

test('exit-policy historical hybrid source is accepted by API startup validation', () => {
  const environment = validateEnvironment({
    EXIT_POLICY_TRAINING_SOURCE: 'hybrid'
  });

  assert.equal(environment.EXIT_POLICY_TRAINING_SOURCE, 'hybrid');
});

test('exit-policy source remains a closed allowlist', () => {
  assert.throws(
    () => validateEnvironment({ EXIT_POLICY_TRAINING_SOURCE: 'live' }),
    /EXIT_POLICY_TRAINING_SOURCE/
  );
});

test('API binds to loopback by default and requires an explicit all-interface override', () => {
  assert.equal(validateEnvironment({}).API_BIND_HOST, '127.0.0.1');
  assert.equal(validateEnvironment({ API_BIND_HOST: '0.0.0.0' }).API_BIND_HOST, '0.0.0.0');
  assert.throws(() => validateEnvironment({ API_BIND_HOST: '192.0.2.1' }));
});

test('learning-canary Demo drawdown bypass is default-off and explicit-only', () => {
  assert.equal(
    validateEnvironment({}).UNIFIED_LEARNING_CANARY_DEMO_DRAWDOWN_BYPASS_ENABLED,
    false
  );
  assert.equal(
    validateEnvironment({
      UNIFIED_LEARNING_CANARY_DEMO_DRAWDOWN_BYPASS_ENABLED: 'true'
    }).UNIFIED_LEARNING_CANARY_DEMO_DRAWDOWN_BYPASS_ENABLED,
    true
  );
});
