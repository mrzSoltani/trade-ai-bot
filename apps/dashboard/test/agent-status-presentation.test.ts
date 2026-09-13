import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import {
  HeavyResearchQueueCard,
  HybridRlCard,
  ResearchShadowAgentsSection,
  isLegacyFastLaneSuperseded,
  isOperationalAgentVisible,
  isResearchShadowAgentVisible,
  presentAgentState,
  presentHybridRlState
} from '../components/live-control-room';
import type { LiveAgent, UnifiedMarketStatus } from '../lib/api';

const agent = (overrides: Partial<LiveAgent>): LiveAgent => ({
  id: 'fixture',
  label: 'Fixture agent',
  role: 'fixture',
  description: 'fixture',
  inputs: [],
  outputs: [],
  status: 'waiting',
  phase: 'scheduled',
  detail: 'fixture',
  ...overrides
});

test('legacy lock is presented as superseded by Unified, not a generic disabled agent', () => {
  const legacy = agent({
    id: 'fast_scalp_inference',
    status: 'disabled',
    phase: 'legacy_lane_locked',
    heartbeatState: 'alive',
    activationState: 'superseded',
    lastHeartbeatAt: '2026-07-25T12:00:00.000Z'
  });
  const presentation = presentAgentState(legacy);

  assert.equal(presentation.label, 'جایگزین‌شده توسط Unified');
  assert.equal(presentation.phase, 'جایگزین‌شده توسط Unified');
  assert.equal(presentation.activation, 'superseded');
  assert.equal(presentation.heartbeatLabel, 'heartbeat زنده');
  assert.equal(isLegacyFastLaneSuperseded([legacy]), true);
});

test('configuration-disabled agents remain distinct from superseded lanes', () => {
  const optional = agent({
    id: 'foundation_model',
    status: 'disabled',
    phase: 'disabled_by_config',
    heartbeatState: 'alive',
    activationState: 'disabled_by_config',
    lastHeartbeatAt: '2026-07-25T12:00:00.000Z'
  });
  const presentation = presentAgentState(optional);

  assert.equal(presentation.label, 'در تنظیمات غیرفعال');
  assert.equal(presentation.activation, 'disabled_by_config');
  assert.equal(isLegacyFastLaneSuperseded([optional]), false);
});

test('operational room hides independent legacy, RL executor and optional challenger cards', () => {
  const hidden = [
    agent({ id: 'fast_scalp_training', status: 'disabled', phase: 'legacy_lane_locked', activationState: 'superseded' }),
    agent({ id: 'fast_scalp_inference', status: 'disabled', phase: 'legacy_lane_locked', activationState: 'superseded' }),
    agent({ id: 'rl_demo_trader', status: 'disabled', phase: 'disabled_by_config', activationState: 'disabled_by_config' }),
    agent({ id: 'unified_neural_challenger', status: 'disabled', phase: 'disabled_by_config', activationState: 'disabled_by_config' }),
    agent({ id: 'unified_sequence_inference', status: 'disabled', phase: 'disabled_by_config', activationState: 'disabled_by_config' }),
    agent({ id: 'unified_patchtst_inference', status: 'disabled', phase: 'disabled_by_config', activationState: 'disabled_by_config' }),
    agent({ id: 'foundation_model', status: 'disabled', phase: 'disabled_by_config', activationState: 'disabled_by_config' }),
    agent({ id: 'arbitrary_dynamic_agent', status: 'waiting' })
  ];

  assert.deepEqual(hidden.map(isOperationalAgentVisible), hidden.map(() => false));
});

test('required Unified components remain visible when running, waiting or failed', () => {
  const required = [
    agent({ id: 'unified_market_inference', status: 'error', phase: 'inference_failed' }),
    agent({ id: 'rl_training', status: 'waiting', phase: 'scheduled' }),
    agent({ id: 'risk_guard', status: 'stale', phase: 'armed', heartbeatState: 'stale' }),
    agent({ id: 'exit_policy_learning', status: 'blocked', phase: 'quality_gate' }),
    agent({ id: 'market_sync', status: 'healthy', phase: 'idle' }),
    agent({ id: 'news_collector', status: 'healthy', phase: 'scheduled' }),
    agent({ id: 'economic_calendar', status: 'healthy', phase: 'scheduled' })
  ];

  assert.deepEqual(required.map(isOperationalAgentVisible), required.map(() => true));
});

test('selected Shadow heartbeats are visible only in the explicit research section', () => {
  const research = [
    agent({
      id: 'entry_quality_shadow_challenger',
      label: 'رقیب کیفیت ورود',
      status: 'healthy',
      phase: 'shadow_evaluation'
    }),
    agent({
      id: 'momentum_thesis_exit_shadow',
      label: 'ناظر خروج مومنتوم',
      status: 'waiting',
      phase: 'shadow_evaluation'
    }),
    agent({
      id: 'trade_path_quality_shadow',
      label: 'کیفیت مسیر معامله',
      status: 'waiting',
      phase: 'mature_path_analysis'
    }),
    agent({
      id: 'past_trade_memory_shadow',
      label: 'حافظه معاملات گذشته',
      status: 'waiting',
      phase: 'causal_memory_refresh'
    })
  ];

  assert.deepEqual(research.map(isOperationalAgentVisible), [false, false, false, false]);
  assert.deepEqual(research.map(isResearchShadowAgentVisible), [true, true, true, true]);
  assert.equal(isResearchShadowAgentVisible(agent({ id: 'arbitrary_research_agent' })), false);

  const markup = renderToStaticMarkup(createElement(ResearchShadowAgentsSection, { agents: research }));
  assert.match(markup, /data-agent-scope="research-shadow"/);
  assert.match(markup, /رقیب کیفیت ورود · پژوهشی/);
  assert.match(markup, /ناظر خروج مومنتوم · پژوهشی/);
  assert.match(markup, /کیفیت مسیر معامله · پژوهشی/);
  assert.match(markup, /حافظه معاملات گذشته · پژوهشی/);
  assert.match(markup, /بدون اختیار اجرا/);
  assert.match(markup, /جزو اجزای الزامی تولید یا زنجیرهٔ اجرای سفارش نیستند/);
});

test('only the active shared exit manager survives the Fast legacy name', () => {
  assert.equal(isOperationalAgentVisible(agent({
    id: 'fast_scalp_exit',
    status: 'healthy',
    phase: 'watching_unified_demo_positions',
    activationState: 'enabled'
  })), true);
  assert.equal(isOperationalAgentVisible(agent({
    id: 'fast_scalp_exit',
    status: 'disabled',
    phase: 'legacy_lane_locked',
    activationState: 'superseded'
  })), false);
});

test('future Unified dynamic components must be enabled before entering operations', () => {
  assert.equal(isOperationalAgentVisible(agent({
    id: 'unified_rl_critic',
    status: 'healthy',
    phase: 'shadow',
    activationState: 'enabled'
  })), true);
  assert.equal(isOperationalAgentVisible(agent({
    id: 'unified_rl_critic',
    status: 'disabled',
    phase: 'disabled_by_config',
    activationState: 'disabled_by_config'
  })), false);
});

test('heavy research queue card renders only real orchestrator heartbeat metrics', () => {
  const unavailable = renderToStaticMarkup(createElement(HeavyResearchQueueCard, {
    orchestrator: agent({ id: 'orchestrator', metrics: { settingsRevision: 3 } })
  }));
  assert.equal(unavailable, '');

  const available = renderToStaticMarkup(createElement(HeavyResearchQueueCard, {
    orchestrator: agent({
      id: 'orchestrator',
      status: 'healthy',
      heartbeatState: 'alive',
      lastHeartbeatAt: '2026-08-11T09:15:00.000Z',
      metrics: {
        heavyQueuePending: 4,
        heavyQueueOverdue: 1,
        heavyRuntimeOverdue: 0,
        activeTask: 'unified_patchtst_training',
        activeRuntimeSeconds: 900,
        activeMaxRuntimeSeconds: 1800,
        oldestPendingAgeSeconds: 320
      }
    })
  }));
  assert.match(available, /data-heavy-queue="real-heartbeat-metrics"/);
  assert.match(available, /unified_patchtst_training/);
  assert.match(available, /oldest wait/);
  assert.match(available, /۳۲۰s/);
  assert.match(available, /نیازمند بررسی تأخیر/);
});

test('heavy research queue marks a stale orchestrator snapshot as frozen and hides live age assertions', () => {
  const frozen = renderToStaticMarkup(createElement(HeavyResearchQueueCard, {
    orchestrator: agent({
      id: 'orchestrator',
      status: 'stale',
      heartbeatState: 'stale',
      lastHeartbeatAt: '2026-08-11T09:17:32.000Z',
      metrics: {
        heavyQueuePending: 13,
        heavyQueueOverdue: 3,
        heavyRuntimeOverdue: 0,
        activeTask: 'neural_tabm_training',
        activeRuntimeSeconds: 5_738,
        activeMaxRuntimeSeconds: 64_800,
        oldestPendingAgeSeconds: 5_946
      }
    })
  }));

  assert.match(frozen, /data-heavy-queue="frozen-heartbeat-snapshot"/);
  assert.match(frozen, /data-snapshot-state="frozen"/);
  assert.match(frozen, /snapshot منجمد/);
  assert.match(frozen, /2026-08-11T09:17:32.000Z/);
  assert.match(frozen, /live-error/);
  assert.match(frozen, /snapshot active/);
  assert.match(frozen, /snapshot depth/);
  assert.doesNotMatch(frozen, /<b>oldest wait<\/b>/);
  assert.doesNotMatch(frozen, /<b>queue overdue<\/b>/);
  assert.doesNotMatch(frozen, /<b>runtime overdue<\/b>/);
  assert.doesNotMatch(frozen, /<b>runtime<\/b>/);
});

test('RL quality-gate rejection is warning-only while a real stale heartbeat remains red', () => {
  const healthyTraining = agent({
    id: 'rl_training',
    status: 'blocked',
    phase: 'quality_gate_rejected',
    heartbeatState: 'alive',
    lastHeartbeatAt: '2026-08-11T09:20:00.000Z'
  });
  assert.deepEqual(presentHybridRlState(false, true, healthyTraining), {
    label: 'Shadow / ارزیابی پژوهشی',
    runtimeFailure: false,
    visual: 'waiting'
  });

  const status: UnifiedMarketStatus = {
    hybridPolicy: {
      influenceStage: 'shadow',
      latestPolicy: {
        policyVersion: 'rl-ppo-test',
        algorithm: 'ppo',
        status: 'rejected',
        compatible: false,
        contractMatched: true,
        qualityGatePassed: false,
        compatibilityReasons: ['RL_POLICY_STATUS_NOT_ELIGIBLE', 'RL_POLICY_QUALITY_GATE_FAILED']
      }
    }
  };
  const rejected = renderToStaticMarkup(createElement(HybridRlCard, { status, training: healthyTraining }));
  assert.match(rejected, /dot-waiting/);
  assert.match(rejected, /live-waiting/);
  assert.match(rejected, /agent-warning/);
  assert.doesNotMatch(rejected, /agent-error/);

  const staleTraining = agent({
    id: 'rl_training',
    status: 'stale',
    phase: 'scheduled_input_check',
    heartbeatState: 'stale',
    lastHeartbeatAt: '2026-08-11T09:17:32.000Z'
  });
  const stale = renderToStaticMarkup(createElement(HybridRlCard, { status, training: staleTraining }));
  assert.match(stale, /dot-error/);
  assert.match(stale, /live-error/);
  assert.match(stale, /heartbeat آموزش RL قدیمی/);
  assert.match(stale, /agent-error/);
  assert.match(stale, /agent-warning/);
});
