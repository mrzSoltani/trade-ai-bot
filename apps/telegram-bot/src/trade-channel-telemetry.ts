import type { TradeChannelPollResult } from './trade-channel-publisher';

export type TradeChannelPollTelemetryMetrics = {
  tradeChannelLastPollAt: string;
  tradeChannelLastSuccessAt: string;
  tradeChannelLastStatus: TradeChannelPollResult['status'] | 'never' | 'exception';
  tradeChannelLastLoaded: number;
  tradeChannelLastSent: number;
  tradeChannelLastAcknowledged: number;
  tradeChannelLastFailed: number;
  tradeChannelLastError: string;
};

const boundedError = (value: unknown): string => {
  const text = value instanceof Error && value.message
    ? value.message
    : String(value ?? 'UNKNOWN_ERROR');
  return text.replace(/[\r\n\t]+/g, ' ').trim().slice(0, 200) || 'UNKNOWN_ERROR';
};

const iso = (value: Date): string => Number.isFinite(value.getTime())
  ? value.toISOString()
  : new Date(0).toISOString();

/**
 * Process-local operational telemetry only. Delivery truth remains the API's
 * durable marker; these fields make a silent empty/erroring poll visible in
 * the Telegram agent heartbeat without changing publication semantics.
 */
export class TradeChannelPollTelemetry {
  private metricsValue: TradeChannelPollTelemetryMetrics = {
    tradeChannelLastPollAt: 'never',
    tradeChannelLastSuccessAt: 'never',
    tradeChannelLastStatus: 'never',
    tradeChannelLastLoaded: 0,
    tradeChannelLastSent: 0,
    tradeChannelLastAcknowledged: 0,
    tradeChannelLastFailed: 0,
    tradeChannelLastError: 'none'
  };

  recordResult(result: TradeChannelPollResult, at = new Date()): void {
    const timestamp = iso(at);
    this.metricsValue = {
      ...this.metricsValue,
      tradeChannelLastPollAt: timestamp,
      tradeChannelLastStatus: result.status,
      tradeChannelLastLoaded: result.loaded,
      tradeChannelLastSent: result.sent,
      tradeChannelLastAcknowledged: result.acknowledged,
      tradeChannelLastFailed: result.failed
    };
    if (result.status === 'completed' && result.failed === 0) {
      this.metricsValue.tradeChannelLastSuccessAt = timestamp;
      this.metricsValue.tradeChannelLastError = 'none';
    } else if (result.status === 'malformed') {
      this.metricsValue.tradeChannelLastError = 'TRADE_CHANNEL_PENDING_PAYLOAD_MALFORMED';
    } else if (result.status === 'completed' && result.failed > 0) {
      this.metricsValue.tradeChannelLastError = `TRADE_CHANNEL_EVENT_FAILURES:${result.failed}`;
    }
  }

  recordException(error: unknown, at = new Date()): void {
    this.metricsValue = {
      ...this.metricsValue,
      tradeChannelLastPollAt: iso(at),
      tradeChannelLastStatus: 'exception',
      tradeChannelLastLoaded: 0,
      tradeChannelLastSent: 0,
      tradeChannelLastAcknowledged: 0,
      tradeChannelLastFailed: 1,
      tradeChannelLastError: boundedError(error)
    };
  }

  metrics(): TradeChannelPollTelemetryMetrics {
    return { ...this.metricsValue };
  }
}
