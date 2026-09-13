import {
  buildPrivateDailyCaption,
  hasPrivateDailyChartData,
  parsePrivateDailyPending,
  renderPrivateDailyPng,
  type PrivateDailyReport
} from './private-daily-report';

export type PrivateDailyReportConfig = {
  enabled: boolean;
  adminChatId: string | null;
  pollIntervalMs: number;
  brokerMidnightGraceMs: number;
};

export type PrivateDailyPhotoRequest = {
  adminChatId: string;
  png: Buffer;
  filename: string;
  caption: string;
};

export type PrivateDailyTextRequest = {
  adminChatId: string;
  text: string;
};

export type PrivateDailyPollResult = {
  status: 'disabled' | 'busy' | 'unavailable' | 'not_due' | 'already_delivered' | 'sent' | 'failed';
  reportId: string | null;
  messageId: number | null;
};

export type PrivateDailyReportDependencies = {
  loadPending: (path: string) => Promise<unknown>;
  acknowledge: (path: string, payload: { messageId: number }) => Promise<unknown>;
  sendPhoto: (request: PrivateDailyPhotoRequest) => Promise<{ message_id: number }>;
  sendText: (request: PrivateDailyTextRequest) => Promise<{ message_id: number }>;
  render?: typeof renderPrivateDailyPng;
  now?: () => Date;
  reportError?: (event: string, error: unknown, metadata?: Record<string, unknown>) => void;
};

const integer = (value: unknown, fallback: number, minimum: number, maximum: number): number => {
  const parsed = Number.parseInt(String(value ?? ''), 10);
  return Number.isSafeInteger(parsed)
    ? Math.max(minimum, Math.min(maximum, parsed))
    : fallback;
};

function privateAdminChatId(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const normalized = value.trim();
  return /^\d{1,20}$/.test(normalized) ? normalized : null;
}

export function parsePrivateDailyReportConfig(
  env: Record<string, string | undefined>
): PrivateDailyReportConfig {
  const adminChatId = privateAdminChatId(env.TELEGRAM_ADMIN_CHAT_ID);
  const explicit = env.TELEGRAM_DAILY_REPORT_ENABLED?.trim().toLowerCase() === 'true';
  return {
    enabled: explicit && adminChatId !== null,
    adminChatId,
    pollIntervalMs: integer(
      env.TELEGRAM_DAILY_REPORT_POLL_INTERVAL_SECONDS,
      900,
      30,
      3_600
    ) * 1_000,
    brokerMidnightGraceMs: integer(
      env.TELEGRAM_DAILY_REPORT_BROKER_GRACE_MINUTES,
      5,
      1,
      120
    ) * 60_000
  };
}

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;
}

function acknowledgementAccepted(value: unknown): boolean {
  return record(value)?.updated === true;
}

function messageId(value: unknown): number | null {
  return Number.isSafeInteger(value) && Number(value) > 0 ? Number(value) : null;
}

export class PrivateDailyReportPublisher {
  private polling = false;
  private readonly render: typeof renderPrivateDailyPng;
  private readonly now: () => Date;

  constructor(
    readonly config: PrivateDailyReportConfig,
    private readonly dependencies: PrivateDailyReportDependencies
  ) {
    this.render = dependencies.render ?? renderPrivateDailyPng;
    this.now = dependencies.now ?? (() => new Date());
  }

  private reportError(event: string, error: unknown, metadata?: Record<string, unknown>): void {
    try {
      this.dependencies.reportError?.(event, error, metadata);
    } catch {
      // Logging must not mutate delivery semantics.
    }
  }

  private async send(report: PrivateDailyReport): Promise<number> {
    if (!this.config.adminChatId) throw new Error('PRIVATE_DAILY_REPORT_ADMIN_MISSING');
    if (hasPrivateDailyChartData(report)) {
      const rendered = await this.render(report);
      const sent = await this.dependencies.sendPhoto({
        adminChatId: this.config.adminChatId,
        png: rendered.png,
        filename: rendered.filename,
        caption: rendered.caption
      });
      const id = messageId(sent.message_id);
      if (id === null) throw new Error('PRIVATE_DAILY_REPORT_MESSAGE_ID_INVALID');
      return id;
    }
    const sent = await this.dependencies.sendText({
      adminChatId: this.config.adminChatId,
      text: buildPrivateDailyCaption(report)
    });
    const id = messageId(sent.message_id);
    if (id === null) throw new Error('PRIVATE_DAILY_REPORT_MESSAGE_ID_INVALID');
    return id;
  }

  async poll(): Promise<PrivateDailyPollResult> {
    const empty = { reportId: null, messageId: null };
    if (!this.config.enabled || !this.config.adminChatId) return { status: 'disabled', ...empty };
    if (this.polling) return { status: 'busy', ...empty };
    this.polling = true;
    try {
      let pending;
      try {
        pending = parsePrivateDailyPending(
          await this.dependencies.loadPending('/reports/private-daily-pnl/pending')
        );
      } catch (error) {
        this.reportError('private_daily_report_payload_invalid', error);
        return { status: 'failed', ...empty };
      }
      if (!pending.available || !pending.report || !pending.reportId || !pending.delivery) {
        return { status: 'unavailable', ...empty };
      }
      const identity = { reportId: pending.reportId, messageId: null };
      if (pending.delivery.delivered) return { status: 'already_delivered', ...identity };
      const dueAt = Date.parse(pending.report.accountDay.endUtcExclusive)
        + this.config.brokerMidnightGraceMs;
      if (this.now().getTime() < dueAt) return { status: 'not_due', ...identity };
      try {
        const sentMessageId = await this.send(pending.report);
        const acknowledged = await this.dependencies.acknowledge(
          `/reports/private-daily-pnl/${pending.reportId}/delivered`,
          { messageId: sentMessageId }
        );
        if (!acknowledgementAccepted(acknowledged)) {
          throw new Error('PRIVATE_DAILY_REPORT_ACK_REJECTED');
        }
        return { status: 'sent', reportId: pending.reportId, messageId: sentMessageId };
      } catch (error) {
        this.reportError('private_daily_report_delivery_failed', error, {
          reportId: pending.reportId,
          accountDay: pending.report.accountDay.key
        });
        return { status: 'failed', ...identity };
      }
    } finally {
      this.polling = false;
    }
  }
}
