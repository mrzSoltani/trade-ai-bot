import {
  parseTradeChannelPending,
  renderTradeChannelPng,
  type TradeChannelEvent
} from './trade-channel-chart';

export type TradeChannelSource = 'demo' | 'live';

export type TradeChannelPublisherConfig = {
  enabled: boolean;
  channelId: string | null;
  sources: TradeChannelSource[];
  threadId: number | null;
  pollIntervalMs: number;
  limit: number;
  lookbackMinutes: number;
};

export type TradeChannelPhotoRequest = {
  channelId: string;
  png: Buffer;
  filename: string;
  caption: string;
  threadId?: number;
  replyToMessageId?: number;
};

export type TradeChannelTelegramOptions = {
  caption: string;
  message_thread_id?: number;
  reply_parameters?: {
    message_id: number;
    allow_sending_without_reply: false;
  };
};

export type TradeChannelMultipartTelegramOptions = Omit<
  TradeChannelTelegramOptions,
  'reply_parameters'
> & {
  reply_parameters?: string;
};

/** Telegram must reject a missing reply target instead of silently posting standalone. */
export function tradeChannelTelegramOptions(
  request: TradeChannelPhotoRequest
): TradeChannelTelegramOptions {
  return {
    caption: request.caption,
    ...(request.threadId === undefined ? {} : { message_thread_id: request.threadId }),
    ...(request.replyToMessageId === undefined
      ? {}
      : {
          reply_parameters: {
            message_id: request.replyToMessageId,
            allow_sending_without_reply: false as const
          }
        })
  };
}

/**
 * Telegraf 4.16.3 does not list `reply_parameters` among the object fields it
 * JSON-serializes for multipart uploads. A raw object is therefore treated as
 * an InputFile and silently omitted when the photo comes from a Buffer.
 * Preserve the typed semantic helper above, and serialize only at this wire
 * boundary as required by the Telegram Bot API multipart contract.
 */
export function tradeChannelMultipartTelegramOptions(
  request: TradeChannelPhotoRequest
): TradeChannelMultipartTelegramOptions {
  const options = tradeChannelTelegramOptions(request);
  const { reply_parameters: replyParameters, ...multipartOptions } = options;
  return {
    ...multipartOptions,
    ...(replyParameters === undefined
      ? {}
      : { reply_parameters: JSON.stringify(replyParameters) })
  };
}

export type TradeChannelPollResult = {
  status: 'disabled' | 'busy' | 'completed' | 'malformed';
  loaded: number;
  sent: number;
  acknowledged: number;
  failed: number;
};

export type TradeChannelPublisherDependencies = {
  loadPending: (path: string) => Promise<unknown>;
  acknowledge: (
    path: string,
    payload: { channelId: string; messageId: number; threadId?: number }
  ) => Promise<unknown>;
  sendPhoto: (request: TradeChannelPhotoRequest) => Promise<{
    message_id: number;
    reply_to_message?: { message_id?: number };
  }>;
  deleteMessage: (channelId: string, messageId: number) => Promise<unknown>;
  render?: typeof renderTradeChannelPng;
  reportError?: (event: string, error: unknown, metadata?: Record<string, unknown>) => void;
};

type EntryCorrelation = {
  channelId: string;
  threadId: number | null;
  messageId: number;
};

type SentTradeChannelPhoto = {
  channelId: string;
  messageId: number;
};

const integer = (
  value: unknown,
  fallback: number,
  minimum: number,
  maximum: number
): number => {
  const parsed = Number.parseInt(String(value ?? ''), 10);
  return Number.isSafeInteger(parsed)
    ? Math.max(minimum, Math.min(maximum, parsed))
    : fallback;
};

function channelId(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const normalized = value.trim();
  if (normalized.length === 0 || normalized.length > 128) return null;
  if (/^-100\d{6,}$/.test(normalized)) return normalized;
  return /^@[A-Za-z][A-Za-z0-9_]{4,31}$/.test(normalized) ? normalized : null;
}

function sources(value: unknown): TradeChannelSource[] {
  if (typeof value !== 'string' || value.trim().length === 0) return ['demo'];
  return [...new Set(value
    .split(',')
    .map((item) => item.trim().toLowerCase())
    .filter((item): item is TradeChannelSource => item === 'demo' || item === 'live'))];
}

function threadId(value: unknown): number | null {
  if (typeof value !== 'string' || value.trim().length === 0) return null;
  const parsed = Number(value);
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : null;
}

export function parseTradeChannelPublisherConfig(
  env: Record<string, string | undefined>
): TradeChannelPublisherConfig {
  const target = channelId(env.TELEGRAM_TRADE_CHANNEL_ID);
  const allowedSources = sources(env.TELEGRAM_TRADE_CHANNEL_SOURCES);
  const explicitlyEnabled = env.TELEGRAM_TRADE_CHANNEL_ENABLED?.trim().toLowerCase() === 'true';
  return {
    enabled: explicitlyEnabled && target !== null && allowedSources.length > 0,
    channelId: target,
    sources: allowedSources,
    threadId: threadId(env.TELEGRAM_TRADE_CHANNEL_THREAD_ID),
    pollIntervalMs: integer(
      env.TELEGRAM_TRADE_CHANNEL_POLL_INTERVAL_SECONDS,
      20,
      10,
      3_600
    ) * 1_000,
    limit: integer(env.TELEGRAM_TRADE_CHANNEL_BATCH_LIMIT, 5, 1, 20),
    lookbackMinutes: integer(
      env.TELEGRAM_TRADE_CHANNEL_LOOKBACK_MINUTES,
      1_440,
      60,
      10_080
    )
  };
}

export function isTradeChannelIdCommand(value: unknown): boolean {
  return typeof value === 'string'
    && /^\/tradechannelid(?:@[A-Za-z0-9_]{5,32})?$/i.test(value.trim());
}

export function formatTradeChannelIdentity(
  rawChatId: unknown,
  rawThreadId?: unknown
): string | null {
  const chat = typeof rawChatId === 'number' || typeof rawChatId === 'string'
    ? String(rawChatId).trim()
    : '';
  if (!/^-100\d{6,}$/.test(chat)) return null;
  const topic = typeof rawThreadId === 'number'
    && Number.isSafeInteger(rawThreadId)
    && rawThreadId > 0
    ? rawThreadId
    : null;
  return [
    `TELEGRAM_TRADE_CHANNEL_ID=${chat}`,
    ...(topic === null ? [] : [`TELEGRAM_TRADE_CHANNEL_THREAD_ID=${topic}`])
  ].join('\n');
}

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object'
    ? value as Record<string, unknown>
    : null;
}

function deliveryAccepted(value: unknown): boolean {
  return record(value)?.updated === true;
}

export class TradeChannelPublisher {
  private polling = false;
  private readonly render: typeof renderTradeChannelPng;
  /**
   * If cleanup after either an unverifiable reply or an uncertain API
   * acknowledgement fails, do not create another post on every poll. The API
   * marker remains pending and the error is surfaced for operator repair.
   */
  private readonly deliveryCleanupQuarantine = new Set<string>();

  constructor(
    readonly config: TradeChannelPublisherConfig,
    private readonly dependencies: TradeChannelPublisherDependencies
  ) {
    this.render = dependencies.render ?? renderTradeChannelPng;
  }

  private report(event: string, error: unknown, metadata?: Record<string, unknown>): void {
    try {
      this.dependencies.reportError?.(event, error, metadata);
    } catch {
      // Observability must not interrupt delivery.
    }
  }

  private pendingPath(): string {
    return [
      '/execution/trade-channel/pending',
      `?limit=${this.config.limit}`,
      `&lookbackMinutes=${this.config.lookbackMinutes}`,
      `&sources=${encodeURIComponent(this.config.sources.join(','))}`
    ].join('');
  }

  private entryCorrelation(event: TradeChannelEvent): EntryCorrelation {
    if (
      !event.positionId
      || !event.entryChannelMessageId
      || !event.entryChannelId
      || !this.config.channelId
    ) throw new Error('TRADE_CHANNEL_EXIT_PERSISTED_ENTRY_CORRELATION_MISSING');
    if (event.entryChannelId !== this.config.channelId) {
      throw new Error('TRADE_CHANNEL_EXIT_ENTRY_CHANNEL_CONFIG_MISMATCH');
    }
    if (event.entryChannelThreadId !== this.config.threadId) {
      throw new Error('TRADE_CHANNEL_EXIT_ENTRY_THREAD_CONFIG_MISMATCH');
    }
    return {
      channelId: event.entryChannelId,
      threadId: event.entryChannelThreadId,
      messageId: event.entryChannelMessageId
    };
  }

  private async send(event: TradeChannelEvent): Promise<SentTradeChannelPhoto> {
    if (!this.config.channelId) throw new Error('TRADE_CHANNEL_TARGET_MISSING');
    const correlation = event.kind === 'exit' ? this.entryCorrelation(event) : null;
    const rendered = await this.render(event);
    const targetChannelId = correlation?.channelId ?? this.config.channelId;
    const targetThreadId = correlation?.threadId ?? this.config.threadId;
    const request: TradeChannelPhotoRequest = {
      channelId: targetChannelId,
      png: rendered.png,
      filename: rendered.filename,
      caption: rendered.caption,
      ...(targetThreadId === null ? {} : { threadId: targetThreadId }),
      ...(correlation ? { replyToMessageId: correlation.messageId } : {})
    };
    const sent = await this.dependencies.sendPhoto(request);
    if (!Number.isSafeInteger(sent.message_id) || sent.message_id < 1) {
      throw new Error('TRADE_CHANNEL_MESSAGE_ID_INVALID');
    }
    if (correlation && sent.reply_to_message?.message_id !== correlation.messageId) {
      try {
        const deleted = await this.dependencies.deleteMessage(targetChannelId, sent.message_id);
        if (deleted !== true) throw new Error('TRADE_CHANNEL_EXIT_UNVERIFIED_REPLY_CLEANUP_REJECTED');
      } catch (error) {
        this.deliveryCleanupQuarantine.add(event.eventKey);
        this.report('trade_channel_unverified_reply_cleanup_failed', error, {
          eventKey: event.eventKey,
          kind: event.kind,
          id: event.id,
          sentMessageId: sent.message_id
        });
        throw new Error('TRADE_CHANNEL_EXIT_UNVERIFIED_REPLY_CLEANUP_FAILED');
      }
      throw new Error('TRADE_CHANNEL_EXIT_REPLY_UNVERIFIED_AND_CLEANED');
    }
    return { channelId: targetChannelId, messageId: sent.message_id };
  }

  private async acknowledgeOrClean(
    event: TradeChannelEvent,
    sent: SentTradeChannelPhoto
  ): Promise<void> {
    let acknowledgementError: unknown = null;
    const acknowledgementPath =
      `/execution/trade-channel/${event.kind}/${encodeURIComponent(event.id)}/delivered`;
    const acknowledgementPayload = {
      channelId: sent.channelId,
      messageId: sent.messageId,
      ...(this.config.threadId === null ? {} : { threadId: this.config.threadId })
    };

    // A transport exception can happen after the API has committed the marker.
    // Retry the same idempotent acknowledgement once before removing the photo.
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        const acknowledged = await this.dependencies.acknowledge(
          acknowledgementPath,
          acknowledgementPayload
        );
        if (!deliveryAccepted(acknowledged)) {
          acknowledgementError = new Error('TRADE_CHANNEL_ACK_REJECTED');
          break;
        }
        return;
      } catch (error) {
        acknowledgementError = error;
      }
    }

    try {
      const deleted = await this.dependencies.deleteMessage(sent.channelId, sent.messageId);
      if (deleted !== true) throw new Error('TRADE_CHANNEL_ACK_FAILURE_CLEANUP_REJECTED');
    } catch (cleanupError) {
      this.deliveryCleanupQuarantine.add(event.eventKey);
      this.report('trade_channel_ack_failure_cleanup_failed', cleanupError, {
        eventKey: event.eventKey,
        kind: event.kind,
        id: event.id,
        sentMessageId: sent.messageId,
        acknowledgementError: acknowledgementError instanceof Error
          ? acknowledgementError.message.slice(0, 160)
          : String(acknowledgementError).slice(0, 160)
      });
      throw new Error('TRADE_CHANNEL_ACK_FAILED_AND_CLEANUP_FAILED');
    }
    throw new Error('TRADE_CHANNEL_ACK_FAILED_AND_MESSAGE_CLEANED');
  }

  async poll(): Promise<TradeChannelPollResult> {
    const empty = { loaded: 0, sent: 0, acknowledged: 0, failed: 0 };
    if (!this.config.enabled || !this.config.channelId) return { status: 'disabled', ...empty };
    if (this.polling) return { status: 'busy', ...empty };
    this.polling = true;
    try {
      let pending;
      try {
        pending = parseTradeChannelPending(await this.dependencies.loadPending(this.pendingPath()));
      } catch (error) {
        this.report('trade_channel_payload_invalid', error);
        return { status: 'malformed', ...empty, failed: 1 };
      }
      const result: TradeChannelPollResult = {
        status: 'completed',
        loaded: pending.events.length,
        sent: 0,
        acknowledged: 0,
        failed: 0
      };
      for (const event of pending.events) {
        if (!this.config.sources.includes(event.source)) continue;
        if (this.deliveryCleanupQuarantine.has(event.eventKey)) {
          result.failed += 1;
          continue;
        }
        try {
          const sent = await this.send(event);
          result.sent += 1;
          await this.acknowledgeOrClean(event, sent);
          result.acknowledged += 1;
        } catch (error) {
          result.failed += 1;
          this.report('trade_channel_event_failed', error, {
            eventKey: event.eventKey,
            kind: event.kind,
            id: event.id
          });
        }
      }
      return result;
    } finally {
      this.polling = false;
    }
  }
}
