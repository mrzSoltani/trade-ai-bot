import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { Input, Telegram } from 'telegraf';
import {
  TradeChannelPublisher,
  formatTradeChannelIdentity,
  isTradeChannelIdCommand,
  parseTradeChannelPublisherConfig,
  tradeChannelMultipartTelegramOptions,
  tradeChannelTelegramOptions,
  type TradeChannelPhotoRequest,
  type TradeChannelPublisherDependencies
} from '../src/trade-channel-publisher';
import type { TradeChannelEvent } from '../src/trade-channel-chart';

const entry: TradeChannelEvent = {
  contractVersion: 'mt5-trade-channel-v1',
  eventKey: 'entry:mt5_pos_123',
  kind: 'entry',
  id: 'mt5_pos_123',
  positionId: 'mt5_pos_123',
  tradeId: null,
  source: 'demo',
  symbol: 'EURUSD',
  brokerSymbol: 'EURUSD',
  brokerPositionTicket: 123,
  strategy: 'unified_candidate',
  modelVersion: 'bundle-1',
  direction: 'buy',
  lot: .01,
  entryPrice: 1.1,
  initialStopLoss: 1.095,
  currentStopLoss: 1.095,
  takeProfit: 1.11,
  effectiveRiskReward: 2,
  exitPrice: null,
  exitPriceProvenance: null,
  pnl: null,
  rMultiple: null,
  maxFavorableR: null,
  maxAdverseR: null,
  peakToExitGivebackR: null,
  barsHeld: 0,
  result: 'open',
  exitReasonCategory: null,
  closedAtProvenance: null,
  signalTiming: 'real_time_condition_confirmed',
  planType: 'runtime_same_cycle_decision',
  durablePlanCreatedAt: null,
  openedAt: '2026-08-10T10:00:00.000Z',
  eventAt: '2026-08-10T10:00:00.000Z',
  entryChannelMessageId: null,
  entryChannelId: null,
  entryChannelThreadId: null,
  technicalAnalysis: {
    version: 'entry-technical-snapshot-v1',
    basis: 'entry_time_only',
    status: 'available',
    provenance: 'decision_snapshot_plus_pre_entry_closed_candles',
    asOf: '2026-08-10T10:00:00.000Z',
    trend: 'aligned',
    momentum: 'aligned',
    volatility: 'normal',
    support: 1.098,
    resistance: 1.102,
    session: 'london',
    confluence: 'strong_aligned',
    confluenceScore: .45,
    evidenceCount: 6,
    candleCount: 40
  },
  chart: {
    timeframe: 'M1',
    dataStatus: 'available',
    source: 'stored_closed_mt5_candles',
    windowStart: '2026-08-10T09:59:00.000Z',
    windowEnd: '2026-08-10T10:00:00.000Z',
    candles: [
      { timestamp: '2026-08-10T09:58:00.000Z', open: 1.099, high: 1.101, low: 1.098, close: 1.1, tickVolume: 10 },
      { timestamp: '2026-08-10T09:59:00.000Z', open: 1.1, high: 1.102, low: 1.099, close: 1.101, tickVolume: 12 }
    ]
  }
};

const exit: TradeChannelEvent = {
  ...entry,
  eventKey: 'exit:mt5_trade_123',
  kind: 'exit',
  id: 'mt5_trade_123',
  tradeId: 'mt5_trade_123',
  currentStopLoss: 1.101,
  exitPrice: 1.108,
  exitPriceProvenance: 'mt5_immutable_exit_deal_history',
  pnl: 8,
  rMultiple: 1.6,
  maxFavorableR: 1.8,
  maxAdverseR: -.2,
  peakToExitGivebackR: .2,
  barsHeld: 8,
  result: 'win',
  exitReasonCategory: 'full_take_profit',
  closedAtProvenance: 'mt5_exit_deal_time_msc',
  eventAt: '2026-08-10T10:08:00.000Z',
  entryChannelMessageId: 501,
  entryChannelId: '-1001234567890',
  entryChannelThreadId: 77
};

function pending(events: TradeChannelEvent[]): unknown {
  return {
    contractVersion: 'mt5-trade-channel-v1',
    generatedAt: '2026-08-10T10:09:00.000Z',
    sources: ['demo'],
    lookbackMinutes: 1_440,
    events
  };
}

function enabledConfig() {
  return parseTradeChannelPublisherConfig({
    TELEGRAM_TRADE_CHANNEL_ENABLED: 'true',
    TELEGRAM_TRADE_CHANNEL_ID: '-1001234567890',
    TELEGRAM_TRADE_CHANNEL_SOURCES: 'demo',
    TELEGRAM_TRADE_CHANNEL_THREAD_ID: '77'
  });
}

function renderer(event: TradeChannelEvent) {
  return Promise.resolve({
    filename: `${event.kind}-${event.id}.png`,
    caption: `${event.kind}:${event.eventKey}`,
    png: Buffer.from(`png:${event.eventKey}`)
  });
}

test('trade-channel config is explicit, bounded, and fail-closed', () => {
  const active = enabledConfig();
  assert.equal(active.enabled, true);
  assert.equal(active.pollIntervalMs, 20_000);
  assert.equal(active.limit, 5);
  assert.deepEqual(active.sources, ['demo']);
  assert.equal(active.threadId, 77);

  assert.equal(parseTradeChannelPublisherConfig({
    TELEGRAM_TRADE_CHANNEL_ID: '-1001234567890'
  }).enabled, false);
  assert.equal(parseTradeChannelPublisherConfig({
    TELEGRAM_TRADE_CHANNEL_ENABLED: 'true',
    TELEGRAM_TRADE_CHANNEL_ID: '-1234'
  }).enabled, false);
  assert.equal(parseTradeChannelPublisherConfig({
    TELEGRAM_TRADE_CHANNEL_ENABLED: 'true',
    TELEGRAM_TRADE_CHANNEL_ID: '@valid_channel',
    TELEGRAM_TRADE_CHANNEL_SOURCES: 'paper'
  }).enabled, false);
});

test('channel identity helper accepts only the exact command and never formats a non-channel chat', () => {
  assert.equal(isTradeChannelIdCommand('/tradechannelid'), true);
  assert.equal(isTradeChannelIdCommand('/tradechannelid@MyTradeBot'), true);
  assert.equal(isTradeChannelIdCommand('/tradechannelid now'), false);
  assert.equal(isTradeChannelIdCommand('/tradechannelids'), false);
  assert.equal(
    formatTradeChannelIdentity(-1001234567890, 77),
    'TELEGRAM_TRADE_CHANNEL_ID=-1001234567890\nTELEGRAM_TRADE_CHANNEL_THREAD_ID=77'
  );
  assert.equal(formatTradeChannelIdentity(123456, null), null);
});

test('Telegram reply options fail closed instead of silently posting standalone', () => {
  assert.deepEqual(tradeChannelTelegramOptions({
    channelId: '-1001234567890',
    png: Buffer.from('png'),
    filename: 'exit.png',
    caption: 'result',
    threadId: 77,
    replyToMessageId: 501
  }), {
    caption: 'result',
    message_thread_id: 77,
    reply_parameters: {
      message_id: 501,
      allow_sending_without_reply: false
    }
  });
});

test('actual Telegraf Buffer upload keeps reply_parameters as multipart JSON', async () => {
  let contentType = '';
  let requestBody = Buffer.alloc(0);
  const server = createServer((request, response) => {
    const chunks: Buffer[] = [];
    contentType = String(request.headers['content-type'] ?? '');
    request.on('data', (chunk: Buffer) => chunks.push(chunk));
    request.on('end', () => {
      requestBody = Buffer.concat(chunks);
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({
        ok: true,
        result: {
          message_id: 502,
          date: 0,
          chat: { id: -1001234567890, type: 'channel' },
          photo: []
        }
      }));
    });
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  try {
    const address = server.address();
    assert.ok(address && typeof address === 'object');
    const telegram = new Telegram('multipart-wire-test-token', {
      apiRoot: `http://127.0.0.1:${address.port}`
    });
    const request: TradeChannelPhotoRequest = {
      channelId: '-1001234567890',
      png: Buffer.from('png'),
      filename: 'exit.png',
      caption: 'result',
      threadId: 77,
      replyToMessageId: 501
    };
    await telegram.sendPhoto(
      request.channelId,
      Input.fromBuffer(request.png, request.filename),
      tradeChannelMultipartTelegramOptions(request) as never
    );
  } finally {
    await new Promise<void>((resolve, reject) => {
      server.close((error) => error ? reject(error) : resolve());
    });
  }

  assert.match(contentType, /^multipart\/form-data; boundary=/);
  const wire = requestBody.toString('utf8');
  assert.match(
    wire,
    /name="reply_parameters"\r\n\r\n\{"message_id":501,"allow_sending_without_reply":false\}/
  );
  assert.doesNotMatch(wire, /name="reply_parameters"; filename=/);
});

test('publisher sends entry and exit photos sequentially, correlates the reply, then acknowledges', async () => {
  const requests: TradeChannelPhotoRequest[] = [];
  const acknowledgements: Array<{ path: string; payload: Record<string, unknown> }> = [];
  const order: string[] = [];
  let nextMessageId = 500;
  let activeSends = 0;
  let maximumActiveSends = 0;
  const dependencies: TradeChannelPublisherDependencies = {
    loadPending: async (path) => {
      assert.match(path, /limit=5/);
      assert.match(path, /sources=demo/);
      return pending([entry, exit]);
    },
    render: renderer,
    sendPhoto: async (request) => {
      activeSends += 1;
      maximumActiveSends = Math.max(maximumActiveSends, activeSends);
      requests.push(request);
      order.push(`send:${request.filename}`);
      await Promise.resolve();
      activeSends -= 1;
      const messageId = ++nextMessageId;
      return {
        message_id: messageId,
        ...(request.replyToMessageId === undefined
          ? {}
          : { reply_to_message: { message_id: request.replyToMessageId } })
      };
    },
    deleteMessage: async () => true,
    acknowledge: async (path, payload) => {
      acknowledgements.push({ path, payload });
      order.push(`ack:${path}`);
      return { updated: true };
    }
  };
  const result = await new TradeChannelPublisher(enabledConfig(), dependencies).poll();

  assert.deepEqual(result, { status: 'completed', loaded: 2, sent: 2, acknowledged: 2, failed: 0 });
  assert.equal(maximumActiveSends, 1);
  assert.equal(requests[0]?.threadId, 77);
  assert.equal(requests[0]?.replyToMessageId, undefined);
  assert.equal(requests[1]?.threadId, 77);
  assert.equal(requests[1]?.replyToMessageId, 501);
  assert.deepEqual(acknowledgements[0]?.payload, {
    channelId: '-1001234567890',
    messageId: 501,
    threadId: 77
  });
  assert.deepEqual(order, [
    'send:entry-mt5_pos_123.png',
    'ack:/execution/trade-channel/entry/mt5_pos_123/delivered',
    'send:exit-mt5_trade_123.png',
    'ack:/execution/trade-channel/exit/mt5_trade_123/delivered'
  ]);
});

test('a Telegram send failure is not acknowledged and does not block the next event', async () => {
  const second = { ...entry, eventKey: 'entry:mt5_pos_456', id: 'mt5_pos_456', positionId: 'mt5_pos_456' };
  const acknowledgements: string[] = [];
  let sends = 0;
  const result = await new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => pending([entry, second]),
    render: renderer,
    sendPhoto: async () => {
      sends += 1;
      if (sends === 1) throw new Error('TELEGRAM_NETWORK_DOWN');
      return { message_id: 900 };
    },
    deleteMessage: async () => true,
    acknowledge: async (path) => {
      acknowledgements.push(path);
      return { updated: true };
    }
  }).poll();

  assert.deepEqual(result, { status: 'completed', loaded: 2, sent: 1, acknowledged: 1, failed: 1 });
  assert.deepEqual(acknowledgements, ['/execution/trade-channel/entry/mt5_pos_456/delivered']);
});

test('an acknowledgement rejection deletes the accepted photo before the event can be retried', async () => {
  const deletions: Array<{ channelId: string; messageId: number }> = [];
  const reports: Array<{ event: string; error: string }> = [];
  const result = await new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => pending([entry]),
    render: renderer,
    sendPhoto: async () => ({ message_id: 701 }),
    deleteMessage: async (channelId, messageId) => {
      deletions.push({ channelId, messageId });
      return true;
    },
    acknowledge: async () => ({ updated: false }),
    reportError: (eventName, error) => reports.push({
      event: eventName,
      error: error instanceof Error ? error.message : String(error)
    })
  }).poll();

  assert.deepEqual(result, { status: 'completed', loaded: 1, sent: 1, acknowledged: 0, failed: 1 });
  assert.deepEqual(deletions, [{ channelId: '-1001234567890', messageId: 701 }]);
  assert.deepEqual(reports, [{
    event: 'trade_channel_event_failed',
    error: 'TRADE_CHANNEL_ACK_FAILED_AND_MESSAGE_CLEANED'
  }]);
});

test('an ambiguous acknowledgement is retried idempotently before deleting the accepted photo', async () => {
  let acknowledgements = 0;
  let deletions = 0;
  const result = await new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => pending([entry]),
    render: renderer,
    sendPhoto: async () => ({ message_id: 703 }),
    deleteMessage: async () => {
      deletions += 1;
      return true;
    },
    acknowledge: async () => {
      acknowledgements += 1;
      if (acknowledgements === 1) throw new Error('API_ACK_RESPONSE_TIMEOUT');
      return { updated: true, idempotent: true };
    }
  }).poll();

  assert.deepEqual(result, { status: 'completed', loaded: 1, sent: 1, acknowledged: 1, failed: 0 });
  assert.equal(acknowledgements, 2);
  assert.equal(deletions, 0);
});

test('an uncertain acknowledgement and failed cleanup quarantines the event from duplicate sends', async () => {
  let sends = 0;
  let acknowledgements = 0;
  let deletions = 0;
  const reports: Array<{ event: string; error: string }> = [];
  const publisher = new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => pending([entry]),
    render: renderer,
    sendPhoto: async () => {
      sends += 1;
      return { message_id: 702 };
    },
    deleteMessage: async () => {
      deletions += 1;
      throw new Error('TELEGRAM_DELETE_UNCERTAIN');
    },
    acknowledge: async () => {
      acknowledgements += 1;
      throw new Error('API_ACK_TIMEOUT');
    },
    reportError: (eventName, error) => reports.push({
      event: eventName,
      error: error instanceof Error ? error.message : String(error)
    })
  });

  const first = await publisher.poll();
  const second = await publisher.poll();

  assert.deepEqual(first, { status: 'completed', loaded: 1, sent: 1, acknowledged: 0, failed: 1 });
  assert.deepEqual(second, { status: 'completed', loaded: 1, sent: 0, acknowledged: 0, failed: 1 });
  assert.equal(sends, 1);
  assert.equal(acknowledgements, 2);
  assert.equal(deletions, 1);
  assert.deepEqual(reports, [
    {
      event: 'trade_channel_ack_failure_cleanup_failed',
      error: 'TELEGRAM_DELETE_UNCERTAIN'
    },
    {
      event: 'trade_channel_event_failed',
      error: 'TRADE_CHANNEL_ACK_FAILED_AND_CLEANUP_FAILED'
    }
  ]);
});

test('exit without exact persisted entry correlation remains pending and is never posted standalone', async () => {
  let sends = 0;
  let acknowledgements = 0;
  const reports: Array<{ event: string; error: string }> = [];
  const result = await new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => pending([{
      ...exit,
      entryChannelMessageId: null,
      entryChannelId: null,
      entryChannelThreadId: null
    }]),
    render: renderer,
    sendPhoto: async () => {
      sends += 1;
      return { message_id: 700 };
    },
    deleteMessage: async () => true,
    acknowledge: async () => {
      acknowledgements += 1;
      return { updated: true };
    },
    reportError: (eventName, error) => reports.push({
      event: eventName,
      error: error instanceof Error ? error.message : String(error)
    })
  }).poll();

  assert.deepEqual(result, { status: 'completed', loaded: 1, sent: 0, acknowledged: 0, failed: 1 });
  assert.equal(sends, 0);
  assert.equal(acknowledgements, 0);
  assert.deepEqual(reports, [{
    event: 'trade_channel_event_failed',
    error: 'TRADE_CHANNEL_EXIT_PERSISTED_ENTRY_CORRELATION_MISSING'
  }]);
});

test('Telegram reply rejection is not retried standalone or acknowledged', async () => {
  const requests: TradeChannelPhotoRequest[] = [];
  let acknowledgements = 0;
  const result = await new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => pending([exit]),
    render: renderer,
    sendPhoto: async (request) => {
      requests.push(request);
      throw Object.assign(new Error('Bad Request: replied message not found'), {
        response: { error_code: 400 }
      });
    },
    deleteMessage: async () => true,
    acknowledge: async () => {
      acknowledgements += 1;
      return { updated: true };
    }
  }).poll();

  assert.deepEqual(result, { status: 'completed', loaded: 1, sent: 0, acknowledged: 0, failed: 1 });
  assert.equal(requests.length, 1);
  assert.equal(requests[0]?.replyToMessageId, 501);
  assert.equal(acknowledgements, 0);
});

test('an accepted exit without the exact Telegram reply is deleted and never acknowledged', async () => {
  const deletions: Array<{ channelId: string; messageId: number }> = [];
  let acknowledgements = 0;
  const reports: Array<{ event: string; error: string }> = [];
  const result = await new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => pending([exit]),
    render: renderer,
    sendPhoto: async () => ({ message_id: 502 }),
    deleteMessage: async (channelId, messageId) => {
      deletions.push({ channelId, messageId });
      return true;
    },
    acknowledge: async () => {
      acknowledgements += 1;
      return { updated: true };
    },
    reportError: (eventName, error) => reports.push({
      event: eventName,
      error: error instanceof Error ? error.message : String(error)
    })
  }).poll();

  assert.deepEqual(result, { status: 'completed', loaded: 1, sent: 0, acknowledged: 0, failed: 1 });
  assert.deepEqual(deletions, [{ channelId: '-1001234567890', messageId: 502 }]);
  assert.equal(acknowledgements, 0);
  assert.deepEqual(reports, [{
    event: 'trade_channel_event_failed',
    error: 'TRADE_CHANNEL_EXIT_REPLY_UNVERIFIED_AND_CLEANED'
  }]);
});

test('cleanup failure quarantines the pending exit instead of posting another standalone copy', async () => {
  let sends = 0;
  let deletions = 0;
  let acknowledgements = 0;
  const reports: Array<{ event: string; error: string }> = [];
  const publisher = new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => pending([exit]),
    render: renderer,
    sendPhoto: async () => {
      sends += 1;
      return { message_id: 502 };
    },
    deleteMessage: async () => {
      deletions += 1;
      throw new Error('TELEGRAM_DELETE_UNCERTAIN');
    },
    acknowledge: async () => {
      acknowledgements += 1;
      return { updated: true };
    },
    reportError: (eventName, error) => reports.push({
      event: eventName,
      error: error instanceof Error ? error.message : String(error)
    })
  });

  const first = await publisher.poll();
  const second = await publisher.poll();

  assert.deepEqual(first, { status: 'completed', loaded: 1, sent: 0, acknowledged: 0, failed: 1 });
  assert.deepEqual(second, { status: 'completed', loaded: 1, sent: 0, acknowledged: 0, failed: 1 });
  assert.equal(sends, 1);
  assert.equal(deletions, 1);
  assert.equal(acknowledgements, 0);
  assert.deepEqual(reports, [
    {
      event: 'trade_channel_unverified_reply_cleanup_failed',
      error: 'TELEGRAM_DELETE_UNCERTAIN'
    },
    {
      event: 'trade_channel_event_failed',
      error: 'TRADE_CHANNEL_EXIT_UNVERIFIED_REPLY_CLEANUP_FAILED'
    }
  ]);
});

test('entry channel or thread config drift blocks the exit instead of leaking it elsewhere', async () => {
  let sends = 0;
  const result = await new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => pending([{ ...exit, entryChannelThreadId: 88 }]),
    render: renderer,
    sendPhoto: async () => {
      sends += 1;
      return { message_id: 1 };
    },
    deleteMessage: async () => true,
    acknowledge: async () => ({ updated: true })
  }).poll();
  assert.deepEqual(result, { status: 'completed', loaded: 1, sent: 0, acknowledged: 0, failed: 1 });
  assert.equal(sends, 0);
});

test('malformed API payloads fail closed without rendering, sending, or acknowledging', async () => {
  let touched = false;
  const result = await new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => ({ contractVersion: 'unknown', events: [entry] }),
    render: async () => {
      touched = true;
      return renderer(entry);
    },
    sendPhoto: async () => {
      touched = true;
      return { message_id: 1 };
    },
    deleteMessage: async () => true,
    acknowledge: async () => {
      touched = true;
      return { updated: true };
    }
  }).poll();

  assert.deepEqual(result, { status: 'malformed', loaded: 0, sent: 0, acknowledged: 0, failed: 1 });
  assert.equal(touched, false);
});

test('directionally invalid stop/entry/target geometry is rejected before publication', async () => {
  let sends = 0;
  const result = await new TradeChannelPublisher(enabledConfig(), {
    loadPending: async () => pending([{ ...entry, initialStopLoss: 1.105 }]),
    render: renderer,
    sendPhoto: async () => {
      sends += 1;
      return { message_id: 1 };
    },
    deleteMessage: async () => true,
    acknowledge: async () => ({ updated: true })
  }).poll();
  assert.equal(result.loaded, 0);
  assert.equal(sends, 0);
});
