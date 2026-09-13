import { Schema, type Model, type HydratedDocument } from 'mongoose';

const at = { type: Date, default: Date.now };
const collection = (definition: Record<string, unknown>, indexes: Array<[Record<string, 1 | -1>, Record<string, unknown>?]> = []): Schema => {
  const schema = new Schema({ ...definition, createdAt: at }, { collection: '', timestamps: { createdAt: 'createdAt', updatedAt: 'updatedAt' }, strict: true });
  indexes.forEach(([keys, options]) => schema.index(keys, options));
  return schema;
};
export const MarketCandleSchema = collection({
  symbol: String, brokerSymbol: String, timeframe: String,
  // `timestamp` remains the backwards-compatible candle-open key. The four
  // explicit PIT clocks below are authoritative for new research datasets.
  timestamp: Date, eventTime: Date, availableTime: Date, sourceTime: Date,
  ingestionTime: Date, processingTime: Date, brokerTime: Date,
  brokerTimeOffsetSeconds: Number, timeframeDurationMs: Number,
  open: Number, high: Number, low: Number, close: Number,
  tickVolume: Number, realVolume: { type: Number, default: null }, spread: Number,
  isClosed: { type: Boolean, default: true }, qualityFlags: [String],
  schemaVersion: { type: String, default: 'market-observation-v2' },
  brokerMetadataVersion: String,
  source: { type: String, enum: ['MT5'], default: 'MT5' }
}, [
  [{ symbol: 1, timeframe: 1, timestamp: 1 }, { unique: true }],
  [{ symbol: 1, timeframe: 1, availableTime: 1 }],
  [{ timeframe: 1, timestamp: -1 }],
  [{ eventTime: 1 }],
  [{ ingestionTime: 1 }],
  [{ symbol: 1, timeframe: 1 }]
]);
export const MarketTickSchema = collection({
  tickKey: String, symbol: String, brokerSymbol: String,
  captureMode: { type: String, enum: ['history', 'live_snapshot'], default: 'history' },
  timestamp: Date, eventTime: Date, availableTime: Date, sourceTime: Date,
  ingestionTime: Date, processingTime: Date, brokerTime: Date,
  brokerTimeOffsetSeconds: Number, bid: Number, ask: Number, last: Number,
  volume: Number, volumeReal: Number, flags: Number, tickCount: Number,
  spreadPoints: Number, spreadPrice: Number, qualityFlags: [String],
  schemaVersion: { type: String, default: 'market-observation-v2' },
  brokerMetadataVersion: String, source: String
}, [
  [{ tickKey: 1 }, { unique: true, sparse: true }],
  [{ symbol: 1, eventTime: 1 }],
  // The exact replay predicate is covered by this compact compound index.
  // `tickKey` remains the deterministic in-memory tie breaker, but is kept
  // out of this 20M+ row index to avoid duplicating its 64-byte hash and
  // exhausting the runtime disk during rollout.
  [{ symbol: 1, brokerSymbol: 1, eventTime: 1 }],
  [{ symbol: 1, captureMode: 1, eventTime: -1 }],
  [{ eventTime: -1 }],
  [{ symbol: 1, availableTime: 1 }],
  [{ ingestionTime: 1 }]
]);
export const SpreadSchema = collection({
  symbol: String, brokerSymbol: String, timestamp: Date, eventTime: Date,
  availableTime: Date, ingestionTime: Date, bid: Number, ask: Number,
  spreadPoints: Number, spreadPrice: Number, percentile: Number,
  maxAllowedSpreadPoints: Number, isSpreadAllowed: Boolean,
  brokerMetadataVersion: String, source: String
}, [[{ symbol: 1, timestamp: 1 }], [{ symbol: 1, availableTime: 1 }]]);
export const BrokerSymbolMetadataSchema = collection({
  metadataKey: String, metadataVersion: String, symbol: String, brokerSymbol: String,
  accountServer: String, observedAt: Date, lastObservedAt: Date, availableTime: Date, ingestionTime: Date,
  digits: Number, point: Number, tickSize: Number, tickValue: Number,
  tickValueProfit: Number, tickValueLoss: Number, contractSize: Number,
  volumeMin: Number, volumeMax: Number, volumeStep: Number,
  stopsLevel: Number, freezeLevel: Number, tradeMode: Number, fillingMode: Number,
  currencyBase: String, currencyProfit: String, currencyMargin: String,
  swapLong: Number, swapShort: Number, swapMode: Number,
  brokerTimeOffsetSeconds: Number, rawPayload: Schema.Types.Mixed
}, [
  [{ metadataKey: 1 }, { unique: true }],
  [{ symbol: 1, availableTime: -1 }],
  [{ accountServer: 1, brokerSymbol: 1, availableTime: -1 }]
]);
export const NewsRawSchema = collection({
  source: String, sourceType: { type: String, enum: ['GDELT', 'FED_RSS', 'BOE_RSS', 'ECB_RSS', 'MANUAL', 'OTHER'] },
  title: String, body: String, url: String, language: String,
  publishedAt: Date, eventTime: Date, availableTime: Date, collectedAt: Date,
  ingestionTime: Date, processingTime: Date, sourceTime: Date,
  rawPayload: Schema.Types.Mixed, contentHash: String, canonicalHash: String,
  sourceReliability: Number, isDuplicate: Boolean, duplicateOf: Schema.Types.ObjectId,
  observationSchemaVersion: String, telegramDeliveredAt: Date
}, [[{ contentHash: 1 }, { unique: true }], [{ source: 1, publishedAt: -1 }], [{ availableTime: -1 }], [{ isDuplicate: 1 }], [{ telegramDeliveredAt: 1, createdAt: -1 }]]);
export const NewsAiAnalysisSchema = collection({
  newsId: Schema.Types.ObjectId, modelProvider: String, modelName: String,
  modelVersion: String, promptVersion: String, schemaVersion: String,
  temperature: Number, contentHash: String, processingTimestamp: Date,
  tokenUsage: Schema.Types.Mixed, apiCost: Number,
  eventType: String, country: String, currency: String, affectedSymbols: [String],
  structuredSignals: Schema.Types.Mixed, tone: String, impactLevel: String,
  expectedBias: Schema.Types.Mixed, confidence: Number, complexity: String,
  tradePermission: String, summary: String, reason: String, titleFa: String,
  summaryFa: String, reasonFa: String, marketImpactFa: String,
  rawAiResponse: String, validatedResponse: Schema.Types.Mixed,
  jsonValid: Boolean, validationErrors: [String], fallbackReason: String, analyzedAt: Date
}, [[{ newsId: 1 }], [{ contentHash: 1, modelVersion: 1, promptVersion: 1 }], [{ eventType: 1, currency: 1, analyzedAt: -1 }], [{ affectedSymbols: 1 }], [{ confidence: -1 }], [{ tradePermission: 1 }]]);
export const NewsClusterSchema = collection({ clusterKey: String, title: String, titleFa: String, summary: String, summaryFa: String, reasonFa: String, newsIds: [Schema.Types.ObjectId], mainNewsId: Schema.Types.ObjectId, sourceNames: [String], sourceCount: Number, affectedSymbols: [String], eventType: String, currency: String, expectedBias: Schema.Types.Mixed, biasVotes: Schema.Types.Mixed, structuredSignals: Schema.Types.Mixed, confidence: Number, impactLevel: String, conflicting: Boolean, primaryScore: Number, eventTime: Date, availableTime: Date, processingTime: Date, firstSeenAt: Date, lastSeenAt: Date, observationSchemaVersion: String, importanceScore: Number, telegramDeliveredAt: Date }, [[{ clusterKey: 1 }, { unique: true }], [{ availableTime: 1 }], [{ lastSeenAt: -1 }], [{ telegramDeliveredAt: 1, lastSeenAt: -1 }], [{ importanceScore: -1, lastSeenAt: -1 }]]);
export const NewsReactionSchema = collection({ reactionKey: String, clusterId: Schema.Types.ObjectId, symbol: String, timeframe: String, eventAt: Date, prePrice: Number, return15m: Number, return1h: Number, return4h: Number, actualDirection1h: Number, expectedBias: String, biasAligned: Boolean, confidence: Number, impactLevel: String, sourceCount: Number, conflicting: Boolean, featureVector: [Number], featureNames: [String], labeledAt: Date }, [[{ reactionKey: 1 }, { unique: true }], [{ clusterId: 1, symbol: 1 }], [{ symbol: 1, eventAt: -1 }], [{ labeledAt: -1 }]]);
export const EconomicEventSchema = collection({
  sourceEventKey: String, sourceEventId: String, canonicalReleaseKey: String, eventTypeId: String, eventFamily: String, polarity: String,
  eventName: String, country: String, currency: String, reportingPeriod: String, scheduledAt: Date, actualAvailableAt: Date, firstSeenAt: Date, lastObservedAt: Date, revisionObservedAt: Date,
  actual: Schema.Types.Mixed, forecast: Schema.Types.Mixed, forecastAtRelease: Schema.Types.Mixed, previous: Schema.Types.Mixed, revisedPrevious: Schema.Types.Mixed,
  // Immutable first-known release values.  The live fields above may be
  // revised by a provider; these fields preserve the point-in-time payload
  // used by causal training and historical surprise features.
  firstActual: Schema.Types.Mixed, firstActualAvailableAt: Date, firstForecastAtRelease: Schema.Types.Mixed,
  initialPrevious: Schema.Types.Mixed, firstRevisedPrevious: Schema.Types.Mixed, firstRevision: Number,
  revision: Number, unit: String, impactLevel: String, source: String, knowledgeMode: String, rawPayload: Schema.Types.Mixed, telegramDeliveredAt: Date
}, [[{ sourceEventKey: 1 }, { unique: true }], [{ canonicalReleaseKey: 1, scheduledAt: 1 }], [{ eventTypeId: 1, scheduledAt: 1 }], [{ currency: 1, scheduledAt: 1 }], [{ impactLevel: 1, scheduledAt: 1 }], [{ telegramDeliveredAt: 1, createdAt: -1 }]]);
export const EconomicEventObservationSchema = collection({
  observationKey: String, sourceEventKey: String, sourceEventId: String, canonicalReleaseKey: String, eventTypeId: String, source: String,
  eventName: String, country: String, currency: String, eventFamily: String, polarity: String, impactLevel: String, reportingPeriod: String,
  scheduledAt: Date, observedAt: Date, availableAt: Date, actualAvailableAt: Date,
  actual: Schema.Types.Mixed, forecast: Schema.Types.Mixed, previous: Schema.Types.Mixed,
  revisedPrevious: Schema.Types.Mixed, revision: Number, knowledgeMode: String, payloadHash: String, rawPayload: Schema.Types.Mixed
}, [[{ observationKey: 1 }, { unique: true }], [{ canonicalReleaseKey: 1, availableAt: 1 }], [{ eventTypeId: 1, availableAt: 1 }]]);
export const EconomicEventReactionSchema = collection({
  reactionKey: String, canonicalReleaseKey: String, bundleId: String, symbol: String, releaseAt: Date, tradableDecisionAt: Date,
  return1m: Number, return5m: Number, return15m: Number, return60m: Number, mfe: Number, mae: Number, spreadShock: Number,
  contamination: Boolean, quality: String, source: String, surpriseZ: Number, surpriseMagnitude: Number, surpriseKnown: Boolean, featureVersion: String
}, [[{ reactionKey: 1 }, { unique: true }], [{ canonicalReleaseKey: 1, symbol: 1 }], [{ symbol: 1, releaseAt: -1 }]]);
export const MacroSeriesSchema = collection({
  seriesId: String, source: { type: String, enum: ['FRED', 'BLS', 'BEA', 'ECB', 'OTHER'] },
  country: String, name: String, timestamp: Date, observationDate: Date,
  releaseDate: Date, availableTime: Date, ingestionTime: Date, processingTime: Date,
  vintageDate: Date, vintageId: String, originalValue: Number, revisedValue: Number,
  value: Number, isRevision: Boolean, revisionOf: String,
  unit: String, frequency: String, schemaVersion: String, rawPayload: Schema.Types.Mixed
}, [[{ seriesId: 1, observationDate: 1, vintageDate: 1 }, { unique: true, sparse: true }], [{ seriesId: 1, availableTime: 1 }], [{ source: 1, timestamp: 1 }]]);
export const TechnicalFeatureSchema = collection({
  symbol: String, timeframe: String, timestamp: Date, eventTime: Date,
  availableTime: Date, processingTime: Date, featureSetVersion: String,
  sourceObservationVersion: String, missingMask: Schema.Types.Mixed,
  emaFast: Number, emaSlow: Number, rsi: Number, atr: Number, macd: Number,
  macdSignal: Number, bollingerUpper: Number, bollingerMiddle: Number,
  bollingerLower: Number, volatility: Number, trendStrength: Number,
  regime: String, supportLevels: [Number], resistanceLevels: [Number]
}, [[{ symbol: 1, timeframe: 1, timestamp: 1 }, { unique: true }], [{ featureSetVersion: 1, availableTime: 1 }]]);
export const ModelFeatureSchema = collection({
  featureKey: String, symbol: String, timeframe: String, timestamp: Date,
  eventTime: Date, availableTime: Date, processingTime: Date,
  datasetVersion: String, featureSetVersion: String, stateVersion: String,
  featureNames: [String], featureVector: [Number], missingMask: Schema.Types.Mixed,
  technicalFeatures: Schema.Types.Mixed, newsFeatures: Schema.Types.Mixed,
  macroFeatures: Schema.Types.Mixed, regimeFeatures: Schema.Types.Mixed,
  riskFeatures: Schema.Types.Mixed, sourceVersions: Schema.Types.Mixed,
  label: Schema.Types.Mixed, labelHorizon: String
}, [[{ featureKey: 1 }, { unique: true, sparse: true }], [{ symbol: 1, timeframe: 1, availableTime: 1 }]]);
export const SignalSchema = collection({ signalId: String, decisionKey: String, symbol: String, timeframe: String, strategy: { type: String, enum: ['standard', 'fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary'], default: 'standard' }, timestamp: Date, direction: { type: String, enum: ['buy', 'sell', 'wait', 'no_trade'] }, confidence: Number, directionalMass: Number, conditionalConfidence: Number, unconditionalDirectionProbability: Number, confidenceBasis: String, technicalScore: Number, newsScore: Number, macroScore: Number, regimeScore: Number, riskScore: Number, modelPredictionScore: Number, finalScore: Number, riskStatus: { type: String, enum: ['allowed', 'blocked'] }, riskBlockReasons: [String], reason: [String], invalidationConditions: [String], sourceModelVersions: Schema.Types.Mixed, auditLineage: Schema.Types.Mixed, telegramDeliveredAt: Date }, [[{ signalId: 1 }, { unique: true }], [{ decisionKey: 1 }, { unique: true, sparse: true }], [{ symbol: 1, timestamp: -1 }], [{ direction: 1 }], [{ strategy: 1, timestamp: -1 }], [{ riskStatus: 1 }], [{ riskStatus: 1, createdAt: -1 }], [{ telegramDeliveredAt: 1, createdAt: -1 }]]);
SignalSchema.add({ candleExecutionKey: { type: String, maxlength: 256 } });
SignalSchema.index({ candleExecutionKey: 1 }, { unique: true, sparse: true });
export const OrderSchema = collection({
  orderId: String, executionId: String, signalId: String, paperDecisionKey: String,
  symbol: String, brokerSymbol: String,
  strategy: { type: String, enum: ['standard', 'fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary'], default: 'standard' },
  direction: String, lot: Number, entryPrice: Number, stopLoss: Number, takeProfit: Number,
  spreadPoints: Number, riskBudget: Number, estimatedStopRisk: Number, effectiveRiskReward: Number,
  status: String, source: String, brokerOrderTicket: Number, brokerDealTicket: Number,
  modelVersion: String, modelStatus: String, blockReasons: [String],
  riskDecisionId: String, riskPolicyVersion: String, riskAuthorizationHash: String,
  requestFingerprint: String, reconciliationStatus: String, idempotentReplay: Boolean,
  auditLineage: Schema.Types.Mixed, mt5Request: Schema.Types.Mixed,
  mt5Response: Schema.Types.Mixed, isDemo: Boolean
}, [
  [{ orderId: 1 }, { unique: true }],
  [{ executionId: 1 }, { unique: true, sparse: true }],
  [{ source: 1, paperDecisionKey: 1 }, { unique: true, partialFilterExpression: { source: 'paper', paperDecisionKey: { $type: 'string' } } }],
  [{ source: 1, createdAt: -1 }],
  [{ signalId: 1 }]
]);
export const PositionSchema = collection({
  positionId: String, orderId: String, executionId: String, signalId: String,
  paperDecisionKey: String, symbol: String, brokerSymbol: String,
  strategy: { type: String, enum: ['standard', 'fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary'], default: 'standard' },
  brokerPositionTicket: Number, direction: String, lot: Number, entryPrice: Number,
  stopLoss: Number, initialStopLoss: Number, brokerStopLoss: Number,
  takeProfit: Number, openedAt: Date, expiresAt: Date,
  closedAt: Date, closedAtProvenance: String, closingStartedAt: Date, status: String, pnl: Number,
  unrealizedPnl: Number, grossUnrealizedPnl: Number, swapPnl: Number,
  entryTransactionCosts: Number, estimatedExitTransactionCosts: Number,
  transactionCostEstimateComplete: Boolean,
  lastPrice: Number, initialRisk: Number,
  requestedRiskBudget: Number, lastMarkedCandleTime: Date, barsHeld: Number,
  maxFavorableR: Number, maxAdverseR: Number,
  maxFavorableAt: Date, maxAdverseAt: Date, peakUnrealizedPnl: Number,
  troughUnrealizedPnl: Number, currentR: Number, givebackR: Number,
  lastBrokerMarkAt: Date, consecutiveWeakBars: Number, momentumEwmaR: Number,
  lastExitObservationAt: Date, lastExitObservedR: Number,
  exitIntervalHighR: Number, exitIntervalLowR: Number,
  lastExecutableClose: Number, lastExitRecommendation: String,
  lastExitRecommendationAt: Date, exitPolicyVersion: String,
  lastMomentumThesisExitShadow: Schema.Types.Mixed,
  lastMomentumThesisExitShadowAt: Date,
  source: String, modelVersions: Schema.Types.Mixed, auditLineage: Schema.Types.Mixed,
  tradeChannelPublicationEligible: Boolean, tradeChannelPublicationVersion: String,
  tradeChannelEntryDeliveredAt: Date, tradeChannelEntryMessageId: Number,
  tradeChannelEntryChannelId: String, tradeChannelEntryThreadId: Number,
  tradeChannelEntryTechnicalAnalysis: Schema.Types.Mixed
}, [
  [{ positionId: 1 }, { unique: true }],
  [{ signalId: 1, source: 1 }, { unique: true, sparse: true }],
  [{ source: 1, paperDecisionKey: 1 }, { unique: true, partialFilterExpression: { source: 'paper', paperDecisionKey: { $type: 'string' } } }],
  [{ source: 1, status: 1, symbol: 1 }],
  [{ source: 1, tradeChannelPublicationEligible: 1, tradeChannelPublicationVersion: 1, tradeChannelEntryDeliveredAt: 1, openedAt: 1 }]
]);
export const TradeSchema = collection({
  tradeId: String, executionId: String, signalId: String, orderId: String,
  positionId: String, paperDecisionKey: String, symbol: String, brokerSymbol: String,
  strategy: { type: String, enum: ['standard', 'fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary'], default: 'standard' },
  direction: String, lot: Number, entryPrice: Number, exitPrice: Number,
  stopLoss: Number, takeProfit: Number, openedAt: Date, closedAt: Date,
  closedAtProvenance: String,
  pnl: Number, pnlPercent: Number, rMultiple: Number, fees: Number,
  spreadCost: Number, slippageCost: Number,
  maxFavorableR: Number, maxAdverseR: Number,
  maxFavorableAt: Date, maxAdverseAt: Date, peakToExitGivebackR: Number,
  peakUnrealizedPnl: Number, troughUnrealizedPnl: Number,
  barsHeld: Number, exitLearningSummary: Schema.Types.Mixed,
  result: { type: String, enum: ['win', 'loss', 'breakeven', 'open'] },
  reason: String,
  exitReasonCategory: {
    type: String,
    enum: ['full_take_profit', 'initial_stop_loss', 'trailing_stop_loss', 'manual_exit', 'strategy_exit', 'breakeven', 'other']
  },
  exitReasonEvidence: Schema.Types.Mixed,
  modelVersions: Schema.Types.Mixed, auditLineage: Schema.Types.Mixed,
  source: { type: String, enum: ['paper', 'demo', 'live'] }, telegramDeliveredAt: Date,
  realizedPnlHistoryAvailable: Boolean,
  tradeChannelPublicationEligible: Boolean, tradeChannelPublicationVersion: String,
  tradeChannelExitDeliveredAt: Date, tradeChannelExitMessageId: Number,
  tradeChannelExitChannelId: String, tradeChannelExitThreadId: Number
}, [
  [{ tradeId: 1 }, { unique: true }],
  [{ source: 1, positionId: 1 }, { unique: true, partialFilterExpression: { source: 'paper', positionId: { $type: 'string' } } }],
  [{ source: 1, paperDecisionKey: 1 }, { unique: true, partialFilterExpression: { source: 'paper', paperDecisionKey: { $type: 'string' } } }],
  [{ source: 1, closedAt: -1 }],
  [{ source: 1, telegramDeliveredAt: 1, createdAt: -1 }],
  [{ source: 1, tradeChannelPublicationEligible: 1, tradeChannelPublicationVersion: 1, realizedPnlHistoryAvailable: 1, tradeChannelExitDeliveredAt: 1, closedAt: 1 }]
]);
export const ExitLearningObservationSchema = collection({
  observationKey: String, positionId: String, paperDecisionKey: String,
  tradeId: String, source: String, symbol: String, strategy: String,
  direction: String,
  openedAt: Date, observedAt: Date, observationBucket: Date, barIndex: Number,
  policyVersion: String, stateVersion: String,
  initialStopLoss: Number, initialRisk: Number, takeProfit: Number,
  executableClose: Number, hypotheticalExitPrice: Number,
  currentPnl: Number, grossUnrealizedPnl: Number, swapPnl: Number,
  entryTransactionCosts: Number, estimatedExitTransactionCosts: Number,
  transactionCostEstimateComplete: Boolean,
  costModelVersion: String, historicalReplay: Schema.Types.Mixed,
  currentR: Number, maxFavorableR: Number,
  maxAdverseR: Number, givebackR: Number,
  intervalHighR: Number, intervalLowR: Number, directionalBodyR: Number,
  currentStopR: Number, distanceToStopR: Number,
  distanceToTargetR: Number, executionCostR: Number,
  directionalCloseDeltaR: Number, rangeR: Number, spreadPoints: Number,
  spreadCostR: Number, weakBars: Number, momentumEwmaR: Number,
  momentumAccelerationR: Number, directionalCloseLocation: Number,
  volumeZscore: Number, volumeAcceleration: Number,
  rangeAcceleration: Number, directionalVolumeImpulse: Number,
  liquiditySweepAgainstPosition: Number, liquiditySweepWithPosition: Number,
  volumeMomentumDivergence: Number, microstructureWeaknessScore: Number,
  entryTrendSupport: Number, entryMomentumSupport: Number,
  entryNewsSupport: Number, entryHorizonAgreement: Number,
  currentTrendSupport: Number, currentMomentumSupport: Number,
  currentNewsSupport: Number, currentVolatilityLevel: Number,
  currentCalendarRisk: Number, currentNewsBlackout: Boolean,
  marketFeatureQuality: Number,
  // Exact point-in-time Unified state observed while the position was open.
  // This reuses the incumbent model contract; it is research evidence for
  // entry/exit meta-labeling and never grants execution authority by itself.
  currentStateAvailable: Boolean, currentStateAgeSeconds: Number,
  currentStateContractVersion: String, currentStatePointInTimeSafe: Boolean,
  currentStateExecutionAuthority: Boolean,
  currentStateVersion: String, currentFeatureSetVersion: String,
  currentFeatureNames: {
    type: [String], default: [], validate: (values: unknown[]) => Array.isArray(values)
      && values.length <= 512
      && new Set(values).size === values.length
      && values.every((value) => typeof value === 'string' && value.length > 0 && value.length <= 96 && /^[a-zA-Z0-9_.:-]+$/.test(value))
  },
  currentFeatures: {
    type: [Number], default: [], validate: (values: unknown[]) => Array.isArray(values)
      && values.length <= 512
      && values.every((value) => typeof value === 'number' && Number.isFinite(value) && Math.abs(value) <= 1_000_000)
  },
  currentFeatureVectorHash: String,
  currentAttribution: Schema.Types.Mixed,
  tickDynamicsAvailable: Boolean, tickDynamicsSamples: Number,
  tickQuoteRatePerSecond: Number, tickSignedMoveImbalance: Number,
  tickMidReturn: Number, tickMidRealizedVolatility: Number,
  tickMeanSpreadPrice: Number, tickMaxSpreadPrice: Number,
  momentumThesisExitShadow: Schema.Types.Mixed,
  recommendation: {
    type: String,
    enum: ['hold', 'protect_breakeven', 'protect_profit_exit']
  },
  triggerReasons: [String], hypotheticalExitPnl: Number, hypotheticalExitR: Number,
  maturity: { type: String, enum: ['pending', 'matured', 'excluded'], default: 'pending' },
  finalExitPrice: Number, finalPnl: Number, finalR: Number, finalReason: String,
  exitAdvantageR: Number, continuationR: Number,
  downsideBarrierR: Number, upsideBarrierR: Number, labelHorizonBars: Number,
  firstPassageEvent: String, labelContractVersion: String,
  labelAvailableAt: Date, exclusionReason: String,
  label: { type: String, enum: ['exit_now', 'hold', 'indifferent'] },
  maturedAt: Date
}, [
  [{ observationKey: 1 }, { unique: true }],
  [{ positionId: 1, observedAt: 1 }, { unique: true }],
  [{ maturity: 1, recommendation: 1, observedAt: -1 }],
  [{ symbol: 1, strategy: 1, observedAt: -1 }],
  [{ source: 1, maturity: 1, strategy: 1, symbol: 1, maturedAt: -1 }]
]);
const demoProbabilitiesSchema = new Schema({
  '-1': { type: Number, required: true, min: 0, max: 1 },
  '0': { type: Number, required: true, min: 0, max: 1 },
  '1': { type: Number, required: true, min: 0, max: 1 }
}, { _id: false, strict: 'throw' });
const demoBrokerCostCurrencySchema = new Schema({
  commission: { type: Number, default: null },
  swap: { type: Number, default: null },
  fee: { type: Number, default: null },
  total: { type: Number, default: null }
}, { _id: false, strict: 'throw' });
const demoBrokerCostProvenanceSchema = new Schema({
  contractVersion: {
    type: String,
    required: true,
    enum: ['demo-broker-cost-provenance-v1']
  },
  derivation: {
    type: String,
    required: true,
    enum: ['persisted_at_broker_close_v1']
  },
  priceSource: {
    type: String,
    required: true,
    enum: ['mt5_executable_entry_and_exit_deal_fills']
  },
  priceEmbeddedCosts: {
    type: [String],
    required: true,
    enum: ['spread', 'fill_slippage']
  },
  rewardReturnCostApplication: {
    type: String,
    required: true,
    enum: ['none_cost_already_embedded_in_fill_prices']
  },
  estimatedCostReturn: { type: Number, required: true, min: 0, max: 1 },
  resolvedCostReturn: { type: Number, required: true, min: 0, max: 1 },
  resolvedCostReturnSource: {
    type: String,
    required: true,
    enum: ['broker', 'estimated', 'zero']
  },
  resolvedCostReturnAppliedToReward: { type: Boolean, required: true },
  realizedPnlSource: {
    type: String,
    required: true,
    enum: ['mt5_immutable_deal_history_net_cash_pnl']
  },
  grossRealizedPnl: { type: Number, default: null },
  netRealizedPnl: { type: Number, default: null },
  transactionCostBreakdownCurrency: {
    type: demoBrokerCostCurrencySchema,
    required: true
  }
}, { _id: false, strict: 'throw' });
const boundedFeatureVector = {
  validator: (values: unknown[]): boolean => Array.isArray(values)
    && values.length <= 512
    && values.every((value) => typeof value === 'number' && Number.isFinite(value) && Math.abs(value) <= 1_000_000),
  message: 'FEATURE_VECTOR_INVALID'
};
const boundedFeatureNames = {
  validator: (values: unknown[]): boolean => Array.isArray(values)
    && values.length <= 512
    && new Set(values).size === values.length
    && values.every((value) => typeof value === 'string' && value.length > 0 && value.length <= 96 && /^[a-zA-Z0-9_.:-]+$/.test(value)),
  message: 'FEATURE_NAMES_INVALID'
};
const boundedReasons = {
  validator: (values: unknown[]): boolean => Array.isArray(values)
    && values.length <= 32
    && values.every((value) => typeof value === 'string' && value.length > 0 && value.length <= 160),
  message: 'BLOCK_REASONS_INVALID'
};
export const DemoExperienceSchema = new Schema({
  experienceId: { type: String, required: true, maxlength: 200 },
  signalId: { type: String, required: true, maxlength: 160, match: /^[a-zA-Z0-9._:-]+$/ },
  decisionKey: { type: String, maxlength: 256, match: /^[a-zA-Z0-9._:+-]+$/ },
  strategy: { type: String, required: true, enum: ['fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary'] },
  source: { type: String, required: true, enum: ['demo'], default: 'demo' },
  modelVersion: { type: String, required: true, maxlength: 200 },
  symbol: { type: String, required: true, maxlength: 24, match: /^[A-Z0-9._-]+$/ },
  timeframe: { type: String, required: true, maxlength: 12, match: /^[A-Z0-9]+$/ },
  timestamp: { type: Date, required: true },
  decisionTimestamp: { type: Date, required: true },
  featureNames: { type: [String], default: [], validate: boundedFeatureNames },
  features: { type: [Number], default: [], validate: boundedFeatureVector },
  rawPrediction: { type: Number, enum: [-1, 0, 1] },
  executedAction: { type: Number, required: true, enum: [-1, 0, 1] },
  probabilities: { type: demoProbabilitiesSchema },
  confidence: { type: Number, required: true, min: 0, max: 1 },
  decisionEntryPrice: { type: Number, min: 0 },
  entryPrice: { type: Number, min: 0 },
  exitPrice: { type: Number, min: 0 },
  spreadPoints: { type: Number, min: 0, max: 1_000_000 },
  estimatedCostReturn: { type: Number, min: 0, max: 1 },
  actualCostReturn: { type: Number, min: 0, max: 1 },
  totalCostReturn: { type: Number, min: 0, max: 1 },
  costAppliedToRewardReturn: { type: Number, min: 0, max: 1 },
  returnSemantics: {
    type: String,
    enum: [
      'hypothetical_price_net_of_incremental_cost_v1',
      'broker_executable_fill_price_cost_embedded_v1'
    ]
  },
  brokerCostProvenance: { type: demoBrokerCostProvenanceSchema },
  actualCostSource: { type: String, enum: ['broker', 'estimated', 'zero'] },
  executionStatus: { type: String, required: true, enum: ['observed', 'shadow', 'not_attempted', 'blocked', 'rejected', 'filled', 'opened', 'closed'], default: 'observed' },
  blockReasons: { type: [String], default: [], validate: boundedReasons },
  sourceModelVersions: Schema.Types.Mixed,
  trainingSymbol: { type: String, maxlength: 24 },
  coordinatorBundleId: { type: String, maxlength: 180 },
  sourceModelVersionsHash: { type: String, match: /^[a-f0-9]{64}$/ },
  featureVectorHash: { type: String, match: /^[a-f0-9]{64}$/ },
  stateVersion: String,
  featureCount: Number,
  trainingScopeContract: String,
  experienceUse: String,
  explorationOnly: Boolean,
  modelPromotionEligible: Boolean,
  approvedPerformanceEligible: Boolean,
  automaticApprovalAllowed: Boolean,
  expertBlend: Schema.Types.Mixed,
  orderId: { type: String, maxlength: 200 },
  positionId: { type: String, maxlength: 200 },
  tradeId: { type: String, maxlength: 200 },
  direction: { type: String, enum: ['buy', 'sell'] },
  lot: { type: Number, min: 0 },
  stopLoss: { type: Number, min: 0 },
  takeProfit: { type: Number, min: 0 },
  openedAt: Date,
  closedAt: Date,
  realizedPnl: Number,
  marketReturn: { type: Number, validate: { validator: Number.isFinite, message: 'MARKET_RETURN_INVALID' } },
  rewardReturn: { type: Number, validate: { validator: Number.isFinite, message: 'REWARD_RETURN_INVALID' } },
  labelDirection: { type: Number, enum: [-1, 0, 1] },
  result: { type: String, enum: ['win', 'loss', 'breakeven'] },
  maturity: { type: String, required: true, enum: ['pending', 'excluded', 'mature'], default: 'pending' },
  mature: { type: Boolean, required: true, default: false },
  trainingEligible: { type: Boolean, required: true, default: false },
  maturedAt: Date
}, { timestamps: { createdAt: 'createdAt', updatedAt: 'updatedAt' }, strict: 'throw' });
DemoExperienceSchema.index({ experienceId: 1 }, { unique: true });
DemoExperienceSchema.index({ signalId: 1 }, { unique: true });
DemoExperienceSchema.index({ decisionKey: 1 }, { sparse: true });
DemoExperienceSchema.index({ source: 1, strategy: 1, trainingEligible: 1, maturedAt: -1 });
DemoExperienceSchema.index({ executionStatus: 1, updatedAt: -1 });
export const DatasetManifestSchema = collection({
  manifestId: String, datasetName: String, datasetVersion: String,
  purpose: { type: String, enum: ['training', 'validation', 'test', 'holdout', 'inference', 'backtest'] },
  schemaVersion: String, stateVersion: String, featureSetVersion: String,
  labelContractVersion: String, costModelVersion: String,
  featureNames: [String], featureCount: Number, rowCount: Number, labeledRows: Number,
  symbols: [String], timeframe: String, horizonMinutes: Number,
  periodStart: Date, periodEnd: Date, generatedAt: Date,
  pointInTime: Boolean, sourceVersions: Schema.Types.Mixed,
  queryParameters: Schema.Types.Mixed, contentHash: String, codeCommit: String,
  immutable: { type: Boolean, default: true }
}, [[{ manifestId: 1 }, { unique: true }], [{ datasetName: 1, generatedAt: -1 }], [{ stateVersion: 1, horizonMinutes: 1, generatedAt: -1 }]]);
export const ModelVersionSchema = collection({
  modelVersion: String, modelType: String, algorithm: String, architecture: Schema.Types.Mixed,
  // Canonical singleton instrument scope. Unified artifacts without this
  // field are legacy pooled research artifacts and must never be served.
  trainingSymbol: String,
  inputContract: Schema.Types.Mixed, sequenceLength: Number, parameterCount: Number,
  epochCurves: Schema.Types.Mixed, trainingCurves: Schema.Types.Mixed,
  inferenceLatencyMs: Number, runtimeMetadata: Schema.Types.Mixed, researchOnly: Boolean,
  deploymentStage: String, finalTradeDecision: Boolean,
  artifactPath: String, artifactHash: String, featureSet: [String], featureSetVersion: String,
  bundleId: String, stateVersion: String, datasetVersion: String, datasetManifestId: String,
  scalerVersion: String, newsPromptVersion: String, costModelVersion: String,
  codeCommit: String, seed: Number, fold: Number, experimentId: String,
  hyperparameters: Schema.Types.Mixed, labelContract: Schema.Types.Mixed,
  trainingPeriod: Schema.Types.Mixed, validationPeriod: Schema.Types.Mixed,
  testPeriods: Schema.Types.Mixed, validationMetrics: Schema.Types.Mixed,
  backtestMetrics: Schema.Types.Mixed, stressMetrics: Schema.Types.Mixed,
  seedMetrics: Schema.Types.Mixed, foldMetrics: Schema.Types.Mixed,
  ablationMetrics: Schema.Types.Mixed, calibrationMetrics: Schema.Types.Mixed,
  shadowTestMetrics: Schema.Types.Mixed,
  status: {
    type: String,
    enum: [
      'trained', 'candidate', 'validated', 'backtested', 'shadow_testing',
      'shadow', 'paper', 'approved', 'champion', 'production', 'deployed',
      'retired', 'rejected'
    ]
  },
  promotionGate: Schema.Types.Mixed, approvedBy: String, approvalNote: String,
  approvedAt: Date, deployedAt: Date, retiredAt: Date
}, [
  [{ modelVersion: 1 }, { unique: true }],
  [{ trainingSymbol: 1, bundleId: 1, modelType: 1 }],
  [{ datasetManifestId: 1 }],
  [{ status: 1, createdAt: -1 }],
  [{ modelType: 1, createdAt: -1 }],
  [{ trainingSymbol: 1, modelType: 1, status: 1, createdAt: -1 }]
]);
export const ModelPredictionSchema = collection({ predictionKey: String, modelVersion: String, modelType: String, symbol: String, timeframe: String, timestamp: Date, horizon: String, prediction: Schema.Types.Mixed, probabilityUp: Number, probabilityDown: Number, probabilityNoTrade: Number, probabilities: Schema.Types.Mixed, confidence: Number, featuresUsed: Number, metadata: Schema.Types.Mixed, realizedOutcome: Schema.Types.Mixed, feedbackAttemptedAt: Date, feedbackNextAttemptAt: Date, feedbackAttemptCount: { type: Number, default: 0 } }, [[{ predictionKey: 1 }, { unique: true, sparse: true }], [{ modelVersion: 1, timestamp: -1 }], [{ symbol: 1, timeframe: 1, timestamp: -1 }], [{ 'metadata.bundleId': 1, modelType: 1, 'realizedOutcome.status': 1 }], [{ 'realizedOutcome.labeledAt': -1, modelVersion: 1 }], [{ 'realizedOutcome.maturedAt': 1, timestamp: 1 }], [{ 'realizedOutcome.status': 1, 'metadata.feedbackEligible': 1, 'realizedOutcome.maturedAt': -1, timestamp: -1 }], [{ 'realizedOutcome.status': 1, 'metadata.feedbackEligible': 1, symbol: 1, timeframe: 1, horizon: 1, 'realizedOutcome.maturedAt': -1, timestamp: -1 }], [{ 'realizedOutcome.status': 1, feedbackNextAttemptAt: 1, feedbackAttemptedAt: 1, timestamp: 1 }]]);
export const UnifiedDecisionSchema = collection({
  decisionKey: String, decisionId: String, decisionSchemaVersion: String,
  bundleId: String, symbol: String,
  timestamp: Date, eventTime: Date, availableTime: Date, processingTime: Date,
  decision: String, action: String, dominantDirection: String,
  proposedTargetPosition: Number, approvedTargetPosition: Number,
  confidence: Number, calibratedConfidence: Number, uncertainty: Number,
  ensembleDisagreement: Number, edgeR: Number, expectedReturn: Number,
  costBreakdown: Schema.Types.Mixed, regimeProbabilities: Schema.Types.Mixed,
  newsBlackout: Boolean, newsQuality: String, newsScore: Number,
  newsConflict: Boolean, newsSnapshot: Schema.Types.Mixed,
  calendarQuality: String, calendarSnapshot: Schema.Types.Mixed,
  heads: Schema.Types.Mixed, attribution: Schema.Types.Mixed,
  gateChecks: Schema.Types.Mixed, marketSnapshot: Schema.Types.Mixed,
  router: Schema.Types.Mixed, expertBlend: Schema.Types.Mixed,
  rlPolicyEvidence: Schema.Types.Mixed,
  factorCalibration: Schema.Types.Mixed,
  numericEvent: Schema.Types.Mixed,
  featureNames: { type: [String], default: [], validate: boundedFeatureNames },
  features: { type: [Number], default: [], validate: boundedFeatureVector },
  featureVectorHash: String,
  directionalMass: Number, conditionalConfidence: Number, confidenceBasis: String,
  reasons: [String], paper: String, demoExecution: String, executionStage: String,
  signalId: String, executionSnapshot: Schema.Types.Mixed,
  trainingSymbol: String, coordinatorBundleId: String,
  modelVersionSemantics: String, sourceModelVersions: Schema.Types.Mixed,
  sourceModelVersionsHash: String, featureCount: Number,
  trainingScopeContract: String, experienceUse: String,
  explorationOnly: Boolean, promotionEligible: Boolean,
  approvedPerformanceEligible: Boolean, automaticApprovalAllowed: Boolean,
  riskDecision: Schema.Types.Mixed, riskPolicyVersion: String,
  stateVersion: String, featureSetVersion: String, datasetVersion: String,
  labelContractVersion: String, costModelVersion: String,
  brokerMetadataVersion: String, sourceVersions: Schema.Types.Mixed,
  immutable: { type: Boolean, default: true }
}, [[{ decisionKey: 1 }, { unique: true }], [{ decisionId: 1 }, { unique: true, sparse: true }], [{ bundleId: 1, timestamp: -1 }], [{ timestamp: -1 }], [{ symbol: 1, timestamp: -1 }], [{ 'rlPolicyEvidence.policyVersion': 1, symbol: 1, timestamp: -1 }, { sparse: true }], [{ action: 1, timestamp: -1 }], [{ signalId: 1 }, { sparse: true }]]);
export const TrainingRunSchema = collection({
  runId: String, modelType: String, trainingSymbol: String, startedAt: Date, finishedAt: Date, status: String,
  parameters: Schema.Types.Mixed, metrics: Schema.Types.Mixed, evaluation: Schema.Types.Mixed,
  architecture: Schema.Types.Mixed, inputContract: Schema.Types.Mixed, sequenceLength: Number,
  parameterCount: Number, epochCurves: Schema.Types.Mixed, trainingCurves: Schema.Types.Mixed,
  inferenceLatencyMs: Number, calibrationMetrics: Schema.Types.Mixed,
  researchOnly: Boolean, deploymentStage: String, finalTradeDecision: Boolean,
  logs: [String], artifactPath: String
}, [[{ runId: 1 }, { unique: true }], [{ trainingSymbol: 1, modelType: 1, finishedAt: 1 }]]);
export const RlEpisodeSchema = collection({ episodeId: String, policyVersion: String, symbol: String, timeframe: String, startedAt: Date, finishedAt: Date, initialBalance: Number, finalBalance: Number, totalReward: Number, maxDrawdown: Number, numberOfTrades: Number, winRate: Number, steps: Number, config: Schema.Types.Mixed }, [[{ episodeId: 1 }, { unique: true }]]);
export const RlPolicySchema = collection({ policyVersion: String, algorithm: String, artifactPath: String, trainingConfig: Schema.Types.Mixed, evaluationMetrics: Schema.Types.Mixed, status: { type: String, enum: ['trained', 'evaluated', 'approved_for_research', 'rejected'] }, autoDeployAllowed: { type: Boolean, default: false } }, [[{ policyVersion: 1 }, { unique: true }], [{ algorithm: 1, createdAt: -1 }]]);
export const RlBacktestSchema = collection({ backtestId: String, policyVersion: String, symbols: [String], timeframe: String, period: Schema.Types.Mixed, metrics: Schema.Types.Mixed, trades: [Schema.Types.Mixed] }, [[{ backtestId: 1 }, { unique: true }]]);
export const RiskEventSchema = collection({ eventId: String, timestamp: Date, symbol: String, severity: { type: String, enum: ['info', 'warning', 'critical'] }, type: String, reason: String, relatedSignalId: String, relatedOrderId: String, executionId: String, riskDecisionId: String, riskPolicyVersion: String, auditLineage: Schema.Types.Mixed, actionTaken: String, telegramDeliveredAt: Date }, [[{ eventId: 1 }, { unique: true }], [{ timestamp: -1 }], [{ severity: 1, timestamp: -1 }], [{ telegramDeliveredAt: 1, createdAt: -1 }]]);
export const OperationalNotificationSchema = collection({
  eventKey: String,
  source: { type: String, enum: ['unified_training', 'impulse_precursor_training', 'rl_training', 'foundation_shadow', 'foundation_historical_evaluation', 'news_language_training'] },
  stage: { type: String, enum: ['started', 'completed', 'rejected', 'failed'] },
  runId: String,
  occurredAt: Date,
  payload: Schema.Types.Mixed,
  telegramDeliveredAt: Date
}, [
  [{ eventKey: 1 }, { unique: true }],
  [{ telegramDeliveredAt: 1, occurredAt: -1 }],
  [{ source: 1, occurredAt: -1 }]
]);
export const SystemLogSchema = collection({ level: String, service: String, message: String, context: Schema.Types.Mixed, timestamp: Date }, [[{ timestamp: -1 }], [{ level: 1, timestamp: -1 }]]);
export const SystemSettingSchema = collection({ key: String, value: Schema.Types.Mixed }, [[{ key: 1 }, { unique: true }]]);

export type MongoModel<T> = Model<T>;
export type MongoDocument<T> = HydratedDocument<T>;
