export type MetricMap = Record<string, number>;
export type ModelVersion = {
  modelVersion: string;
  modelType: string;
  algorithm: string;
  architecture?: string;
  status: string;
  displayName?: string;
  challenger?: string;
  stage?: string;
  displayStatus?: string;
  researchOnly?: boolean;
  executionEligible?: boolean;
  parameterCount?: number;
  sequenceLength?: number;
  seed?: number;
  inferenceLatencyMs?: number;
  inputContract?: Record<string, unknown>;
  epochCurves?: Record<string, number[]>;
  hyperparameters?: Record<string, string | number | boolean>;
  calibrationMetrics?: MetricMap;
  bundleId?: string | null;
  stateVersion?: string | null;
  validationMetrics: MetricMap;
  backtestMetrics: MetricMap;
  shadowTestMetrics: MetricMap;
  createdAt?: string | null;
};
export type TrainingRun = {
  runId: string;
  modelType: string;
  algorithm?: string;
  architecture?: string;
  challenger?: string;
  stage?: string;
  researchOnly?: boolean;
  executionEligible?: boolean;
  parameterCount?: number;
  sequenceLength?: number;
  seed?: number;
  inferenceLatencyMs?: number;
  inputContract?: Record<string, unknown>;
  epochCurves?: Record<string, number[]>;
  hyperparameters?: Record<string, string | number | boolean>;
  calibrationMetrics?: MetricMap;
  status: string;
  startedAt?: string | null;
  finishedAt?: string | null;
  metrics: MetricMap;
};
export type RlPolicy = {
  policyVersion: string;
  algorithm: string;
  status: string;
  trainingConfig?: {
    symbol?: string;
    timeframe?: string;
    stateVersion?: string;
    featureCount?: number;
    [key: string]: unknown;
  };
  evaluationMetrics: MetricMap;
  autoDeployAllowed: boolean;
  createdAt?: string | null;
};
export type UnifiedRlRewardSample = {
  availableAt?: string | null;
  policyReward?: number | null;
  advantage?: number | null;
  cumulativePolicyReward?: number | null;
  action?: string | null;
  source?: 'closed_demo_trade' | 'mature_counterfactual' | string | null;
  session?: string | null;
};
export type UnifiedRlSessionPerformance = {
  session?: string | null;
  samples?: number | null;
  meanPolicyReward?: number | null;
  meanAdvantage?: number | null;
  positiveAdvantageRate?: number | null;
};
export type UnifiedRlShadowFeedback = {
  policyVersion?: string | null;
  symbol?: string | null;
  samples?: number | null;
  wins?: number | null;
  losses?: number | null;
  meanPolicyReward?: number | null;
  cumulativePolicyReward?: number | null;
  meanAdvantage?: number | null;
  positiveAdvantageRate?: number | null;
  maxDrawdown?: number | null;
  latestAvailableAt?: string | null;
  stage?: string | null;
  insufficientSamples?: boolean;
  actualTradeSamples?: number | null;
  counterfactualSamples?: number | null;
  rewardSeries?: UnifiedRlRewardSample[] | null;
  sessionPerformance?: UnifiedRlSessionPerformance[] | null;
};
export type UnifiedRlShadowOverview = {
  generatedAt: string;
  requestedPolicies: number;
  availablePolicies: number;
  feedback: UnifiedRlShadowFeedback[];
};
export type SystemStatus = {
  app: string;
  tradingMode: string;
  autoTradeEnabled: boolean;
  brokerOrderExecutionEnabled?: boolean;
  brokerExecutionScope?: 'verified_demo_unified_candidate_only' | 'legacy_configured' | 'blocked';
  candidateDemoOrderExecutionConfigured?: boolean;
  actualDemoAccountVerification?: 'required_before_every_order' | 'not_configured';
  legacyExecutionLocked?: boolean;
  unifiedPaperEnabled?: boolean;
  liveTradingSupported: boolean;
  liveTradingEnabled?: boolean;
  executionReadiness?: string;
  executionReason?: string;
  disclaimer: string;
};
export type ResearchStatus = {
  candles?: number;
  ticks?: number;
  technicalFeatures?: number;
  newsClusters?: number;
  newsReactions?: number;
  datasetManifests?: number;
  brokerMetadataVersions?: number;
  marketObservationSchemaVersion?: string;
  unifiedStateVersion?: string;
  latestCandleAt?: string | null;
  latestTickAt?: string | null;
  latestReactionAt?: string | null;
  datasetReady?: boolean;
  marketDatasetReady?: boolean;
  unifiedTrainingDataReady?: boolean;
  newsContextReady?: boolean;
  newsReactionDatasetReady?: boolean;
  thresholds?: {
    minimumCandles?: number;
    minimumTechnicalFeatures?: number;
    minimumDatasetManifests?: number;
    minimumBrokerMetadataVersions?: number;
    minimumNewsClusters?: number;
    minimumNewsReactions?: number;
  };
};
export type RiskStatus = {
  mode?: string;
  autoTradeEnabled?: boolean;
  liveTradingSupported?: boolean;
  settingsRevision?: number;
  blockedSignalsLast24h?: number;
  limits?: Record<string, unknown>;
  recentEvents?: Array<{
    eventId?: string;
    severity?: string;
    type?: string;
    symbol?: string;
    reason?: string;
    actionTaken?: string;
    timestamp?: string | null;
  }>;
};
export type ModelStatus = {
  versions: number;
  trainingRuns: number;
  predictions: number;
  rlPolicies: number;
  rlEpisodes: number;
  latestModel: ModelVersion | null;
  latestNeuralChallenger?: ModelVersion | null;
  latestRlPolicy: RlPolicy | null;
  deploymentPolicy: string;
};
export type ModelRecent = {
  models: ModelVersion[];
  trainingRuns: TrainingRun[];
  rlPolicies: RlPolicy[];
};
export type UnifiedTrainingProgressHead = {
  horizonMinutes?: number | null;
  modelType?: string | null;
  runId?: string | null;
  status?: string | null;
  modelVersion?: string | null;
  datasetVersion?: string | null;
  periodStart?: string | null;
  periodEnd?: string | null;
  samples?: {
    total?: number | null;
    train?: number | null;
    validation?: number | null;
    holdout?: number | null;
  } | null;
  tests?: {
    walkForwardFolds?: number | null;
    walkForwardSeeds?: number | null;
    walkForwardEvaluations?: number | null;
    stressCostMultiplier?: number | null;
  } | null;
  quality?: {
    gatePassed?: boolean | null;
    failureCount?: number | null;
    testNetReturn?: number | null;
    testSharpe?: number | null;
    testHitRate?: number | null;
    testBalancedAccuracy?: number | null;
    testRocAuc?: number | null;
    testMaxDrawdown?: number | null;
    stressNetReturn?: number | null;
  } | null;
};
export type UnifiedTrainingPrequentialShadow = {
  mode?: string | null;
  available?: boolean | null;
  totalPredictions?: number | null;
  maturedPredictions?: number | null;
  pendingPredictions?: number | null;
  excludedPredictions?: number | null;
  activePredictions?: number | null;
  coverage?: number | null;
  hitRate?: number | null;
  activeHitRate?: number | null;
  averageConfidence?: number | null;
  netDirectionalReturn?: number | null;
  averageDirectionalReturn?: number | null;
  firstPredictionAt?: string | null;
  lastLabeledAt?: string | null;
  cumulativeMaturedPredictions?: number | null;
};
export type UnifiedTrainingProgressPoint = {
  bundleId?: string | null;
  status?: 'trained' | 'rejected' | 'partial' | string | null;
  complete?: boolean | null;
  missingHorizons?: number[] | null;
  startedAt?: string | null;
  finishedAt?: string | null;
  durationMs?: number | null;
  heads?: UnifiedTrainingProgressHead[] | null;
  thisRun?: {
    walkForwardEvaluations?: number | null;
    validationHeadSamples?: number | null;
    holdoutHeadSamples?: number | null;
    stressScenarios?: number | null;
    newDatasetVersions?: number | null;
  } | null;
  cumulative?: {
    bundleOrdinal?: number | null;
    /** Compatibility with an earlier progress-contract draft. */
    globalBundleOrdinal?: number | null;
    walkForwardEvaluations?: number | null;
    validationHeadSamples?: number | null;
    holdoutHeadSamples?: number | null;
    stressScenarios?: number | null;
    distinctDatasetVersions?: number | null;
  } | null;
  evidence?: {
    latestPeriodEnd?: string | null;
    comparableHeadCount?: number | null;
    advancedHeadCount?: number | null;
    marketWindowAdvanced?: boolean | null;
    /** Compatibility with an earlier progress-contract draft. */
    newDatasetVersionCount?: number | null;
  } | null;
  quality?: {
    gatePassed?: boolean | null;
    /** Compatibility with an earlier progress-contract draft. */
    bundleGatePassed?: boolean | null;
    failureCount?: number | null;
    worstTestNetReturn?: number | null;
    worstTestSharpe?: number | null;
    worstTestHitRate?: number | null;
    worstTestRocAuc?: number | null;
    worstTestMaxDrawdown?: number | null;
    /** Compatibility with an earlier progress-contract draft. */
    worstHead?: {
      testReturn?: number | null;
      testSharpe?: number | null;
      hitRate?: number | null;
      auc?: number | null;
      maxDrawdown?: number | null;
    } | null;
    heads?: UnifiedTrainingProgressHead[] | null;
  } | null;
  prequentialShadow?: UnifiedTrainingPrequentialShadow | null;
};
export type UnifiedTrainingProgress = {
  generatedAt?: string | null;
  order?: string | null;
  policy?: {
    defaultLimit?: number | null;
    maxLimit?: number | null;
    cumulativeScope?: string | null;
    walkForwardEvaluationUnit?: string | null;
    headSampleUnit?: string | null;
    overlappingTestWindowsMayRepeatSamples?: boolean | null;
    cumulativeHeadSamplesAreIndependentEvidence?: boolean | null;
    distinctDatasetVersionUnit?: string | null;
    distinctDatasetVersionsAreIndependentSamples?: boolean | null;
    prequentialShadowUsesOnlyMaturedPredictions?: boolean | null;
    prequentialShadowLabelContract?: string | null;
    prequentialShadowMatchesTrainingFirstPassageContract?: boolean | null;
    prequentialShadowCanApprove?: boolean | null;
  } | null;
  summary?: {
    totalBundles?: number | null;
    completeBundles?: number | null;
    partialBundles?: number | null;
    returnedBundles?: number | null;
    cumulative?: {
      walkForwardEvaluations?: number | null;
      validationHeadSamples?: number | null;
      holdoutHeadSamples?: number | null;
      stressScenarios?: number | null;
      distinctDatasetVersions?: number | null;
      maturedShadowPredictions?: number | null;
    } | null;
  } | null;
  points?: UnifiedTrainingProgressPoint[] | null;
  /** Compatibility if prequential shadow is returned at the top level. */
  prequentialShadow?: UnifiedTrainingPrequentialShadow | null;
};
export type FeedbackModel = {
  modelVersion: string;
  modelType: string;
  labeledPredictions: number;
  activePredictions: number;
  noTradePredictions: number;
  coverage: number;
  hitRate: number;
  activeHitRate: number;
  averageConfidence: number;
  netDirectionalReturn: number;
  lastLabeledAt?: string | null;
};
export type ModelFeedback = {
  generatedAt: string;
  overall: Omit<FeedbackModel, 'modelVersion' | 'modelType' | 'lastLabeledAt'>;
  models: FeedbackModel[];
  autoApprovalAllowed: false;
};
export type ExecutionStatus = {
  recentOrders: Array<{
    orderId: string;
    signalId: string;
    symbol: string;
    direction: string;
    lot: number;
    entryPrice: number;
    stopLoss: number;
    takeProfit: number;
    status: string;
    source: string;
    blockReasons: string[];
    createdAt?: string | null;
  }>;
  openPositions: Array<{
    positionId: string;
    signalId: string;
    symbol: string;
    direction: string;
    lot: number;
    entryPrice: number;
    stopLoss: number;
    initialStopLoss?: number | null;
    brokerStopLoss?: number | null;
    takeProfit: number;
    pnl: number;
    currentR?: number | null;
    maxFavorableR?: number | null;
    maxAdverseR?: number | null;
    givebackR?: number | null;
    lastExitRecommendation?: string | null;
    lastMomentumThesisExitShadow?: {
      contractVersion?: string;
      action?: 'hold' | 'tighten' | 'close';
      health?: 'unavailable' | 'healthy' | 'softening' | 'failing';
      adverseWitnesses?: string[];
      healthyWitnesses?: string[];
      independentAdverseGroups?: string[];
      netProfitFloorR?: number | null;
      suggestedStopR?: number | null;
      evidenceAvailable?: boolean;
      reasons?: string[];
      researchOnly?: boolean;
      executionAuthority?: boolean;
    } | null;
    lastMomentumThesisExitShadowAt?: string | null;
    lastBrokerMarkAt?: string | null;
    source: string;
    openedAt?: string | null;
  }>;
  recentTrades?: Array<{
    tradeId: string;
    signalId?: string;
    symbol: string;
    strategy?: string;
    direction?: string;
    lot?: number | null;
    entryPrice?: number | null;
    exitPrice?: number | null;
    pnl?: number | null;
    pnlPercent?: number | null;
    rMultiple?: number | null;
    maxFavorableR?: number | null;
    maxAdverseR?: number | null;
    peakToExitGivebackR?: number | null;
    result?: string;
    reason?: string;
    source: string;
    openedAt?: string | null;
    closedAt?: string | null;
  }>;
};

export type TradeViewerLive = {
  contractVersion: 'trade-viewer-live-v1';
  generatedAt: string;
  refreshAfterMilliseconds: number;
  readOnly: true;
  bounded: true;
  openPositions: ExecutionStatus['openPositions'];
  recentTrades: NonNullable<ExecutionStatus['recentTrades']>;
  charts: Array<{
    symbol: string;
    timeframe: 'M1';
    candleLimit: number;
    candles: Array<{
      timestamp: string;
      open: number;
      high: number;
      low: number;
      close: number;
      tickVolume: number;
    }>;
    tick: null | { eventTime: string; bid: number; ask: number; last: number };
  }>;
};

export type DecisionLearningReport = {
  schemaVersion?: string;
  generatedAt?: string;
  sourceScope?: string;
  tradeCounts?: { total?: number; demo?: number; paper?: number };
  decisionFeedback?: Record<string, unknown>;
  learningScorecards?: Record<string, unknown>;
  exitLearning?: Record<string, unknown>;
  replayEvidence?: Record<string, unknown>;
  profitProtection?: Record<string, unknown>;
};
export type LiveAgent = {
  id: string;
  label: string;
  role: string;
  description: string;
  inputs: string[];
  outputs: string[];
  status: string;
  phase: string;
  detail: string;
  error?: string | null;
  progress?: number | null;
  runId?: string | null;
  symbols?: string[];
  metrics?: Record<string, string | number | boolean>;
  startedAt?: string | null;
  finishedAt?: string | null;
  lastHeartbeatAt?: string | null;
  updatedAt?: string;
  heartbeatState?: 'offline' | 'alive' | 'stale';
  heartbeatAlive?: boolean;
  activationState?: 'enabled' | 'disabled_by_config' | 'superseded';
  activityState?: 'idle' | 'running' | 'waiting' | 'blocked' | 'error' | 'inactive';
  enabled?: boolean;
  supersededBy?: string | null;
};
export type LiveAgentSummary = {
  total: number;
  heartbeatAlive: number;
  enabled: number;
  running: number;
  waiting: number;
  blocked: number;
  superseded: number;
  disabledByConfig: number;
  stale: number;
  offline: number;
  errors: number;
  /** @deprecated Use heartbeatAlive. */
  online?: number;
  counts: Record<string, number>;
};
export type LiveAgents = { generatedAt: string; agents: LiveAgent[]; summary: LiveAgentSummary };
export type FastScalpStatus = {
  strategy: string;
  timeframe: string;
  openingSeconds: number;
  latest: ModelVersion | null;
  selectedDemoCandidate?: ModelVersion | null;
  demoExploration?: { enabled: boolean; rate: number; qualifiedForLive: false; policy: Record<string, number> };
  versions: ModelVersion[];
  trainingRuns: TrainingRun[];
};
export type UnifiedInferenceMode =
  | 'approved_shadow'
  | 'candidate_shadow'
  | 'candidate_paper'
  | 'candidate_demo'
  | 'waiting';
export type UnifiedHybridPolicySummary = {
  policyVersion?: string | null;
  algorithm?: 'ppo' | 'dqn' | 'unknown' | string;
  status?: string;
  createdAt?: string | null;
  symbol?: string | null;
  timeframe?: string | null;
  stateVersion?: string | null;
  featureCount?: number;
  featureSetHash?: string | null;
  qualityGatePassed?: boolean;
  contractMatched?: boolean;
  compatible?: boolean;
  compatibilityReasons?: string[];
};
export type UnifiedHybridPolicyStatus = {
  schemaVersion?: string;
  architecture?: string;
  singleCoordinator?: boolean;
  coordinator?: string;
  executionStrategy?: string;
  independentRlExecutor?: boolean;
  rlRole?: string;
  influenceStage?: 'shadow' | 'bootstrap_blend' | 'progressive_blend' | string;
  advisoryOnly?: boolean;
  executionAuthority?: boolean;
  demoOnly?: boolean;
  progressiveDemoInfluence?: {
    enabledWhenCompatible?: boolean;
    initialWeight?: number;
    maximumEffectiveWeight?: number;
    liveAllowed?: boolean;
  };
  expectedStateVersion?: string;
  expectedFeatureCount?: number;
  expectedFeatureSetHash?: string;
  latestPolicy?: UnifiedHybridPolicySummary | null;
  compatiblePolicy?: UnifiedHybridPolicySummary | null;
};
export type UnifiedRlPolicyEvidence = {
  policyVersion?: string | null;
  algorithm?: string;
  status?: string;
  action?: string | null;
  alignment?: string;
  compatibility?: string;
  qualityGatePassed?: boolean;
  contractMatched?: boolean;
  influenceStage?: string;
  requestedWeight?: number;
  effectiveWeight?: number;
  maximumWeight?: number;
  maximumEffectiveWeight?: number;
  advisoryOnly?: boolean;
  executionAuthority?: boolean;
  probabilities?: {
    hold?: number | null;
    target_long?: number | null;
    target_short?: number | null;
    target_flat?: number | null;
    reduce_half?: number | null;
  } | null;
  shadowFeedback?: {
    samples?: number | null;
    meanPolicyReward?: number | null;
    cumulativePolicyReward?: number | null;
    meanAdvantage?: number | null;
    positiveAdvantageRate?: number | null;
    maxDrawdown?: number | null;
    latestAvailableAt?: string | null;
  } | null;
  reasons?: string[];
};
export type ExpertBlendProbability = {
  buy?: number | null;
  flat?: number | null;
  sell?: number | null;
};
export type ExpertBlendDecisionSnapshot = {
  probabilities?: ExpertBlendProbability | null;
  action?: string | null;
  edgeR?: number | null;
};
export type ExpertBlendAudit = {
  contractVersion?: string;
  timestamp?: string | null;
  demoOnly?: boolean;
  singleCoordinator?: boolean;
  executionAuthority?: boolean;
  applied?: boolean;
  baseline?: ExpertBlendDecisionSnapshot | null;
  final?: ExpertBlendDecisionSnapshot | null;
  totalWeight?: number | null;
  effectiveExternalWeight?: number | null;
  disagreement?: number | null;
  changedAction?: boolean;
  abstain?: boolean;
  perHorizon?: Array<{
    horizon?: string | null;
    totalWeight?: number | null;
    experts?: Array<{
      expertId?: string | null;
      modelVersion?: string | null;
      algorithm?: string | null;
      horizon?: string | null;
      rawProbabilities?: ExpertBlendProbability | null;
      routerWeight?: number | null;
      effectiveWeight?: number | null;
      evidence?: {
        status?: string | null;
        maturePredictions?: number | null;
        activePredictions?: number | null;
        independentDays?: number | null;
        activeHitRate?: number | null;
        netDirectionalReturn?: number | null;
        lastEvidenceAt?: string | null;
        reasons?: string[];
      } | null;
      reasons?: string[];
    }>;
  }>;
  sourceModelVersions?: string[];
  reasons?: string[];
};
export type ExpertPnlAssociation = {
  contractVersion?: string;
  availability?: string;
  statusReason?: string;
  causalAttribution?: boolean;
  interpretation?: string;
  source?: string;
  window?: string;
  closedExperiencesWithContract?: number | null;
  influencedClosedExperiences?: number | null;
  experts?: Array<{
    expertId?: string | null;
    influencedTrades?: number | null;
    realizedPnlSamples?: number | null;
    rewardReturnSamples?: number | null;
    wins?: number | null;
    losses?: number | null;
    breakeven?: number | null;
    averageEffectiveWeight?: number | null;
    weightedRealizedPnl?: number | null;
    weightedRewardReturn?: number | null;
    lastClosedAt?: string | null;
  }>;
};
export type UnifiedMarketAnalytics = {
  generatedAt?: string | null;
  order?: string | null;
  sampleCount?: number | null;
  executableDecisions?: number | null;
  tradeActions?: number | null;
  blockerCounts?: Array<{ reason?: string; count?: number | null }>;
  fastProfit?: FastProfitTelemetry | null;
  expertPortfolio?: ExpertPortfolio | null;
  expertPnlAssociation?: ExpertPnlAssociation | null;
  decisions?: Array<{
    symbol?: string;
    timestamp?: string;
    action?: string;
    executionEligible?: boolean;
    executionStatus?: string | null;
    confidence?: number | null;
    edgeR?: number | null;
    directionalMass?: number | null;
    conditionalConfidence?: number | null;
    executionCostR?: number | null;
    heads?: Array<{
      horizonMinutes?: number | null;
      prediction?: number | null;
      confidence?: number | null;
      pUp?: number | null;
      pFlat?: number | null;
      pDown?: number | null;
      status?: string | null;
    }>;
    rl?: {
      policyVersion?: string | null;
      status?: string | null;
      action?: string | null;
      alignment?: string | null;
      contractMatched?: boolean;
      qualityGatePassed?: boolean;
      influenceStage?: string | null;
      requestedWeight?: number | null;
      effectiveWeight?: number | null;
      maximumWeight?: number | null;
      probabilities?: {
        hold?: number | null;
        targetLong?: number | null;
        targetShort?: number | null;
        targetFlat?: number | null;
        reduceHalf?: number | null;
      } | null;
      shadowFeedback?: {
        samples?: number | null;
        meanPolicyReward?: number | null;
        cumulativePolicyReward?: number | null;
        meanAdvantage?: number | null;
        positiveAdvantageRate?: number | null;
        maxDrawdown?: number | null;
      } | null;
      reasons?: string[];
    } | null;
    expertBlend?: ExpertBlendAudit | null;
    reasons?: string[];
  }>;
};
export type ExpertEvidenceMetrics = {
  maturePredictions?: number | null;
  activePredictions?: number | null;
  independentDecisions?: number | null;
  independentDays?: number | null;
  activeHitRate?: number | null;
  netDirectionalReturn?: number | null;
  averageDirectionalReturn?: number | null;
  brierScore?: number | null;
  lastEvidenceAt?: string | null;
};
export type ExpertWindowEvidence = ExpertEvidenceMetrics & {
  eligible?: boolean;
  score?: number | null;
  reasons?: string[];
};
export type SpecialistResearchEvidenceRow = {
  symbol?: string | null;
  status?: string;
  modelType?: string | null;
  architecture?: string | null;
  blockers?: string[];
  samples?: number | null;
  sourceWindowCount?: number | null;
  validationNetReturnDifference?: number | null;
  lockedOosNetReturnDifference?: number | null;
  pairedBlockBootstrap90CiLower?: number | null;
  lockedOosCandidateNetReturn?: number | null;
  lockedOosBaselineNetReturn?: number | null;
  lockedOosCandidateActivePredictions?: number | null;
  lockedOosCandidateDirectionalHitRate?: number | null;
  lockedOosSamples?: number | null;
  lockedOosMedianPathMae?: number | null;
  bootstrapMedianPathMae?: number | null;
  incrementalMedianMaeVsBootstrap?: number | null;
  lockedOosCrps?: number | null;
  bootstrapCrps?: number | null;
  incrementalCrpsVsBootstrap?: number | null;
  lockedOos80IntervalCoverage?: number | null;
  incrementalValueProven?: boolean;
  trainablePatchProjection?: boolean;
  trainableSelfAttention?: boolean;
  lockedOosCandidateProfitFactor?: number | null;
  lockedOosStressNetReturnDifference?: number | null;
  interpretability?: {
    contractVersion?: string;
    causalExplanationOnly?: boolean;
    promotionAuthority?: boolean;
    namedPatterns?: Record<string, number>;
    timeBlockImportance?: Array<number | null>;
    mostAttendedTimeBlock?: number | null;
  } | null;
  latestStateAt?: string | null;
};
export type SpecialistResearchEvidence = {
  contractVersion?: string;
  source?: string;
  generatedAt?: string | null;
  executionAllowed?: boolean;
  rows?: SpecialistResearchEvidenceRow[];
};
export type FoundationHistoricalEvaluation = {
  contractVersion?: string;
  source?: string;
  generatedAt?: string | null;
  updatedAt?: string | null;
  status?: string;
  detail?: string | null;
  providerKey?: string | null;
  provider?: string | null;
  modelId?: string | null;
  modelVersion?: string | null;
  modelFamily?: string | null;
  metrics?: {
    samples?: number | null;
    activePredictions?: number | null;
    independentDays?: number | null;
    periodStart?: string | null;
    periodEnd?: string | null;
    activeHitRate?: number | null;
    netDirectionalReturnAfterCost?: number | null;
    averageDirectionalReturnAfterCost?: number | null;
    brierScore?: number | null;
    medianForecastMae?: number | null;
    zeroReturnBaselineMae?: number | null;
    maeImprovementVsZeroReturn?: number | null;
    intervalCoverage?: number | null;
  } | null;
  evidenceUse?: string;
  evidenceAvailable?: boolean;
  executionAllowed?: boolean;
  promotionEvidence?: boolean;
};
export type ExpertCapability = {
  id?: string;
  displayName?: string;
  family?: string;
  role?: string;
  status?: 'ready' | 'research' | 'blocked_by_data' | 'blocked_by_dependency' | string;
  statusReason?: string;
  operationalState?: 'active' | 'collecting_feedback' | 'queued_training' | 'quality_rejected' | 'waiting_feedback' | 'blocked_transport' | 'blocked_data' | 'blocked_dependency' | 'not_integrated' | string;
  authorityState?: 'coordinator' | 'bounded_demo_advisory' | 'feature_provider' | 'monitor' | 'shadow_only' | 'none' | string;
  evidenceState?: 'none' | 'historical_only' | 'prequential_insufficient' | 'prequential_negative' | 'eligible' | string;
  dataReadiness?: {
    status?: string;
    reason?: string;
    observations?: number | null;
  } | null;
  dependencyReadiness?: { status?: string; reason?: string } | null;
  executionAllowed?: boolean;
  executionScope?: string;
  currentWeight?: number | null;
  currentWeightBasis?: string;
  coordinatorResidualWeightRange?: { minimum?: number | null; maximum?: number | null } | null;
  currentDemoAdvisoryWeight?: number | null;
  currentDemoAdvisoryWeightBasis?: string;
  evidence?: ExpertEvidenceMetrics & {
    windows?: {
      day?: ExpertWindowEvidence | null;
      week?: ExpertWindowEvidence | null;
      month?: ExpertWindowEvidence | null;
    } | null;
  };
  artifactsObserved?: number | null;
  researchEvidence?: SpecialistResearchEvidence | null;
  historicalEvaluation?: FoundationHistoricalEvaluation | null;
};
export type ExpertRoutingWeight = {
  expertId?: string;
  expertLineageKey?: string | null;
  sourceModelVersions?: string[];
  weight?: number | null;
  demoAdvisoryWeight?: number | null;
  eligible?: boolean;
  demoColdStartEligible?: boolean;
  score?: number | null;
  demoColdStartScore?: number | null;
  reasons?: string[];
  demoColdStartReasons?: string[];
  drift?: {
    status?: string;
    activeHitRateDelta?: number | null;
    averageDirectionalReturnDelta?: number | null;
    scoreMultiplier?: number | null;
  } | null;
  evidence?: ExpertEvidenceMetrics & {
    windows?: {
      day?: ExpertWindowEvidence | null;
      week?: ExpertWindowEvidence | null;
      month?: ExpertWindowEvidence | null;
    } | null;
  };
};
export type ExpertRoutingScope = {
  scopeKey?: string;
  task?: string;
  symbol?: string;
  horizon?: string;
  regime?: string;
  outcomeContract?: string;
  feedbackContractVersion?: string;
  labelContractVersion?: string;
  fillPolicy?: string;
  costModelVersion?: string;
  status?: string;
  statusReason?: string;
  sampleCount?: number | null;
  lastEvidenceAt?: string | null;
  compatibility?: Record<string, unknown> | null;
  demoAdvisory?: {
    configured?: boolean;
    executionAuthority?: boolean;
    appliedByThisApi?: boolean;
    totalExternalWeight?: number | null;
    coordinatorResidualWeight?: number | null;
    maximumTotalExternalWeight?: number | null;
  } | null;
  weights?: ExpertRoutingWeight[];
};
export type ExpertRoutingHistoryPoint = {
  asOf?: string | null;
  scopeKey?: string;
  task?: string;
  symbol?: string;
  horizon?: string;
  regime?: string;
  outcomeContract?: string;
  feedbackContractVersion?: string;
  labelContractVersion?: string;
  fillPolicy?: string;
  costModelVersion?: string;
  status?: string;
  expertId?: string;
  expertLineageKey?: string | null;
  sourceModelVersions?: string[];
  qualifiedShadowWeight?: number | null;
  demoAdvisoryWeight?: number | null;
  eligible?: boolean;
  demoColdStartEligible?: boolean;
  score?: number | null;
  maturePredictions?: number | null;
  activePredictions?: number | null;
  independentDays?: number | null;
  activeHitRate?: number | null;
  netDirectionalReturn?: number | null;
  driftMultiplier?: number | null;
  lastEvidenceAt?: string | null;
};
export type ExpertConformalSummary = {
  scopeKey?: string;
  expertId?: string;
  symbol?: string;
  horizon?: string;
  regime?: string;
  targetCoverage?: number | null;
  samples?: number | null;
  lastEvidenceAt?: string | null;
  coverageGuarantee?: string;
  status?: string;
  statusReason?: string;
  calibrationSamples?: number | null;
  evaluationSamples?: number | null;
  empiricalCoverage?: number | null;
  meanSetSize?: number | null;
  abstainRate?: number | null;
  coverageDrift?: number | null;
  driftAlert?: boolean | null;
  adaptiveAlphaFinal?: number | null;
  evaluatedAt?: string | null;
};
export type ExpertPortfolio = {
  contractVersion?: string;
  generatedAt?: string | null;
  shadowOnly?: boolean;
  autoPromotionAllowed?: boolean;
  executionAuthority?: string;
  materialization?: {
    contractVersion?: string;
    generatedAt?: string | null;
    servedAt?: string | null;
    complete?: boolean | null;
    refreshInProgress?: boolean | null;
    statusReason?: string | null;
    rowsLoaded?: number | null;
    rowsAvailableAtBoundary?: number | null;
    hardLimit?: number | null;
    truncated?: boolean | null;
    ageSeconds?: number | null;
    stale?: boolean | null;
    samplingContract?: string | null;
    perScopeLineageLimit?: number | null;
    overlappingDecisionBucketsDeduplicated?: boolean | null;
  } | null;
  runtime?: {
    configuredMode?: string;
    liveTradingEnabled?: boolean | null;
    coordinatorExecutionConfigured?: boolean;
    currentBundleStatusObserved?: boolean;
    currentApprovedBundleAvailable?: boolean | null;
    currentExecutionEligible?: boolean | null;
    currentInferenceMode?: string | null;
    currentBundleBlockReasons?: string[];
    note?: string;
  } | null;
  capabilities?: ExpertCapability[];
  routing?: {
    contractVersion?: string;
    shadowOnly?: boolean;
    executionAllowed?: boolean;
    policy?: Record<string, unknown> | null;
    scopes?: ExpertRoutingScope[];
    history?: {
      availability?: string;
      statusReason?: string;
      pointContract?: string;
      generatedAt?: string | null;
      points?: ExpertRoutingHistoryPoint[];
    } | null;
  } | null;
  conformal?: {
    contractVersion?: string;
    shadowOnly?: boolean;
    executionAllowed?: boolean;
    targetCoverage?: number | null;
    calibrationPolicy?: Record<string, unknown> | null;
    summaries?: ExpertConformalSummary[];
  } | null;
};
export type FastProfitAvailability = {
  available?: boolean;
  reason?: string | null;
  samples?: number | null;
};
export type FastProfitTelemetry = {
  schemaVersion?: string;
  generatedAt?: string | null;
  source?: {
    modelVersion?: string | null;
    bundleId?: string | null;
    modelType?: string | null;
    labelContractVersion?: string | null;
    samples?: number | null;
    activePredictionSamples?: number | null;
    scoreSource?: string | null;
    firstObservedAt?: string | null;
    lastObservedAt?: string | null;
    cohortSelection?: string | null;
  } | null;
  availability?: Record<string, FastProfitAvailability>;
  fastProfitCdf?: Array<{
    bar?: number | null;
    cumulativeTargets?: number | null;
    cumulativeRate?: number | null;
    predictedCumulativeRate?: number | null;
    predictedSamples?: number | null;
  }>;
  cumulativeIncidence?: Array<{
    bar?: number | null;
    targetCount?: number | null;
    stopCount?: number | null;
    targetRate?: number | null;
    stopRate?: number | null;
  }>;
  predictedVsRealizedTime?: Array<{
    timestamp?: string | null;
    symbol?: string | null;
    predictedBars?: number | null;
    realizedBars?: number | null;
  }>;
  thresholdCurve?: Array<{
    threshold?: number | null;
    selected?: number | null;
    coverage?: number | null;
    precision?: number | null;
    lift?: number | null;
  }>;
  calibration?: Array<{
    binStart?: number | null;
    binEnd?: number | null;
    samples?: number | null;
    meanPredicted?: number | null;
    observedTargetRate?: number | null;
  }>;
  sessionMonthHeatmap?: Array<{
    month?: string | null;
    session?: string | null;
    samples?: number | null;
    targets?: number | null;
    targetRate?: number | null;
  }>;
  excursionVelocity?: Array<{
    timestamp?: string | null;
    symbol?: string | null;
    maxFavorableR?: number | null;
    maxAdverseR?: number | null;
    barsTo1R?: number | null;
    profitVelocityRPerBar?: number | null;
    predictedMfeR?: number | null;
    predictedMaeR?: number | null;
  }>;
  stability?: Array<{
    runId?: string | null;
    modelType?: string | null;
    family?: string | null;
    finishedAt?: string | null;
    axis?: 'seed' | 'fold' | string | null;
    member?: string | null;
    netReturn?: number | null;
    sharpe?: number | null;
    balancedAccuracy?: number | null;
    activeTrades?: number | null;
  }>;
};
export type UnifiedMarketStatus = {
  architecture?: string;
  hybridPolicy?: UnifiedHybridPolicyStatus;
  bundleId?: string | null;
  inferenceMode?: UnifiedInferenceMode;
  executionEligible?: boolean;
  stateVersion?: string;
  labelContract?: { version?: string; stopAtrMultiplier?: number; minimumRiskReward?: number; targetAtrMultiplier?: number };
  state?: string[];
  horizons?: number[];
  minimumRiskReward?: number;
  executionEnabled?: boolean;
  shadowOnly?: boolean;
  paperEvaluationEnabled?: boolean;
  paperUsesTrainedHeads?: boolean;
  candidatePaperEnabled?: boolean;
  candidateDemoDirectEnabled?: boolean;
  candidateDemoExecutionConfigured?: boolean;
  candidatePaperSafety?: {
    executionEligible?: boolean;
    directExecution?: boolean;
    userFacingSignalOnly?: boolean;
    paperRequired?: boolean;
    riskGuardAllowed?: boolean;
    mt5OrderAllowed?: boolean;
    demoOnly?: boolean;
    actualDemoAccountVerification?: string;
  };
  candidateShadowBundle?: {
    bundleId?: string;
    architecture?: string;
    status?: string;
    stage?: string;
    executionEligible?: false;
    allowedUse?: string;
    heads?: ModelVersion[];
  } | null;
  legacyExecutionLocked?: boolean;
  bundleReady?: boolean;
  bundleBlockReasons?: string[];
  neuralChallenger?: {
    label?: string;
    bundleId?: string;
    algorithm?: string;
    algorithms?: string[];
    architecture?: string;
    status?: string;
    stage?: string;
    researchOnly?: boolean;
    executionEligible?: false;
    allowedUse?: string;
    heads?: ModelVersion[];
  } | null;
  heads?: Array<{
    modelType?: string;
    horizonMinutes?: number;
    latest?: ModelVersion | null;
    approved?: ModelVersion | null;
    latestTrainingRun?: TrainingRun | null;
  }>;
  recentDecisions?: Array<{
    symbol?: string;
    timestamp?: string;
    decision?: string;
    action?: string;
    shadowDecision?: string | null;
    confidence?: number;
    calibratedConfidence?: number;
    uncertainty?: number;
    ensembleDisagreement?: number;
    edgeR?: number;
    expectedReturn?: number;
    regimeProbabilities?: Record<string, number>;
    costBreakdown?: Record<string, number>;
    riskDecision?: Record<string, unknown>;
    riskPolicyVersion?: string;
    executionStage?: UnifiedInferenceMode | null;
    heads?: Array<{
      horizonMinutes?: number;
      modelVersion?: string | null;
      prediction?: -1 | 0 | 1 | null;
      confidence?: number;
      pUp?: number;
      pDown?: number;
      pFlat?: number;
      status?: string;
      detail?: string;
    }>;
    newsBlackout?: boolean;
    newsQuality?: string;
    newsScore?: number;
    newsConflict?: boolean;
    calendarQuality?: string;
    rlPolicyEvidence?: UnifiedRlPolicyEvidence;
    reasons?: string[];
    paper?: string | null;
    demoExecution?: string | null;
  }>;
};

const base = (): string => {
  // A remote browser's 127.0.0.1 is the phone/laptop itself, not the VPS.
  // Browser reads therefore stay on the dashboard origin and pass through the
  // tightly allowlisted GET bridge. Server Components keep the direct private
  // connection and never make the API port public.
  if (typeof window !== 'undefined') return '/api/read';
  return (process.env.API_URL ?? process.env.NEXT_PUBLIC_API_URL ?? 'http://127.0.0.1:4000').replace(/\/$/, '');
};

type ApiGetOptions = { timeoutMs?: number; coalesceMs?: number };
type CachedResponse = { expiresAt: number; value: unknown };

// The overview and its live widgets can request the same status at nearly the
// same moment. Coalescing those reads and capping concurrency prevents a page
// refresh from creating a thundering herd against Mongo-backed endpoints.
const maximumConcurrentReads = 4;
let activeReads = 0;
const readQueue: Array<() => void> = [];
const inFlightReads = new Map<string, Promise<unknown | null>>();
const recentResponses = new Map<string, CachedResponse>();

async function acquireReadSlot(): Promise<void> {
  if (activeReads < maximumConcurrentReads) {
    activeReads += 1;
    return;
  }
  await new Promise<void>((resolve) => readQueue.push(resolve));
  activeReads += 1;
}

function releaseReadSlot(): void {
  activeReads = Math.max(0, activeReads - 1);
  readQueue.shift()?.();
}

export async function apiGet<T>(path: string, options: ApiGetOptions = {}): Promise<T | null> {
  const timeoutMs = Math.max(1_000, Math.min(30_000, options.timeoutMs ?? 8_000));
  const coalesceMs = Math.max(0, Math.min(30_000, options.coalesceMs ?? 2_000));
  const key = `${base()}/v1${path}`;
  const cached = recentResponses.get(key);
  if (cached && cached.expiresAt > Date.now()) return cached.value as T | null;
  const existing = inFlightReads.get(key);
  if (existing) return existing as Promise<T | null>;

  const request = (async (): Promise<T | null> => {
    await acquireReadSlot();
    try {
      const response = await fetch(key, {
        cache: 'no-store',
        signal: AbortSignal.timeout(timeoutMs)
      });
      if (!response.ok) return null;
      const payload = await response.json() as { success?: boolean; data?: T };
      const value = payload.success === false ? null : payload.data ?? null;
      if (value !== null && coalesceMs > 0) {
        recentResponses.set(key, { expiresAt: Date.now() + coalesceMs, value });
      }
      return value;
    } catch {
      return null;
    } finally {
      releaseReadSlot();
      inFlightReads.delete(key);
    }
  })();
  inFlightReads.set(key, request);
  return request;
}

export const getSystemStatus = (): Promise<SystemStatus | null> => apiGet('/system/status');
export const getModelStatus = (): Promise<ModelStatus | null> => apiGet('/models/status');
export const getModelRecent = (): Promise<ModelRecent | null> => apiGet('/models/recent?compact=true&limit=12', { coalesceMs: 10_000 });
export const getModelFeedback = (): Promise<ModelFeedback | null> => apiGet('/models/feedback?compact=true', { coalesceMs: 10_000 });
export const getExecutionStatus = (): Promise<ExecutionStatus | null> => apiGet('/execution/status');
export const getTradeViewerLive = (): Promise<TradeViewerLive | null> =>
  apiGet('/execution/viewer?candles=240', { timeoutMs: 8_000 });
export const getOverview = (): Promise<Record<string, any> | null> => apiGet('/reports/overview');
export const getDecisionLearning = (): Promise<DecisionLearningReport | null> =>
  apiGet('/reports/decision-learning', { timeoutMs: 20_000, coalesceMs: 20_000 });
export const getSignals = (): Promise<Record<string, any> | null> => apiGet('/reports/signals?limit=20');
export const getRisk = (): Promise<RiskStatus | null> => apiGet('/reports/risk?compact=true', { coalesceMs: 5_000 });
export const getPaper = (): Promise<Record<string, any> | null> => apiGet('/reports/paper');
export const getNews = (): Promise<Record<string, any> | null> => apiGet('/reports/news?limit=12');
export const getNewsClusters = (): Promise<Record<string, any> | null> => apiGet('/reports/news-clusters?limit=12');
export const getEconomicEvents = (): Promise<Record<string, any> | null> => apiGet('/reports/economic-events?limit=20');
export const getLanguageLearningProgress = (): Promise<Record<string, any> | null> => apiGet('/reports/language-learning?limit=24');
export const getResearchStatus = (): Promise<ResearchStatus | null> => apiGet('/research/status?compact=true', { coalesceMs: 10_000 });
export const getHealth = (): Promise<Record<string, any> | null> => apiGet('/health', { timeoutMs: 4_000, coalesceMs: 3_000 });
export const getLiveAgents = (): Promise<LiveAgents | null> => apiGet('/agents/status');
export const getFastScalpStatus = (): Promise<FastScalpStatus | null> => apiGet('/models/fast-scalp/status');
export const getUnifiedMarketStatus = (): Promise<UnifiedMarketStatus | null> => apiGet('/models/unified-market/status?compact=true', { coalesceMs: 5_000 });
export const getUnifiedMarketAnalytics = (limit = 60): Promise<UnifiedMarketAnalytics | null> => {
  const bounded = Number.isFinite(limit) ? Math.max(12, Math.min(240, Math.trunc(limit))) : 60;
  return apiGet(`/models/unified-market/analytics?limit=${bounded}`);
};
export const getUnifiedTrainingProgress = (limit = 12): Promise<UnifiedTrainingProgress | null> => {
  const bounded = Number.isFinite(limit) ? Math.max(1, Math.min(60, Math.trunc(limit))) : 12;
  return apiGet(`/models/unified-market/progress?limit=${bounded}`);
};
