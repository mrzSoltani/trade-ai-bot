import { BadRequestException, ConflictException, ForbiddenException, Injectable, NotFoundException, OnModuleDestroy, OnModuleInit } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { InjectModel } from '@nestjs/mongoose';
import { randomUUID } from 'node:crypto';
import type { Model } from 'mongoose';
import {
  isRiskIncreasing,
  normalizeRuntimeSettingValue,
  runtimeSettingByKey,
  runtimeSettingDefaults,
  runtimeSettingDefinitions,
  type RuntimeSettingDefinition
} from './runtime-settings.registry';

type RecordDocument = Record<string, any>;
type EffectiveSetting = {
  key: string;
  env: string;
  labelFa: string;
  descriptionFa: string;
  group: string;
  kind: string;
  unit: string;
  min?: number;
  max?: number;
  step?: number;
  demoOnly: boolean;
  value: boolean | number;
  envValue: boolean | number;
  source: 'runtime' | 'environment';
  targets: string[];
};

export type RuntimeSettingsSnapshot = {
  generatedAt: string;
  revision: number;
  configuredMode: string;
  liveTradingEnabled: boolean;
  settings: EffectiveSetting[];
  application: {
    api: { status: 'applied'; revision: number };
    tradingEngine: { status: 'applied' | 'pending' | 'error'; revision: number | null; updatedAt: string | null; error: string | null };
    workers: { status: 'applied' | 'pending' | 'error'; revision: number | null; updatedAt: string | null; error: string | null };
  };
};

const OVERRIDE_PREFIX = 'runtime_setting:';
const INTENT_PREFIX = 'settings_intent:';
const ACTION_PREFIX = 'control_action:';
const REVISION_KEY = 'runtime_settings_revision';
const allowedActions = ['standard_training', 'news_language_training', 'fast_scalp_training', 'rl_training', 'feedback_label', 'demo_session_reset'] as const;
export type ControlAction = typeof allowedActions[number];

const explicitTrue = (value: unknown): boolean =>
  String(value ?? '').trim().toLowerCase() === 'true';

function boundedActionResult(result: Record<string, unknown> | undefined): Record<string, unknown> | undefined {
  if (!result) return undefined;
  try {
    const serialized = JSON.stringify(result);
    if (serialized.length > 12_000) {
      return { truncated: true, originalBytes: Buffer.byteLength(serialized, 'utf8') };
    }
    return JSON.parse(serialized) as Record<string, unknown>;
  } catch {
    return { serializationError: 'CONTROL_ACTION_RESULT_NOT_SERIALIZABLE' };
  }
}

@Injectable()
export class RuntimeSettingsService implements OnModuleInit, OnModuleDestroy {
  private cache: RuntimeSettingsSnapshot | null = null;
  private cacheUntil = 0;
  private syncTimer: NodeJS.Timeout | undefined;
  private engineStatus: RuntimeSettingsSnapshot['application']['tradingEngine'] = { status: 'pending', revision: null, updatedAt: null, error: null };
  private workerStatus: RuntimeSettingsSnapshot['application']['workers'] = { status: 'pending', revision: null, updatedAt: null, error: null };

  constructor(
    @InjectModel('SystemSetting') private readonly settings: Model<RecordDocument>,
    @InjectModel('SystemLog') private readonly logs: Model<RecordDocument>,
    private readonly config: ConfigService
  ) {}

  onModuleInit(): void {
    setTimeout(() => void this.syncTradingEngine(), 3_000).unref?.();
    this.syncTimer = setInterval(() => void this.syncTradingEngine(), 30_000);
    this.syncTimer.unref?.();
  }

  onModuleDestroy(): void {
    if (this.syncTimer) clearInterval(this.syncTimer);
  }

  private envValue(definition: RuntimeSettingDefinition): boolean | number {
    const raw = this.config.get<unknown>(definition.env);
    try {
      return normalizeRuntimeSettingValue(definition, raw ?? runtimeSettingDefaults[definition.key]);
    } catch {
      return runtimeSettingDefaults[definition.key];
    }
  }

  private invalidate(): void {
    this.cache = null;
    this.cacheUntil = 0;
  }

  private async advanceRevision(expectedRevision: number): Promise<number> {
    const updated = await this.settings.findOneAndUpdate(
      { key: REVISION_KEY, value: expectedRevision },
      { $inc: { value: 1 } },
      { new: true }
    ).lean() as RecordDocument | null;
    if (updated) return Number(updated.value);
    if (expectedRevision === 0) {
      try {
        await this.settings.create({ key: REVISION_KEY, value: 1 });
        return 1;
      } catch (error) {
        if ((error as { code?: number } | null)?.code !== 11_000) throw error;
      }
    }
    throw new ConflictException('SETTINGS_CHANGED_REVIEW_AGAIN');
  }

  async snapshot(force = false): Promise<RuntimeSettingsSnapshot> {
    if (!force && this.cache && Date.now() < this.cacheUntil) return this.cache;
    const keys = runtimeSettingDefinitions.map((definition) => `${OVERRIDE_PREFIX}${definition.key}`);
    const [overrides, revisionRecord] = await Promise.all([
      this.settings.find({ key: { $in: keys } }).lean() as Promise<RecordDocument[]>,
      this.settings.findOne({ key: REVISION_KEY }).lean() as Promise<RecordDocument | null>
    ]);
    const byKey = new Map(overrides.map((record) => [String(record.key).slice(OVERRIDE_PREFIX.length), record.value]));
    const revision = Number.isFinite(Number(revisionRecord?.value)) ? Number(revisionRecord?.value) : 0;
    const effective = runtimeSettingDefinitions.map((definition): EffectiveSetting => {
      const envValue = this.envValue(definition);
      const override = byKey.get(definition.key) as RecordDocument | undefined;
      let value = envValue;
      let source: EffectiveSetting['source'] = 'environment';
      if (override && Object.prototype.hasOwnProperty.call(override, 'value')) {
        try {
          value = normalizeRuntimeSettingValue(definition, override.value);
          source = 'runtime';
        } catch {
          value = envValue;
        }
      }
      return {
        key: definition.key,
        env: definition.env,
        labelFa: definition.labelFa,
        descriptionFa: definition.descriptionFa,
        group: definition.group,
        kind: definition.kind,
        unit: definition.unit,
        min: definition.min,
        max: definition.max,
        step: definition.step,
        demoOnly: definition.demoOnly === true,
        value,
        envValue,
        source,
        targets: definition.targets
      };
    });
    this.cache = {
      generatedAt: new Date().toISOString(),
      revision,
      configuredMode: this.config.get<string>('TRADING_MODE', 'demo'),
      liveTradingEnabled: this.config.get<boolean>('LIVE_TRADING_ENABLED', false),
      settings: effective,
      application: { api: { status: 'applied', revision }, tradingEngine: { ...this.engineStatus }, workers: { ...this.workerStatus } }
    };
    this.cacheUntil = Date.now() + 5_000;
    return this.cache;
  }

  async values(): Promise<Record<string, boolean | number>> {
    const snapshot = await this.snapshot();
    return Object.fromEntries(snapshot.settings.map((setting) => [setting.key, setting.value]));
  }

  async createIntent(input: { key: string; proposedValue: unknown; actor: string; channel: string; reason?: string }): Promise<Record<string, unknown>> {
    const definition = runtimeSettingByKey.get(input.key);
    if (!definition) throw new BadRequestException('SETTING_NOT_EDITABLE');
    if (definition.demoOnly && (this.config.get<string>('TRADING_MODE', 'demo') !== 'demo' || this.config.get<boolean>('LIVE_TRADING_ENABLED', false))) {
      throw new ForbiddenException('DEMO_SETTING_REQUIRES_DEMO_MODE_AND_LIVE_DISABLED');
    }
    let proposed: boolean | number;
    try { proposed = normalizeRuntimeSettingValue(definition, input.proposedValue); }
    catch (error) { throw new BadRequestException(error instanceof Error ? error.message : 'INVALID_SETTING_VALUE'); }
    const snapshot = await this.snapshot(true);
    const current = snapshot.settings.find((setting) => setting.key === input.key);
    if (!current) throw new NotFoundException('SETTING_NOT_FOUND');
    if (current.value === proposed) throw new ConflictException('SETTING_VALUE_UNCHANGED');

    const id = randomUUID();
    const expiresAt = new Date(Date.now() + 2 * 60_000);
    const value = {
      id,
      key: input.key,
      proposedValue: proposed,
      currentValue: current.value,
      expectedRevision: snapshot.revision,
      actor: input.actor.slice(0, 120),
      channel: input.channel.slice(0, 32),
      reason: input.reason?.slice(0, 300) ?? '',
      riskIncreasing: isRiskIncreasing(definition, current.value, proposed),
      status: 'pending',
      expiresAt: expiresAt.toISOString()
    };
    await this.settings.create({ key: `${INTENT_PREFIX}${id}`, value });
    return {
      intentId: id,
      expiresAt: expiresAt.toISOString(),
      setting: { key: definition.key, labelFa: definition.labelFa, unit: definition.unit, min: definition.min, max: definition.max },
      currentValue: current.value,
      proposedValue: proposed,
      expectedRevision: snapshot.revision,
      riskIncreasing: value.riskIncreasing,
      confirmationRequired: true
    };
  }

  async confirmIntent(id: string): Promise<Record<string, unknown>> {
    const record = await this.settings.findOne({ key: `${INTENT_PREFIX}${id}` }).lean() as RecordDocument | null;
    const intent = record?.value as RecordDocument | undefined;
    if (!intent) throw new NotFoundException('SETTING_INTENT_NOT_FOUND');
    if (intent.status !== 'pending') throw new ConflictException('SETTING_INTENT_ALREADY_USED');
    if (new Date(String(intent.expiresAt)).getTime() <= Date.now()) {
      await this.settings.updateOne({ key: `${INTENT_PREFIX}${id}`, 'value.status': 'pending' }, { $set: { 'value.status': 'expired' } });
      throw new ConflictException('SETTING_INTENT_EXPIRED');
    }
    const currentSnapshot = await this.snapshot(true);
    if (currentSnapshot.revision !== Number(intent.expectedRevision)) throw new ConflictException('SETTINGS_CHANGED_REVIEW_AGAIN');
    const definition = runtimeSettingByKey.get(String(intent.key));
    if (!definition) throw new BadRequestException('SETTING_NOT_EDITABLE');
    if (definition.demoOnly && (this.config.get<string>('TRADING_MODE', 'demo') !== 'demo' || this.config.get<boolean>('LIVE_TRADING_ENABLED', false))) {
      throw new ForbiddenException('DEMO_SETTING_REQUIRES_DEMO_MODE_AND_LIVE_DISABLED');
    }
    const claimed = await this.settings.findOneAndUpdate(
      { key: `${INTENT_PREFIX}${id}`, 'value.status': 'pending' },
      { $set: { 'value.status': 'applying' } },
      { new: true }
    ).lean() as RecordDocument | null;
    if (!claimed) throw new ConflictException('SETTING_INTENT_ALREADY_USED');

    try {
      // Compare-and-swap prevents two confirmations previewed against the
      // same revision from silently overwriting one another.
      const revision = await this.advanceRevision(Number(intent.expectedRevision));
      await this.settings.updateOne(
        { key: `${OVERRIDE_PREFIX}${definition.key}` },
        { $set: { value: { value: intent.proposedValue, revision, updatedBy: intent.actor, channel: intent.channel, reason: intent.reason } } },
        { upsert: true }
      );
      await this.logs.create({
        level: 'info',
        service: 'runtime-settings',
        message: 'RUNTIME_SETTING_CHANGED',
        context: { intentId: id, key: definition.key, previousValue: intent.currentValue, newValue: intent.proposedValue, revision, actor: intent.actor, channel: intent.channel, reason: intent.reason, riskIncreasing: intent.riskIncreasing },
        timestamp: new Date()
      });
      await this.settings.updateOne({ key: `${INTENT_PREFIX}${id}` }, { $set: { 'value.status': 'confirmed', 'value.confirmedAt': new Date().toISOString(), 'value.appliedRevision': revision } });
      this.workerStatus = { status: 'pending', revision: this.workerStatus.revision, updatedAt: new Date().toISOString(), error: null };
      this.invalidate();
      const snapshot = await this.snapshot(true);
      await this.syncTradingEngine(snapshot);
      return { applied: true, revision, setting: snapshot.settings.find((setting) => setting.key === definition.key), application: this.engineStatus };
    } catch (error) {
      await this.settings.updateOne({ key: `${INTENT_PREFIX}${id}` }, { $set: { 'value.status': 'failed', 'value.error': error instanceof Error ? error.message.slice(0, 200) : 'UNKNOWN_ERROR' } });
      throw error;
    }
  }

  async cancelIntent(id: string): Promise<Record<string, unknown>> {
    const result = await this.settings.updateOne({ key: `${INTENT_PREFIX}${id}`, 'value.status': 'pending' }, { $set: { 'value.status': 'cancelled', 'value.cancelledAt': new Date().toISOString() } });
    return { cancelled: result.modifiedCount === 1 };
  }

  async audit(limit = 30): Promise<Record<string, unknown>> {
    const records = await this.logs.find({ service: 'runtime-settings', message: 'RUNTIME_SETTING_CHANGED' }).sort({ timestamp: -1 }).limit(limit).lean() as RecordDocument[];
    return { items: records.map((record) => ({ id: String(record._id), timestamp: record.timestamp, ...(record.context ?? {}) })) };
  }

  async requestAction(input: { action: string; actor: string; channel: string; reason?: string }): Promise<Record<string, unknown>> {
    if (!allowedActions.includes(input.action as ControlAction)) throw new BadRequestException('CONTROL_ACTION_NOT_ALLOWED');
    if (
      input.action === 'demo_session_reset'
      && (
        String(this.config.get('TRADING_MODE', 'demo')).trim().toLowerCase() !== 'demo'
        || explicitTrue(this.config.get('LIVE_TRADING_ENABLED', false))
      )
    ) {
      throw new ForbiddenException('SAFE_DEMO_RESET_REQUIRES_DEMO_MODE_AND_LIVE_DISABLED');
    }
    const cutoff = new Date(Date.now() - 2 * 60_000);
    const recent = await this.settings.findOne({ key: { $regex: `^${ACTION_PREFIX}` }, 'value.action': input.action, createdAt: { $gte: cutoff }, 'value.status': { $in: ['pending', 'running'] } }).sort({ createdAt: -1 }).lean() as RecordDocument | null;
    if (recent) return { ...recent.value, deduplicated: true };
    const id = randomUUID();
    const value = { id, action: input.action, actor: input.actor.slice(0, 120), channel: input.channel.slice(0, 32), reason: input.reason?.slice(0, 300) ?? '', status: 'pending', requestedAt: new Date().toISOString() };
    await this.settings.create({ key: `${ACTION_PREFIX}${id}`, value });
    return value;
  }

  async pendingActions(): Promise<Record<string, unknown>> {
    const records = await this.settings.find({ key: { $regex: `^${ACTION_PREFIX}` }, 'value.status': 'pending' }).sort({ createdAt: 1 }).limit(10).lean() as RecordDocument[];
    return { items: records.map((record) => record.value) };
  }

  async claimAction(id: string): Promise<Record<string, unknown>> {
    const record = await this.settings.findOneAndUpdate(
      { key: `${ACTION_PREFIX}${id}`, 'value.status': 'pending' },
      { $set: { 'value.status': 'running', 'value.startedAt': new Date().toISOString() } },
      { new: true }
    ).lean() as RecordDocument | null;
    return record ? { claimed: true, ...record.value } : { claimed: false };
  }

  async completeAction(id: string, status: 'completed' | 'failed', detail: string, actionResult?: Record<string, unknown>): Promise<Record<string, unknown>> {
    const resultValue = boundedActionResult(actionResult);
    const result = await this.settings.updateOne(
      { key: `${ACTION_PREFIX}${id}`, 'value.status': 'running' },
      {
        $set: {
          'value.status': status,
          'value.detail': detail.slice(0, 500),
          'value.finishedAt': new Date().toISOString(),
          ...(resultValue ? { 'value.result': resultValue } : {})
        }
      }
    );
    return { updated: result.modifiedCount === 1 };
  }

  async recentActions(limit = 20): Promise<Record<string, unknown>> {
    const records = await this.settings.find({ key: { $regex: `^${ACTION_PREFIX}` } }).sort({ createdAt: -1 }).limit(limit).lean() as RecordDocument[];
    return { items: records.map((record) => record.value) };
  }

  async acknowledgeWorker(revision: number, applied: number): Promise<Record<string, unknown>> {
    const current = await this.snapshot(true);
    if (!Number.isInteger(revision) || revision < 0 || revision > current.revision) throw new BadRequestException('WORKER_SETTINGS_REVISION_INVALID');
    this.workerStatus = {
      status: revision === current.revision ? 'applied' : 'pending',
      revision,
      updatedAt: new Date().toISOString(),
      error: null
    };
    this.invalidate();
    return { acknowledged: true, revision, applied, currentRevision: current.revision, status: this.workerStatus.status };
  }

  async syncTradingEngine(snapshot?: RuntimeSettingsSnapshot): Promise<void> {
    try {
      // Database outages must not escape the background timer as an unhandled
      // rejection. MongoDB can be restarted by Windows after memory pressure;
      // keeping the API process alive lets Mongoose reconnect automatically.
      const effective = snapshot ?? await this.snapshot(true);
      const engineValues = Object.fromEntries(effective.settings.filter((setting) => setting.targets.includes('trading_engine')).map((setting) => [setting.key, setting.value]));
      const url = `${(this.config.get<string>('TRADING_ENGINE_URL') ?? 'http://127.0.0.1:5002').replace(/\/$/, '')}/runtime-settings`;
      const response = await fetch(url, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-execution-secret': this.config.getOrThrow<string>('API_INTERNAL_SECRET') },
        body: JSON.stringify({ revision: effective.revision, values: engineValues }),
        signal: AbortSignal.timeout(5_000)
      });
      const body = await response.json().catch(() => null) as Record<string, unknown> | null;
      if (!response.ok) throw new Error(String(body?.detail ?? `TRADING_ENGINE_${response.status}`));
      this.engineStatus = { status: 'applied', revision: effective.revision, updatedAt: new Date().toISOString(), error: null };
    } catch (error) {
      this.engineStatus = { status: 'error', revision: this.engineStatus.revision, updatedAt: new Date().toISOString(), error: error instanceof Error ? error.message.slice(0, 200) : 'TRADING_ENGINE_SYNC_FAILED' };
    }
    this.invalidate();
  }
}
