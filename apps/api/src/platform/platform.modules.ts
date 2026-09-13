import { Controller, Get, Module } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { RuntimeSettingsModule } from '../settings/runtime-settings.module';
import { RuntimeSettingsService } from '../settings/runtime-settings.service';

@Controller('system')
export class SystemController {
  constructor(private readonly config: ConfigService, private readonly runtime: RuntimeSettingsService) {}
  @Get('status') async status(): Promise<Record<string, unknown>> {
    const runtime = await this.runtime.values();
    const autoTradeConfigured = this.config.get<boolean>('AUTO_TRADE_ENABLED') === true;
    const legacyExecutionLocked = (process.env.LEGACY_EXECUTION_LOCK ?? 'true').toLowerCase() === 'true';
    const tradingMode = String(this.config.get('TRADING_MODE') ?? 'demo').toLowerCase();
    const liveTradingEnabled = this.config.get<boolean>('LIVE_TRADING_ENABLED') === true;
    const candidateDemoDirectEnabled = (process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED ?? 'false').toLowerCase() === 'true';
    const signalOnlyMode = String(this.config.get('SIGNAL_ONLY_MODE') ?? 'true').toLowerCase() === 'true';
    const candidateDemoOrderExecutionConfigured = autoTradeConfigured
      && tradingMode === 'demo'
      && !liveTradingEnabled
      && !signalOnlyMode
      && candidateDemoDirectEnabled
      && runtime.unifiedCandidateDemoExecutionEnabled === true;
    const legacyBrokerOrderExecutionConfigured = autoTradeConfigured && !legacyExecutionLocked;
    return {
      app: 'forex-ai-trader',
      tradingMode,
      autoTradeEnabled: autoTradeConfigured,
      brokerOrderExecutionEnabled: candidateDemoOrderExecutionConfigured || legacyBrokerOrderExecutionConfigured,
      brokerExecutionScope: candidateDemoOrderExecutionConfigured
        ? 'verified_demo_unified_candidate_only'
        : legacyBrokerOrderExecutionConfigured
          ? 'legacy_configured'
          : 'blocked',
      candidateDemoOrderExecutionConfigured,
      actualDemoAccountVerification: candidateDemoOrderExecutionConfigured ? 'required_before_every_order' : 'not_configured',
      legacyExecutionLocked,
      unifiedPaperEnabled: (process.env.UNIFIED_MARKET_PAPER_ENABLED ?? 'true').toLowerCase() === 'true',
      candidateDemoDirectEnabled,
      liveTradingSupported: false,
      liveTradingEnabled,
      executionReadiness: candidateDemoOrderExecutionConfigured
        ? 'CANDIDATE_DEMO_DIRECT_CONFIGURED_ACCOUNT_RECHECK_REQUIRED'
        : 'EXECUTION_NOT_READY',
      executionReason: candidateDemoOrderExecutionConfigured
        ? 'UNIFIED_CANDIDATE_EXECUTES_DIRECTLY_ONLY_WHILE_TERMINAL_REPORTS_DEMO'
        : 'NO_CONFIGURED_BROKER_EXECUTION_LANE',
      disclaimer: 'Automated trading is risk-gated and can lose money. Not financial advice.'
    };
  }
}
@Module({ imports: [RuntimeSettingsModule], controllers: [SystemController] }) export class SystemStatusModule {}
@Module({}) export class AuthModule {}
@Module({}) export class SymbolsModule {}
@Module({}) export class MarketDataModule {}
@Module({}) export class MacroModule {}
@Module({}) export class FeaturesModule {}
@Module({}) export class OrdersModule {}
@Module({}) export class PositionsModule {}
@Module({}) export class TradesModule {}
@Module({}) export class BacktestsModule {}
@Module({}) export class RlModule {}
@Module({}) export class TelegramModule {}
@Module({}) export class SystemLogsModule {}
