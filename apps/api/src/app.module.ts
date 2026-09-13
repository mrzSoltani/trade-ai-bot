import { Module } from '@nestjs/common';
import { ConfigModule } from '@nestjs/config';
import { validateEnvironment } from './config/env.validation';
import { DatabaseModule } from './database/database.module';
import { ModelsModule } from './database/models.module';
import { RedisModule } from './redis/redis.module';
import { HealthModule } from './health/health.module';
import { RiskModule } from './risk/risk.module';
import { SignalsModule } from './signals/signal.module';
import { AiAnalysisModule } from './ai-analysis/ai-analysis.module';
import { DashboardGateway } from './realtime/dashboard.gateway';
import { ReportsModule } from './reports/reports.module';
import { NewsModule } from './news/news.module';
import { EconomicEventsModule } from './economic-events/economic-events.module';
import { ResearchModule } from './research/research.module';
import { ModelRegistryModule } from './models/model-registry.module';
import { PaperTradingModule } from './paper/paper-trading.module';
import { ExecutionModule } from './execution/execution.module';
import { AgentsModule } from './agents/agents.module';
import { RuntimeSettingsModule } from './settings/runtime-settings.module';
import { DemoExperienceModule } from './experiences/demo-experience.module';
import { AuthModule, BacktestsModule, FeaturesModule, MacroModule, MarketDataModule, OrdersModule, PositionsModule, RlModule, SymbolsModule, SystemLogsModule, SystemStatusModule, TelegramModule, TradesModule } from './platform/platform.modules';

@Module({
  imports: [ConfigModule.forRoot({ isGlobal: true, envFilePath: ['.env', '../../.env'], validate: validateEnvironment }), DatabaseModule, ModelsModule, RedisModule, HealthModule, AgentsModule, AuthModule, SymbolsModule, MarketDataModule, NewsModule, EconomicEventsModule, ResearchModule, ModelRegistryModule, PaperTradingModule, DemoExperienceModule, ExecutionModule, AiAnalysisModule, MacroModule, FeaturesModule, SignalsModule, RuntimeSettingsModule, RiskModule, OrdersModule, PositionsModule, TradesModule, ModelsModule, BacktestsModule, RlModule, TelegramModule, SystemLogsModule, SystemStatusModule, ReportsModule],
  providers: [DashboardGateway]
})
export class AppModule {}
