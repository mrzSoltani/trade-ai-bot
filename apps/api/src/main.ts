import 'reflect-metadata';
import { Logger, ValidationPipe } from '@nestjs/common';
import { NestFactory } from '@nestjs/core';
import { DocumentBuilder, SwaggerModule } from '@nestjs/swagger';
import { AppModule } from './app.module';
import { ApiExceptionFilter } from './common/api-exception.filter';
import { ResponseInterceptor } from './common/response.interceptor';

type RedirectRequest = { protocol: string; hostname: string };
type RedirectResponse = { redirect: (status: number, url: string) => void };

async function bootstrap(): Promise<void> {
  const app = await NestFactory.create(AppModule, { bufferLogs: true, bodyParser: false, abortOnError: false });
  const logger = new Logger('bootstrap');
  app.useLogger(logger);
  app.use(require('express').json({ limit: '8mb' }));
  app.use(require('express').urlencoded({ limit: '8mb', extended: true }));
  app.getHttpAdapter().get('/', (request: RedirectRequest, response: RedirectResponse) => {
    const configuredUrl = process.env.DASHBOARD_PUBLIC_URL?.trim();
    const dashboardUrl = configuredUrl || `${request.protocol}://${request.hostname}:3000`;
    response.redirect(302, dashboardUrl);
  });
  app.enableCors({ origin: (process.env.CORS_ORIGINS ?? 'http://localhost:3000').split(','), credentials: true });
  app.setGlobalPrefix('v1');
  app.useGlobalPipes(new ValidationPipe({ transform: true, whitelist: true, forbidNonWhitelisted: true }));
  app.useGlobalFilters(new ApiExceptionFilter());
  app.useGlobalInterceptors(new ResponseInterceptor());
  const document = SwaggerModule.createDocument(app, new DocumentBuilder()
    .setTitle('Forex AI Trader API').setDescription('Research and controlled demo-trading API. Not financial advice.')
    .setVersion('0.1.0').addBearerAuth().build());
  SwaggerModule.setup('docs', app, document);
  const port = Number(process.env.API_PORT ?? 4000);
  const host = process.env.API_BIND_HOST === '0.0.0.0'
    ? '0.0.0.0'
    : '127.0.0.1';
  await app.listen(port, host);
  logger.log(JSON.stringify({ event: 'api_started', host, port, tradingMode: process.env.TRADING_MODE ?? 'demo', autoTradeEnabled: process.env.AUTO_TRADE_ENABLED === 'true' }));
}
bootstrap().catch((error: unknown) => {
  console.error(error instanceof Error ? (error.stack ?? error.message) : String(error));
  process.exit(1);
});
