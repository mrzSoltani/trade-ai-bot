import type { PaperChartKind } from './paper-charts';

export type TelegramChartCallback = PaperChartKind | 'ops' | 'learning';

const paperChartKinds = new Set<PaperChartKind>([
  'performance',
  'equity',
  'outcomes',
  'risk',
  'exit'
]);

/**
 * Keep Telegram callback routing testable without importing `main.ts`, which
 * starts bot polling as a module side effect. Every advertised chart callback
 * must reach a real renderer; an unknown value fails closed.
 */
export async function dispatchChartCallback<T>(
  value: unknown,
  handlers: {
    paper: (kind: PaperChartKind) => T | Promise<T>;
    operational: () => T | Promise<T>;
    learning: () => T | Promise<T>;
  }
): Promise<T> {
  if (value === 'ops') return handlers.operational();
  if (value === 'learning') return handlers.learning();
  if (typeof value === 'string' && paperChartKinds.has(value as PaperChartKind)) {
    return handlers.paper(value as PaperChartKind);
  }
  throw new Error('UNKNOWN_TELEGRAM_CHART_CALLBACK');
}
