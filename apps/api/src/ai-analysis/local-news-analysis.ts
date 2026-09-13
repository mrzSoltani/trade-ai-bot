import type { NewsAnalysis } from '@forex-ai/schemas';

const containsAny = (text: string, terms: string[]): boolean => terms.some((term) => text.includes(term));

export function localConservativeNewsAnalysis(input: {
  title: string;
  body: string;
  source: string;
}): NewsAnalysis {
  const text = `${input.title}\n${input.body}`.toLowerCase();
  const currencies = [
    { code: 'USD', country: 'US', fa: 'دلار آمریکا', terms: [' usd', 'dollar', 'federal reserve', ' fed ', 'united states', 'u.s.'] },
    { code: 'EUR', country: 'EU', fa: 'یورو', terms: [' eur', 'euro', 'ecb', 'european central bank', 'eurozone'] },
    { code: 'GBP', country: 'GB', fa: 'پوند بریتانیا', terms: [' gbp', 'pound sterling', 'bank of england', ' boe ', 'united kingdom', 'britain'] },
    { code: 'JPY', country: 'JP', fa: 'ین ژاپن', terms: [' jpy', ' yen', 'bank of japan', ' boj ', 'japan'] }
  ];
  const detected = currencies.find((item) => containsAny(` ${text}`, item.terms));
  const gold = containsAny(text, ['gold', 'xauusd', 'bullion']);
  const usEquities = containsAny(text, ['dow jones', 'djia', 'djiusd', 'wall street', 'us stocks', 'u.s. stocks']);
  const affected = new Set<'EURUSD' | 'GBPUSD' | 'USDJPY' | 'XAUUSD' | 'DJIUSD'>();
  if (detected?.code === 'USD') ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'].forEach((symbol) => affected.add(symbol as never));
  if (detected?.code === 'EUR') affected.add('EURUSD');
  if (detected?.code === 'GBP') affected.add('GBPUSD');
  if (detected?.code === 'JPY') affected.add('USDJPY');
  if (gold) affected.add('XAUUSD');
  if (usEquities) affected.add('DJIUSD');

  const highImpact = containsAny(text, [
    'interest rate', 'rate decision', 'central bank', 'federal reserve', 'ecb',
    'bank of england', 'bank of japan', 'inflation', ' cpi', 'payroll',
    'nonfarm', 'employment report', 'war ', 'invasion', 'sanction'
  ]);
  const mediumImpact = highImpact || containsAny(text, [
    'gdp', 'growth', 'unemployment', 'retail sales', 'pmi', 'trade balance',
    'tariff', 'oil', 'commodity', 'bond yield'
  ]);
  const eventType = containsAny(text, ['interest rate', 'rate decision', 'central bank', 'federal reserve', 'ecb', 'bank of england', 'bank of japan'])
    ? 'central_bank'
    : containsAny(text, ['inflation', ' cpi', ' pce'])
      ? 'inflation'
      : containsAny(text, ['payroll', 'employment', 'unemployment', 'jobs'])
        ? 'labor_market'
        : containsAny(text, ['gdp', 'growth', 'pmi', 'retail sales'])
          ? 'economic_activity'
          : containsAny(text, ['war ', 'invasion', 'sanction', 'geopolit'])
            ? 'geopolitical'
            : gold ? 'commodity' : usEquities ? 'corporate_market' : 'market_news';
  const subjectFa = detected?.fa ?? (gold ? 'طلا' : usEquities ? 'شاخص داوجونز' : 'بازار جهانی');
  const impactLevel: NewsAnalysis['impact_level'] = highImpact ? 'high' : mediumImpact ? 'medium' : 'low';

  return {
    event_type: eventType,
    country: detected?.country ?? null,
    currency: detected?.code ?? null,
    affected_symbols: [...affected],
    tone: 'unknown',
    impact_level: impactLevel,
    expected_bias: {
      EURUSD: 'unknown',
      GBPUSD: 'unknown',
      USDJPY: 'unknown',
      XAUUSD: 'unknown',
      DJIUSD: 'unknown',
      USD: 'unknown',
      EUR: 'unknown',
      GBP: 'unknown',
      JPY: 'unknown',
      risk_sentiment: 'unknown'
    },
    confidence: highImpact ? 0.5 : 0.35,
    complexity: 'high',
    trade_permission: highImpact ? 'alert_only' : 'no_trade',
    summary: `A locally classified ${eventType} item concerning ${detected?.code ?? (gold ? 'gold' : 'global markets')}.`,
    reason: 'The external language model was unavailable. Local rules identify topic and potential impact only; no directional inference is made.',
    title_fa: `خبر اقتصادی درباره ${subjectFa}`,
    summary_fa: `خبری با موضوع «${input.title.slice(0, 240)}» از منبع ${input.source} دریافت شد و به‌صورت محلی در گروه ${eventType} قرار گرفت.`,
    reason_fa: 'مدل زبانی بیرونی در دسترس نبود؛ طبقه‌بندی محلی فقط موضوع و سطح اهمیت احتمالی را مشخص کرده و جهت بازار را حدس نمی‌زند.',
    market_impact_fa: impactLevel === 'high'
      ? `این خبر ممکن است نوسان ${subjectFa} و نمادهای مرتبط را افزایش دهد؛ تا تأیید عدد تقویم و واکنش قیمت، مجوز معامله صادر نمی‌شود.`
      : `اثر جهت‌دار معتبری برای ${subjectFa} تأیید نشده است و خبر فقط به‌عنوان زمینهٔ بازار ثبت می‌شود.`
  };
}
