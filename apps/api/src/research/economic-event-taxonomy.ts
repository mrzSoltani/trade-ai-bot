export type EconomicEventFamily = 'central_bank' | 'labor' | 'prices' | 'growth' | 'activity' | 'trade' | 'housing' | 'other';
export type EconomicEventPolarity = 'higher_positive' | 'lower_positive' | 'contextual' | 'none';

export type EconomicEventTaxonomy = {
  eventTypeId: string;
  family: EconomicEventFamily;
  polarity: EconomicEventPolarity;
  normalizedName: string;
};

const clean = (value: string): string => value
  .normalize('NFKD')
  .replace(/[\u0300-\u036f]/g, '')
  .toUpperCase()
  .replace(/[^A-Z0-9]+/g, '_')
  .replace(/^_+|_+$/g, '')
  .slice(0, 80) || 'UNKNOWN_EVENT';

const match = (value: string, patterns: RegExp[]): boolean => patterns.some((pattern) => pattern.test(value));

/**
 * Deterministic taxonomy for numeric calendar releases.  It intentionally
 * does not call a translator/LLM: the same title must map to the same feature
 * contract during training and live inference.
 */
export function classifyEconomicEvent(eventName: string, country = '', currency = ''): EconomicEventTaxonomy {
  const text = `${eventName} ${country}`.toUpperCase();
  let family: EconomicEventFamily = 'other';
  let polarity: EconomicEventPolarity = 'none';
  if (match(text, [/INTEREST\s*RATE/, /POLICY\s*RATE/, /CENTRAL\s*BANK/, /FOMC/, /ECB/, /BOE/, /BOJ/, /RBA/, /SNB/])) {
    family = 'central_bank'; polarity = 'contextual';
  } else if (match(text, [/NON.?FARM/, /PAYROLL/, /EMPLOYMENT/, /UNEMPLOYMENT/, /JOBLESS/, /CLAIMS/])) {
    family = 'labor'; polarity = match(text, [/UNEMPLOYMENT/, /JOBLESS/, /CLAIMS/]) ? 'lower_positive' : 'higher_positive';
  } else if (match(text, [/CPI/, /INFLATION/, /PCE/, /PRODUCER\s*PRICE/, /PPI/])) {
    family = 'prices'; polarity = 'contextual';
  } else if (match(text, [/GDP/, /GROSS\s*DOMESTIC/])) {
    family = 'growth'; polarity = 'higher_positive';
  } else if (match(text, [/PMI/, /RETAIL\s*SALE/, /INDUSTRIAL\s*PRODUCTION/, /CONSUMER\s*CONFIDENCE/, /ISM/])) {
    family = 'activity'; polarity = 'higher_positive';
  } else if (match(text, [/TRADE\s*BALANCE/, /CURRENT\s*ACCOUNT/, /EXPORT/, /IMPORT/])) {
    family = 'trade'; polarity = 'contextual';
  } else if (match(text, [/HOUSING/, /HOME\s*SALE/, /BUILDING\s*PERMIT/, /CONSTRUCTION/])) {
    family = 'housing'; polarity = 'higher_positive';
  }
  const normalizedName = clean(eventName);
  const normalizedCountry = clean(country || currency || 'GLOBAL');
  return { eventTypeId: `${normalizedCountry}.${family}.${normalizedName}`, family, polarity, normalizedName };
}

export function canonicalReleaseKey(eventTypeId: string, scheduledAt: Date, periodKey?: string | null): string {
  const period = periodKey?.trim() || (Number.isFinite(scheduledAt.getTime()) ? scheduledAt.toISOString().slice(0, 16) : 'UNKNOWN_TIME');
  return `${eventTypeId}|${period}`;
}

