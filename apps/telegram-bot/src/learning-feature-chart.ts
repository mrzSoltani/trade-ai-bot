export type LearningFeatureChart = {
  filename: string;
  caption: string;
  svg: string;
};

export type LearningFeatureChartResult =
  | { ok: true; chart: LearningFeatureChart }
  | { ok: false; message: string };

type UnknownRecord = Record<string, unknown>;

const WIDTH = 1100;
const COLORS = {
  background: '#07111f',
  panel: '#101d2e',
  panelLight: '#15263a',
  grid: '#2a4059',
  text: '#eff6ff',
  muted: '#9db0c7',
  cyan: '#25c2d9',
  blue: '#6995ff',
  green: '#35d07f',
  red: '#ff6474',
  amber: '#f4bc52'
} as const;

const record = (value: unknown): UnknownRecord =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as UnknownRecord
    : {};
const list = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const count = (value: unknown): number | null => {
  const parsed = finite(value);
  return parsed !== null && parsed >= 0 ? parsed : null;
};
const cleanText = (value: unknown, maximum = 72): string => {
  if (typeof value !== 'string') return 'N/A';
  const clean = value.replace(/[\u0000-\u001f\u007f]/g, ' ').trim();
  return clean ? clean.slice(0, maximum) : 'N/A';
};
const xml = (value: unknown): string => String(value)
  .replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;')
  .replaceAll('"', '&quot;')
  .replaceAll("'", '&apos;');
const number = (value: unknown, digits = 3, signed = false): string => {
  const parsed = finite(value);
  if (parsed === null) return 'N/A';
  const formatted = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: digits,
    minimumFractionDigits: Math.min(digits, 2)
  }).format(parsed);
  return signed && parsed > 0 ? `+${formatted}` : formatted;
};
const integer = (value: unknown): string => {
  const parsed = count(value);
  return parsed === null ? 'N/A' : new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }).format(parsed);
};
const percent = (value: unknown): string => {
  const parsed = finite(value);
  return parsed === null ? 'N/A' : `${number(parsed * 100, 2, true)}%`;
};
const clamp = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, value));

function frame(title: string, description: string, height: number, body: string): string {
  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${height}" viewBox="0 0 ${WIDTH} ${height}" role="img" aria-labelledby="learning-title learning-description">`,
    `<title id="learning-title">${xml(title)}</title>`,
    `<desc id="learning-description">${xml(description)}</desc>`,
    '<style>',
    `text{font-family:Segoe UI,Tahoma,Arial,sans-serif;fill:${COLORS.text}}`,
    '.title{font-size:30px;font-weight:800}.subtitle{font-size:15px}.label{font-size:15px;font-weight:650}.small{font-size:13px}.value{font-size:14px;font-weight:700}.ltr{direction:ltr;unicode-bidi:embed}.rtl{direction:rtl;unicode-bidi:embed}',
    '</style>',
    `<rect width="${WIDTH}" height="${height}" fill="${COLORS.background}"/>`,
    body,
    '</svg>'
  ].join('');
}

const statusFa = (value: unknown): string => ({
  evaluated: 'ارزیابی‌شده',
  insufficient_prequential_evidence: 'شواهد ترتیبی ناکافی',
  reviewable: 'قابل بررسی',
  stable: 'پایدار',
  unstable: 'ناپایدار',
  weak: 'ضعیف',
  constant: 'ثابت',
  associated_with_better_later_outcomes: 'همراه با نتیجه بهتر در بخش بعدی',
  associated_with_worse_later_outcomes: 'همراه با نتیجه بدتر در بخش بعدی',
  associated_with_improvement: 'همراه با بهبود در بخش بعدی',
  associated_with_deterioration: 'همراه با افت در بخش بعدی',
  inconclusive: 'نامشخص',
  inconclusive_or_mixed: 'نامشخص/ترکیبی',
  insufficient_evidence: 'شواهد ناکافی'
}[String(value)] ?? cleanText(value, 48));

type FeatureRow = {
  name: string;
  earlier: number | null;
  later: number | null;
  stable: boolean | null;
  reliability: number | null;
  shrunken: number | null;
  status: string;
};

type PairRow = {
  label: string;
  later: number | null;
  improvement: number | null;
  score: number | null;
  reliability: number | null;
};

/**
 * Render only the persisted raw-feature report returned by
 * /reports/decision-learning. Missing values remain N/A and never become a
 * chart point at zero. This is an association report, not SHAP or causality.
 */
export function buildLearningFeatureChart(value: unknown): LearningFeatureChartResult {
  const root = record(value);
  const report = record(root.rawFeatureLearning);
  if (Object.keys(report).length === 0) {
    return {
      ok: false,
      message: '🧬 نمودار یادگیری ویژگی‌های خام تولید نشد؛ rawFeatureLearning واقعی در API موجود نیست. هیچ صفر یا سری ساختگی رسم نشد.'
    };
  }
  const coverage = record(report.coverage);
  const split = record(report.timeSplit);
  const individual = record(report.individualFeatures);
  const interactions = record(report.pairInteractions);
  const basket = record(report.prequentialFeatureBasket);
  const calibration = record(report.priorCalibrationEvaluation);
  const safeguards = record(report.safeguards);
  const features: FeatureRow[] = list(individual.topFeatures).flatMap((item): FeatureRow[] => {
    const row = record(item);
    const name = cleanText(row.feature, 54);
    if (name === 'N/A') return [];
    return [{
      name,
      earlier: finite(row.discoveryAssociation),
      later: finite(row.laterAssociation),
      stable: typeof row.signStable === 'boolean' ? row.signStable : null,
      reliability: finite(row.reliability),
      shrunken: finite(row.shrunkenStableAssociation),
      status: cleanText(row.status, 36)
    }];
  }).slice(0, 6);
  const pairs: PairRow[] = list(interactions.topInteractions).flatMap((item): PairRow[] => {
    const row = record(item);
    const left = cleanText(row.featureA, 30);
    const right = cleanText(row.featureB, 30);
    if (left === 'N/A' || right === 'N/A') return [];
    return [{
      label: `${left} × ${right}`,
      later: finite(row.laterResidualAssociation),
      improvement: finite(row.laterRelativeMseImprovement),
      score: finite(row.shrunkenInteractionScore),
      reliability: finite(row.reliability)
    }];
  }).slice(0, 4);
  const hasActualEvidence = [
    report.expectedFeatureCount,
    coverage.inputRecords,
    coverage.validExpectedContractRecords,
    split.discoverySamples,
    split.laterEvaluationSamples
  ].some((item) => finite(item) !== null) || features.length > 0 || pairs.length > 0;
  if (!hasActualEvidence) {
    return {
      ok: false,
      message: '🧬 نمودار یادگیری ویژگی‌های خام تولید نشد؛ پوشش، split و association واقعی هنوز ثبت نشده‌اند. هیچ مقدار N/A به صفر تبدیل نشد.'
    };
  }

  const discovery = count(split.discoverySamples);
  const later = count(split.laterEvaluationSamples);
  const embargo = count(split.embargoedOverlappingTrades);
  const splitValues = [discovery, later, embargo];
  const splitComplete = splitValues.every((item): item is number => item !== null);
  const splitTotal = splitComplete ? splitValues.reduce((sum, item) => sum + item, 0) : null;
  const splitX = 70;
  const splitWidth = 960;
  let splitCursor = splitX;
  const splitSegments = [
    { value: discovery, color: COLORS.blue, label: 'Earlier discovery' },
    { value: embargo, color: COLORS.amber, label: 'Embargo' },
    { value: later, color: COLORS.green, label: 'Later evaluation' }
  ].map((segment) => {
    if (segment.value === null || splitTotal === null || splitTotal <= 0) return '';
    const width = segment.value / splitTotal * splitWidth;
    const output = `<rect x="${splitCursor}" y="238" width="${Math.max(0, width)}" height="18" fill="${segment.color}"/>`;
    splitCursor += width;
    return output;
  }).join('');

  const plotLeft = 405;
  const plotCenter = 650;
  const plotHalf = 235;
  const associationX = (value: number): number => plotCenter + clamp(value, -1, 1) * plotHalf;
  const featureRows = features.length
    ? features.map((feature, index) => {
        const y = 354 + index * 48;
        const earlierPoint = feature.earlier === null ? '' : `<circle cx="${associationX(feature.earlier)}" cy="${y}" r="7" fill="${COLORS.blue}"/>`;
        const laterPoint = feature.later === null ? '' : `<circle cx="${associationX(feature.later)}" cy="${y}" r="7" fill="${COLORS.green}"/>`;
        const connector = feature.earlier !== null && feature.later !== null
          ? `<line x1="${associationX(feature.earlier)}" x2="${associationX(feature.later)}" y1="${y}" y2="${y}" stroke="${feature.stable === true ? COLORS.green : COLORS.amber}" stroke-width="3" opacity=".72"/>`
          : '';
        return [
          `<text x="385" y="${y + 5}" text-anchor="end" class="small ltr">${xml(feature.name)}</text>`,
          `<line x1="${plotLeft}" x2="${plotCenter + plotHalf}" y1="${y}" y2="${y}" stroke="${COLORS.grid}"/>`,
          connector,
          earlierPoint,
          laterPoint,
          `<text x="900" y="${y + 5}" class="small ltr">E ${xml(number(feature.earlier, 3, true))} · L ${xml(number(feature.later, 3, true))} · shrink ${xml(number(feature.shrunken, 3, true))} · rel ${xml(percent(feature.reliability))}</text>`
        ].join('');
      }).join('')
    : `<text x="550" y="390" text-anchor="middle" class="label">Top feature association: N/A</text>`;

  const pairStart = features.length ? 684 : 470;
  const pairRows = pairs.length
    ? pairs.map((pair, index) => {
        const y = pairStart + 54 + index * 48;
        const barCenter = 720;
        const barHalf = 145;
        const target = pair.later;
        const targetX = target === null ? barCenter : barCenter + clamp(target, -1, 1) * barHalf;
        return [
          `<text x="470" y="${y + 5}" text-anchor="end" class="small ltr">${xml(pair.label)}</text>`,
          `<line x1="575" x2="865" y1="${y}" y2="${y}" stroke="${COLORS.grid}"/>`,
          target === null ? '' : `<rect x="${Math.min(barCenter, targetX)}" y="${y - 7}" width="${Math.abs(targetX - barCenter)}" height="14" rx="4" fill="${target >= 0 ? COLORS.green : COLORS.red}"/>`,
          `<text x="885" y="${y + 5}" class="small ltr">Later ${xml(number(pair.later, 3, true))} · ΔMSE ${xml(percent(pair.improvement))} · score ${xml(number(pair.score, 3, true))} · rel ${xml(percent(pair.reliability))}</text>`
        ].join('');
      }).join('')
    : `<text x="550" y="${pairStart + 62}" text-anchor="middle" class="label">Later pair interaction: N/A</text>`;
  const height = pairStart + (Math.max(1, pairs.length) * 48) + 245;
  const footerY = height - 155;
  const valid = count(coverage.validExpectedContractRecords);
  const input = count(coverage.inputRecords);
  const selected = record(report.selectedContract);
  const body = [
    `<text x="70" y="60" class="title">Raw feature learning · ${xml(integer(report.expectedFeatureCount))} inputs</text>`,
    `<text x="70" y="91" class="subtitle">Earlier discovery → embargo → later evaluation · status: ${xml(statusFa(report.status))}</text>`,
    `<rect x="70" y="118" width="300" height="90" rx="14" fill="${COLORS.panel}"/><text x="95" y="148" class="small">COVERAGE</text><text x="95" y="180" class="value ltr">valid ${xml(integer(valid))} / input ${xml(integer(input))}</text><text x="95" y="199" class="small ltr">contract cohorts ${xml(integer(coverage.contractCohortCount))}</text>`,
    `<rect x="400" y="118" width="300" height="90" rx="14" fill="${COLORS.panel}"/><text x="425" y="148" class="small">TIME SPLIT</text><text x="425" y="180" class="value ltr">earlier ${xml(integer(discovery))} · later ${xml(integer(later))}</text><text x="425" y="199" class="small ltr">embargo ${xml(integer(embargo))} · cutoff ${xml(cleanText(split.cutoffAt, 28))}</text>`,
    `<rect x="730" y="118" width="300" height="90" rx="14" fill="${COLORS.panel}"/><text x="755" y="148" class="small">CONTRACT</text><text x="755" y="180" class="value ltr">features ${xml(integer(selected.featureCount ?? report.expectedFeatureCount))}</text><text x="755" y="199" class="small ltr">${xml(cleanText(selected.stateVersion, 38))}</text>`,
    splitSegments,
    `<text x="70" y="279" class="small ltr" fill="${COLORS.blue}">Earlier ${xml(integer(discovery))}</text><text x="260" y="279" class="small ltr" fill="${COLORS.amber}">Embargo ${xml(integer(embargo))}</text><text x="430" y="279" class="small ltr" fill="${COLORS.green}">Later ${xml(integer(later))}</text>`,
    `<text x="70" y="320" class="label">Top individual features: earlier association vs genuinely later association</text>`,
    `<line x1="${plotCenter}" x2="${plotCenter}" y1="334" y2="${features.length ? 354 + (features.length - 1) * 48 + 18 : 420}" stroke="${COLORS.muted}" stroke-dasharray="5 5"/>`,
    featureRows,
    `<text x="70" y="${pairStart + 18}" class="label">Top residualized pair interactions evaluated on later trades</text>`,
    pairRows,
    `<rect x="70" y="${footerY}" width="460" height="94" rx="14" fill="${COLORS.panelLight}"/><text x="95" y="${footerY + 27}" class="small">LATER FEATURE BASKET · ${xml(statusFa(basket.status))}</text><text x="95" y="${footerY + 55}" class="value ltr">association ${xml(number(basket.scoreOutcomeAssociation, 3, true))} · high−low ${xml(number(basket.highMinusLowMeanRobustR, 3, true))}R</text><text x="95" y="${footerY + 79}" class="small ltr">later n=${xml(integer(basket.laterSamples))} · applied to trades: NO</text>`,
    `<rect x="570" y="${footerY}" width="460" height="94" rx="14" fill="${COLORS.panelLight}"/><text x="595" y="${footerY + 27}" class="small">RECORDED PRIOR CALIBRATION · ${xml(statusFa(calibration.status))}</text><text x="595" y="${footerY + 55}" class="value ltr">Brier improvement ${xml(number(calibration.brierImprovement, 4, true))}</text><text x="595" y="${footerY + 79}" class="small ltr">later applied n=${xml(integer(calibration.laterAppliedSamples))} · days ${xml(integer(calibration.laterIndependentDays))}</text>`,
    `<text x="70" y="${height - 31}" class="subtitle">Association only · NOT causality · NOT SHAP · NO execution authority · missing stays N/A</text>`,
    `<text x="1030" y="${height - 31}" text-anchor="end" class="small ltr">source: ${xml(cleanText(report.evidenceScope, 76))} · execution=${safeguards.automaticWeightOrExecutionMutation === false ? 'NO' : 'N/A'}</text>`
  ].join('');
  return {
    ok: true,
    chart: {
      filename: 'raw-feature-learning.svg',
      caption: `🧬 یادگیری خام ${integer(report.expectedFeatureCount)} ویژگی | پوشش ${integer(valid)}/${integer(input)} | Earlier ${integer(discovery)} → Later ${integer(later)}. فقط association؛ نه علت، نه SHAP و نه مجوز اجرا.`,
      svg: frame(
        'یادگیری ترتیبی ویژگی‌های خام',
        'ارتباط ویژگی‌های کشف‌شده در معاملات قدیمی‌تر با نتایج معاملات واقعاً بعدی؛ بدون ادعای علت یا اختیار اجرا',
        height,
        body
      )
    }
  };
}
