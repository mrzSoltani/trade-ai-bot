type UnknownRecord = Record<string, unknown>;

export type TrainingProgressChart = {
  filename: string;
  caption: string;
  svg: string;
};

export type TrainingProgressChartResult =
  | { ok: true; chart: TrainingProgressChart }
  | { ok: false; message: string };

type Point = {
  bundleId: string;
  finishedAt: string | null;
  status: string;
  heads: number | null;
  passedHeads: number | null;
  thisEvaluations: number | null;
  thisValidationSamples: number | null;
  thisHoldoutSamples: number | null;
  cumulativeEvaluations: number | null;
  cumulativeValidationSamples: number | null;
  cumulativeHoldoutSamples: number | null;
  cumulativeDatasets: number | null;
  marketWindowAdvanced: boolean | null;
};

const WIDTH = 1080;
const finiteOrNull = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const firstFinite = (...values: unknown[]): number | null => {
  for (const value of values) {
    const parsed = finiteOrNull(value);
    if (parsed !== null) return parsed;
  }
  return null;
};
const record = (value: unknown): UnknownRecord => value !== null && typeof value === 'object' && !Array.isArray(value) ? value as UnknownRecord : {};
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const text = (value: unknown, fallback = ''): string => typeof value === 'string' ? value : fallback;
const xml = (value: unknown): string => String(value ?? '')
  .replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;')
  .replaceAll('"', '&quot;')
  .replaceAll("'", '&apos;');
const number = (value: number, digits = 0): string => new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value);
const metric = (value: number | null, digits = 0): string =>
  value === null ? 'N/A' : number(value, digits);
const dateLabel = (value: string | null): string => {
  if (!value) return '—';
  const date = new Date(value);
  return Number.isFinite(date.getTime())
    ? date.toLocaleString('fa-IR', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', timeZone: 'UTC' })
    : '—';
};

function parsePoint(value: unknown): Point | null {
  const source = record(value);
  const thisRun = record(source.thisRun);
  const cumulative = record(source.cumulative);
  const evidence = record(source.evidence);
  const rawHeads = Array.isArray(source.heads) ? source.heads : null;
  const heads = rawHeads ?? [];
  const headGateValues = heads.map((head) => record(record(head).quality).gatePassed);
  const passedHeadsFromEvidence = headGateValues.some((gate) => typeof gate === 'boolean')
    ? headGateValues.filter((gate) => gate === true).length
    : null;
  const bundleId = text(source.bundleId);
  if (!bundleId) return null;
  return {
    bundleId,
    finishedAt: text(source.finishedAt) || null,
    status: text(source.status, 'unknown'),
    heads: firstFinite(
      source.headCount,
      source.completedHeads,
      rawHeads === null ? null : rawHeads.length
    ),
    // A bundle-level pass is not evidence that three individual heads exist.
    // Only an explicit count or per-head gate values may populate this field.
    passedHeads: firstFinite(source.passedHeads, passedHeadsFromEvidence),
    thisEvaluations: finiteOrNull(thisRun.walkForwardEvaluations),
    thisValidationSamples: finiteOrNull(thisRun.validationHeadSamples),
    thisHoldoutSamples: finiteOrNull(thisRun.holdoutHeadSamples),
    cumulativeEvaluations: finiteOrNull(cumulative.walkForwardEvaluations),
    cumulativeValidationSamples: finiteOrNull(cumulative.validationHeadSamples),
    cumulativeHoldoutSamples: finiteOrNull(cumulative.holdoutHeadSamples),
    cumulativeDatasets: finiteOrNull(cumulative.distinctDatasetVersions),
    marketWindowAdvanced: typeof evidence.marketWindowAdvanced === 'boolean' ? evidence.marketWindowAdvanced : null
  };
}

function normalizedPoints(payload: unknown): { points: Point[]; shadow: UnknownRecord } {
  const source = record(payload);
  const rawPoints = array(source.points);
  const parsed = rawPoints.map(parsePoint).filter((point): point is Point => point !== null);
  parsed.sort((left, right) => {
    const leftTime = left.finishedAt ? new Date(left.finishedAt).getTime() : 0;
    const rightTime = right.finishedAt ? new Date(right.finishedAt).getTime() : 0;
    return leftTime - rightTime;
  });
  let evaluations: number | null = 0;
  let validation: number | null = 0;
  let holdout: number | null = 0;
  const points = parsed.map((point) => {
    const cumulativeEvaluations = point.cumulativeEvaluations !== null
      ? point.cumulativeEvaluations
      : evaluations !== null && point.thisEvaluations !== null
        ? evaluations + point.thisEvaluations
        : null;
    const cumulativeValidationSamples = point.cumulativeValidationSamples !== null
      ? point.cumulativeValidationSamples
      : validation !== null && point.thisValidationSamples !== null
        ? validation + point.thisValidationSamples
        : null;
    const cumulativeHoldoutSamples = point.cumulativeHoldoutSamples !== null
      ? point.cumulativeHoldoutSamples
      : holdout !== null && point.thisHoldoutSamples !== null
        ? holdout + point.thisHoldoutSamples
        : null;
    evaluations = cumulativeEvaluations;
    validation = cumulativeValidationSamples;
    holdout = cumulativeHoldoutSamples;
    return {
      ...point,
      cumulativeEvaluations,
      cumulativeValidationSamples,
      cumulativeHoldoutSamples
    };
  });
  const latestRawPoint = rawPoints
    .map(record)
    .sort((left, right) => new Date(text(left.finishedAt) || 0).getTime() - new Date(text(right.finishedAt) || 0).getTime())
    .at(-1);
  return { points, shadow: record(source.prequentialShadow ?? latestRawPoint?.prequentialShadow) };
}

const lineSegments = (
  values: Array<number | null>,
  left: number,
  top: number,
  width: number,
  height: number,
  maximum: number,
  color: string
): string => {
  const segments: Array<Array<{ x: number; y: number }>> = [];
  let current: Array<{ x: number; y: number }> = [];
  values.forEach((value, index) => {
    if (value === null) {
      if (current.length) segments.push(current);
      current = [];
      return;
    }
    const x = left + (values.length === 1 ? width / 2 : index / (values.length - 1) * width);
    const y = top + height - (Math.max(0, value) / maximum * height);
    current.push({ x, y });
  });
  if (current.length) segments.push(current);
  return segments.map((segment) => segment.length > 1
    ? `<polyline points="${segment.map(({ x, y }) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ')}" fill="none" stroke="${color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>`
    : '').join('');
};

function panel(input: {
  title: string;
  subtitle: string;
  values: Array<number | null>;
  top: number;
  color: string;
  points: Point[];
}): string {
  const left = 92;
  const width = 920;
  const height = 135;
  const bottom = input.top + height;
  const knownValues = input.values.filter((value): value is number => value !== null);
  const maximum = Math.max(...knownValues, 1);
  const paths = lineSegments(input.values, left, input.top, width, height, maximum, input.color);
  const circles = input.values.map((value, index) => {
    const x = left + (input.values.length === 1 ? width / 2 : index / (input.values.length - 1) * width);
    const point = input.points[index];
    if (value === null) {
      return `<circle cx="${x.toFixed(1)}" cy="${(input.top + height / 2).toFixed(1)}" r="4" fill="#617784"><title>${xml(`${point?.bundleId ?? ''} | N/A`)}</title></circle>`;
    }
    const y = input.top + height - (Math.max(0, value) / maximum * height);
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5" fill="${input.color}"><title>${xml(`${point?.bundleId ?? ''} | ${value}`)}</title></circle>`;
  }).join('');
  return [
    `<text x="1012" y="${input.top - 25}" text-anchor="end" class="title-small">${xml(input.title)}</text>`,
    `<text x="1012" y="${input.top - 7}" text-anchor="end" class="subtitle">${xml(input.subtitle)}</text>`,
    ...[0, .5, 1].map((ratio) => {
      const y = bottom - ratio * height;
      return `<line x1="${left}" y1="${y}" x2="${left + width}" y2="${y}" class="grid"/><text x="${left - 12}" y="${y + 5}" text-anchor="end" class="axis">${xml(number(maximum * ratio))}</text>`;
    }),
    knownValues.length ? paths : `<text x="${left + width / 2}" y="${input.top + height / 2}" text-anchor="middle" class="subtitle">N/A · no data</text>`,
    circles
  ].join('');
}

export function buildTrainingProgressChart(payload: unknown): TrainingProgressChartResult {
  const { points, shadow } = normalizedPoints(payload);
  if (!points.length) {
    return {
      ok: false,
      message: '📊 هنوز اجرای کامل Unified برای رسم نمودار پیشرفت ثبت نشده است؛ نمودار ساختگی تولید نشد.'
    };
  }
  const latest = points.at(-1)!;
  const shadowMatured = firstFinite(
    shadow.maturedPredictions,
    shadow.matured,
    shadow.labeledPredictions,
    shadow.cumulativeMaturedPredictions
  );
  const shadowActive = firstFinite(shadow.active, shadow.activePredictions);
  const shadowAvailable = typeof shadow.available === 'boolean'
    ? shadow.available
    : shadowMatured === null
      ? null
      : shadowMatured > 0;
  const headSummary = latest.heads !== null && latest.passedHeads !== null
    ? `${number(latest.passedHeads)} / ${number(latest.heads)}`
    : 'N/A';
  const height = 790;
  const statusColor = (status: string): string => status === 'trained' || status === 'passed'
    ? '#45d69b'
    : status === 'partial'
      ? '#f3c969'
      : status === 'rejected' || status === 'failed'
        ? '#ff7785'
        : '#617784';
  const statusDots = points.map((point, index) => {
    const x = 92 + (points.length === 1 ? 460 : index / (points.length - 1) * 920);
    const heads = point.heads !== null && point.passedHeads !== null
      ? `${point.passedHeads}/${point.heads}`
      : 'N/A';
    return `<circle cx="${x.toFixed(1)}" cy="655" r="7" fill="${statusColor(point.status)}"><title>${xml(`${point.bundleId} | ${point.status} | heads ${heads} | ${dateLabel(point.finishedAt)}`)}</title></circle>`;
  }).join('');
  const body = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${height}" viewBox="0 0 ${WIDTH} ${height}" role="img" aria-labelledby="title desc">`,
    '<title id="title">نمودار پیشرفت آموزش و تست Unified</title>',
    '<desc id="desc">تعداد تجمعی ارزیابی‌های Walk-forward و نمونه‌های Holdout ثبت‌شده، بدون ساخت داده مصنوعی</desc>',
    '<style>',
    'text{font-family:Tahoma,Arial,sans-serif;fill:#dcecf4}.heading{font-size:27px;font-weight:700}.title-small{font-size:17px;font-weight:700}.subtitle,.axis{font-size:12px;fill:#88a2af}.kpi-label{font-size:11px;fill:#88a2af}.kpi-value{font-size:21px;font-weight:700}.grid{stroke:#284451;stroke-width:1;stroke-dasharray:4 6}.card{fill:#0a1b25;stroke:#294b5d}.note{font-size:11px;fill:#95aab5}</style>',
    '<rect width="1080" height="790" rx="20" fill="#06131b"/>',
    '<text x="1015" y="48" text-anchor="end" class="heading">پیشرفت آموزش و اعتبارسنجی Unified</text>',
    `<text x="1015" y="72" text-anchor="end" class="subtitle">${xml(`${points.length} bundle اخیر · آخرین اجرا ${dateLabel(latest.finishedAt)} UTC`)}</text>`,
    ...[
      ['ارزیابی این اجرا', metric(latest.thisEvaluations)],
      ['ارزیابی تجمعی', metric(latest.cumulativeEvaluations)],
      ['Holdout این اجرا', metric(latest.thisHoldoutSamples)],
      ['نسخه دیتاست', metric(latest.cumulativeDatasets)],
      ['Head قبول / کل', headSummary],
      ['Shadow بالغ', metric(shadowMatured)]
    ].map(([label, value], index) => {
      const x = 45 + index * 165;
      return `<rect x="${x}" y="94" width="153" height="70" rx="11" class="card"/><text x="${x + 76.5}" y="119" text-anchor="middle" class="kpi-label">${xml(label)}</text><text x="${x + 76.5}" y="149" text-anchor="middle" class="kpi-value">${xml(value)}</text>`;
    }),
    panel({
      title: 'ارزیابی‌های Walk-forward تجمعی',
      subtitle: 'تعداد اجرای fold × seed؛ معیار بار آزمون است، نه شواهد مستقل بازار',
      values: points.map((point) => point.cumulativeEvaluations),
      top: 220,
      color: '#57c7ff',
      points
    }),
    panel({
      title: 'نمونه‌های Locked Holdout تجمعی',
      subtitle: 'پنجره‌ها ممکن است هم‌پوشان باشند؛ شواهد واقعی فقط با outcome جدید Shadow رشد می‌کند',
      values: points.map((point) => point.cumulativeHoldoutSamples),
      top: 440,
      color: '#45d69b',
      points
    }),
    '<text x="1012" y="631" text-anchor="end" class="title-small">نتیجه هر bundle</text>',
    '<line x1="92" y1="655" x2="1012" y2="655" class="grid"/>',
    statusDots,
    `<text x="1012" y="697" text-anchor="end" class="note">${xml(shadowMatured === null
      ? 'شواهد Prequential واقعی: N/A؛ API شمارنده Shadow بالغ را ارائه نکرده است.'
      : `شواهد Prequential واقعی: ${number(shadowMatured)} پیش‌بینی بالغ، ${metric(shadowActive)} تصمیم فعال${shadowAvailable === false ? '؛ هنوز نمونه بالغ موجود نیست' : ''}.`)}</text>`,
    '<text x="1012" y="722" text-anchor="end" class="note">سبز: عبور کامل · قرمز: رد گیت · زرد: bundle ناقص. مدل ردشده مجوز معامله نمی‌گیرد.</text>',
    '<text x="1012" y="748" text-anchor="end" class="note">رشد نمودار به‌تنهایی اثبات سوددهی نیست؛ Holdout، هزینه، Stress و Shadow باید هم‌زمان معتبر باشند.</text>',
    `<text x="64" y="772" class="axis">${xml(dateLabel(points[0]?.finishedAt ?? null))}</text>`,
    `<text x="1012" y="772" text-anchor="end" class="axis">${xml(dateLabel(latest.finishedAt))}</text>`,
    '</svg>'
  ].join('');
  return {
    ok: true,
    chart: {
      filename: 'unified-training-progress.svg',
      caption: `📊 پیشرفت Unified\n${points.length} bundle · ${metric(latest.cumulativeEvaluations)} ارزیابی Walk-forward · ${metric(latest.cumulativeHoldoutSamples)} نمونه Holdout تجمعی\nHead قبول/کل: ${headSummary} · شواهد Shadow بالغ: ${metric(shadowMatured)}`,
      svg: body
    }
  };
}
