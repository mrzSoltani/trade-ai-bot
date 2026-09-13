type UnknownRecord = Record<string, unknown>;

export type LanguageProgressChartResult =
  | { ok: true; chart: { filename: string; caption: string; svg: string } }
  | { ok: false; message: string };

type Point = {
  runId: string;
  occurredAt: string;
  status: string;
  samples: number | null;
  trusted: number | null;
  test: number | null;
  eventF1: number | null;
  impactF1: number | null;
  currencyF1: number | null;
  toneF1: number | null;
};

const record = (value: unknown): UnknownRecord => value
  && typeof value === 'object'
  && !Array.isArray(value)
  ? value as UnknownRecord
  : {};
const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const text = (value: unknown): string => typeof value === 'string' ? value : '';
const xml = (value: unknown): string => String(value ?? '')
  .replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;')
  .replaceAll('"', '&quot;')
  .replaceAll("'", '&apos;');
const number = (value: number | null, digits = 0): string => value === null
  ? '—'
  : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value);
const date = (value: string): string => {
  const parsed = new Date(value);
  return Number.isFinite(parsed.getTime())
    ? parsed.toLocaleString('fa-IR', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', timeZone: 'UTC' })
    : '—';
};

function points(payload: unknown): Point[] {
  const raw = Array.isArray(record(payload).points) ? record(payload).points as unknown[] : [];
  return raw.flatMap((item): Point[] => {
    const row = record(item);
    const occurredAt = text(row.occurredAt);
    if (!occurredAt || !Number.isFinite(Date.parse(occurredAt))) return [];
    return [{
      runId: text(row.runId),
      occurredAt,
      status: text(row.resultStatus) || text(row.stage) || 'unknown',
      samples: finite(row.samples),
      trusted: finite(row.trustedTeacherSamples),
      test: finite(row.testSamples),
      eventF1: finite(row.eventMacroF1),
      impactF1: finite(row.impactMacroF1),
      currencyF1: finite(row.currencyMacroF1),
      toneF1: finite(row.toneMacroF1)
    }];
  }).slice(-12);
}

function f1Polyline(
  data: Point[],
  key: 'eventF1' | 'impactF1' | 'currencyF1' | 'toneF1',
  color: string
): string {
  const left = 88;
  const width = 920;
  const top = 220;
  const height = 180;
  const segments: string[] = [];
  let current: string[] = [];
  data.forEach((point, index) => {
    const value = point[key];
    if (value === null) {
      if (current.length) segments.push(current.join(' '));
      current = [];
      return;
    }
    const x = left + (data.length === 1 ? width / 2 : index / (data.length - 1) * width);
    const y = top + height - Math.max(0, Math.min(1, value)) * height;
    current.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  });
  if (current.length) segments.push(current.join(' '));
  return segments.map((segment) => `<polyline points="${segment}" fill="none" stroke="${color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>`).join('');
}

export function buildLanguageProgressChart(payload: unknown): LanguageProgressChartResult {
  const data = points(payload);
  if (!data.length) return {
    ok: false,
    message: '📊 هنوز چرخهٔ کامل مدل زبان برای رسم نمودار ثبت نشده است؛ دادهٔ ساختگی نمایش داده نمی‌شود.'
  };
  const latest = data.at(-1)!;
  const maximum = Math.max(1, ...data.flatMap((point) => [point.samples, point.trusted, point.test].filter((value): value is number => value !== null)));
  const left = 88;
  const width = 920;
  const sampleTop = 500;
  const sampleHeight = 150;
  const band = width / data.length;
  const bars = data.map((point, index) => {
    const center = left + band * (index + .5);
    return [
      [point.samples, '#60a5fa'],
      [point.trusted, '#5eead4'],
      [point.test, '#f59e0b']
    ].map(([raw, color], offset) => {
      const value = finite(raw);
      if (value === null) return '';
      const height = value / maximum * sampleHeight;
      return `<rect x="${(center + (offset - 1) * 13 - 5).toFixed(1)}" y="${(sampleTop + sampleHeight - height).toFixed(1)}" width="10" height="${Math.max(1, height).toFixed(1)}" rx="2" fill="${color}"/>`;
    }).join('');
  }).join('');
  const grids = [0, .25, .5, .75, 1].map((guide) => {
    const y = 400 - guide * 180;
    return `<line x1="88" y1="${y}" x2="1008" y2="${y}" class="grid"/><text x="72" y="${y + 5}" text-anchor="end" class="axis">${number(guide * 100)}٪</text>`;
  }).join('');
  const body = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="760" viewBox="0 0 1080 760" role="img" aria-labelledby="title desc">',
    '<title id="title">پیشرفت مدل چندزبانه فهم اخبار</title>',
    '<desc id="desc">Macro-F1 آزمون زمانی قفل‌شده و رشد داده معلم مستقل؛ نه دقت جهت بازار</desc>',
    '<style>text{font-family:Tahoma,Arial,sans-serif;fill:#dcecf4}.heading{font-size:28px;font-weight:700}.title{font-size:17px;font-weight:700}.small,.axis{font-size:12px;fill:#91a9b5}.kpi{font-size:22px;font-weight:700}.grid{stroke:#284451;stroke-dasharray:4 6}.card{fill:#0a1b25;stroke:#294b5d}</style>',
    '<rect width="1080" height="760" rx="20" fill="#06131b"/>',
    '<text x="1012" y="48" text-anchor="end" class="heading">رشد واقعی مدل زبان و فهم اخبار</text>',
    `<text x="1012" y="72" text-anchor="end" class="small">${xml(`${data.length} چرخه اخیر · ${date(latest.occurredAt)} UTC · ${latest.status}`)}</text>`,
    ...[
      ['کل خبر', number(latest.samples)],
      ['معلم مستقل', number(latest.trusted)],
      ['آزمون قفل‌شده', number(latest.test)],
      ['F1 رویداد', latest.eventF1 === null ? '—' : `${number(latest.eventF1 * 100, 1)}٪`]
    ].map(([label, value], index) => {
      const x = 68 + index * 245;
      return `<rect x="${x}" y="100" width="224" height="76" rx="12" class="card"/><text x="${x + 112}" y="126" text-anchor="middle" class="small">${xml(label)}</text><text x="${x + 112}" y="158" text-anchor="middle" class="kpi">${xml(value)}</text>`;
    }),
    '<text x="1008" y="205" text-anchor="end" class="title">Macro-F1 روی معلم مستقل و آزمون زمانی قفل‌شده</text>',
    grids,
    f1Polyline(data, 'eventF1', '#5eead4'),
    f1Polyline(data, 'impactF1', '#60a5fa'),
    f1Polyline(data, 'currencyF1', '#c084fc'),
    f1Polyline(data, 'toneF1', '#f59e0b'),
    '<text x="1008" y="445" text-anchor="end" class="small">فیروزه‌ای: نوع رویداد · آبی: شدت · بنفش: ارز · نارنجی: لحن</text>',
    '<text x="1008" y="483" text-anchor="end" class="title">رشد corpus، معلم مستقل و آزمون قفل‌شده</text>',
    '<line x1="88" y1="650" x2="1008" y2="650" class="grid"/>',
    bars,
    `<text x="72" y="505" text-anchor="end" class="axis">${number(maximum)}</text>`,
    '<text x="1008" y="684" text-anchor="end" class="small">آبی: کل خبر · فیروزه‌ای: معلم مستقل · نارنجی: Locked test</text>',
    '<text x="1008" y="716" text-anchor="end" class="small">این نمودار فهم ساختاری خبر را می‌سنجد؛ جهت قیمت، سوددهی و مجوز سفارش معیار جداگانه‌اند.</text>',
    `<text x="88" y="742" class="axis">${xml(date(data[0]!.occurredAt))}</text><text x="1008" y="742" text-anchor="end" class="axis">${xml(date(latest.occurredAt))}</text>`,
    '</svg>'
  ].join('');
  return {
    ok: true,
    chart: {
      filename: 'news-language-progress.svg',
      caption: `🌐 پیشرفت مدل زبان اخبار\nکل خبر: ${number(latest.samples)} · معلم مستقل: ${number(latest.trusted)} · آزمون قفل‌شده: ${number(latest.test)}\nMacro-F1 نوع رویداد: ${latest.eventF1 === null ? '—' : `${number(latest.eventF1 * 100, 1)}٪`}`,
      svg: body
    }
  };
}
