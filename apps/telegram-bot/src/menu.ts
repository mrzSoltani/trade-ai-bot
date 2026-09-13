import { Markup } from 'telegraf';
import {
  adjustedSettingValue,
  groupLabels,
  isSafeSettingKey,
  runtimeSettingVisibleForState,
  type AdjustmentCode,
  type RuntimeSetting,
  type RuntimeSettingGroup,
  type RuntimeSettingsSnapshot,
  type SettingsUiState
} from './settings-control';

export type InlineMenu = ReturnType<typeof Markup.inlineKeyboard>;
export type PersistentMenu = ReturnType<typeof Markup.keyboard>;

const callback = (label: string, data: string) => Markup.button.callback(label, data);
const textButton = (label: string) => Markup.button.text(label);

export const quickActions = {
  overview: '📊 وضعیت ربات',
  execution: '📡 معاملات MT5',
  models: '🧠 مدل اصلی Unified',
  whyBlocked: '🔍 چرا معامله نمی‌شود؟',
  news: '📰 اخبار و تقویم',
  training: '🎓 آموزش و بازخورد',
  health: '🖥 سلامت',
  settings: '⚙️ تنظیمات Unified',
  demoReset: '🧹 ریست Demo'
} as const;

export const persistentMenu = (): PersistentMenu => Markup.keyboard([
  [textButton(quickActions.overview), textButton(quickActions.execution)],
  [textButton(quickActions.models), textButton(quickActions.whyBlocked)],
  [textButton(quickActions.news), textButton(quickActions.settings)],
  [textButton(quickActions.training), textButton(quickActions.demoReset)],
  [textButton(quickActions.health)]
]).resize().persistent().placeholder('یک بخش اصلی را انتخاب کن…');

export const mainMenu = (): InlineMenu => Markup.inlineKeyboard([
  [callback('📊 وضعیت ربات', 'r:overview'), callback('📡 معاملات MT5', 'r:execution')],
  [callback('🧠 مدل اصلی Unified', 'r:models'), callback('🔍 چرا معامله نمی‌شود؟', 'cfg:why')],
  [callback('📰 اخبار و تقویم', 'nav:news'), callback('⚙️ تنظیمات Unified', 'nav:settings')],
  [callback('🎓 آموزش و پیشرفت', 'cfg:learning'), callback('🧹 ریست Demo', 'demo:ask')],
  [callback('🖥 سلامت سرویس‌ها', 'r:health')]
]);

export const tradingMenu = (): InlineMenu => Markup.inlineKeyboard([
  [callback('📡 سفارش‌ها و پوزیشن‌های MT5', 'r:execution')],
  [callback('🧭 منطق Buy / Sell / No-trade', 'r:decisions')],
  [callback('🧠 بازخورد معاملات و خروج', 'r:tradelearn'), callback('🛡 ریسک مؤثر', 'r:risk')],
  [callback('📊 نمودار یادگیری ۲۴۲ ویژگی', 'chart:learning')],
  [callback('🔍 چرا معامله نمی‌شود؟', 'cfg:why')],
  [callback('🏠 منوی اصلی', 'nav:home')]
]);

export const newsMenu = (): InlineMenu => Markup.inlineKeyboard([
  [callback('📰 خبرهای تازه', 'page:news:0'), callback('🧩 ترکیب خبرها', 'page:clusters:0')],
  [callback('🗓 تقویم اقتصادی', 'page:events:0')],
  [callback('🧪 وضعیت دیتاست خبری', 'r:research')],
  [callback('📈 نمودار رشد مدل زبان', 'chart:language')],
  [callback('🏠 منوی اصلی', 'nav:home')]
]);

export const modelsMenu = (): InlineMenu => Markup.inlineKeyboard([
  [callback('🧠 وضعیت Unified', 'r:models')],
  [callback('⚖️ وزن مدل‌ها', 'r:expertweights'), callback('🎯 اثر در معاملات', 'r:expertimpact')],
  [callback('🧪 کیفیت RL', 'r:rlquality')],
  [callback('📈 رشد و یادگیری', 'r:growth')],
  [callback('📈 نمودار پیشرفت آموزش و تست', 'chart:training')],
  [callback('📊 نمودار شواهد ۲۴۲ ویژگی', 'chart:learning')],
  [callback('🎓 وضعیت و کنترل آموزش', 'cfg:learning')],
  [callback('🧭 تصمیم‌های Unified', 'r:decisions')],
  [callback('🏠 منوی اصلی', 'nav:home')]
]);

export function expertObservabilityMenu(refresh: 'expertweights' | 'expertimpact' | 'rlquality'): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 تازه‌سازی همین گزارش', `r:${refresh}`)],
    [callback('⚖️ وزن مدل‌ها', 'r:expertweights'), callback('🎯 اثر در معاملات', 'r:expertimpact')],
    [callback('🧪 کیفیت RL', 'r:rlquality')],
    [callback('↩️ مدل‌ها', 'nav:models'), callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export const alertsMenu = (): InlineMenu => Markup.inlineKeyboard([
  [callback('🔔 وضعیت اعلان‌ها', 'alerts:status')],
  [callback('⏸ توقف اعلان‌ها', 'alerts:pause'), callback('▶️ ادامه اعلان‌ها', 'alerts:resume')],
  [callback('🏠 منوی اصلی', 'nav:home')]
]);

export const notificationMenu = (): InlineMenu => Markup.inlineKeyboard([
  [callback('🏠 باز کردن مرکز کنترل', 'nav:home'), callback('⚙️ تنظیمات', 'nav:settings')],
  [callback('🔔 مرکز اعلان‌ها', 'nav:alerts')]
]);

const groupCodes: Record<RuntimeSettingGroup, string> = { risk: 'risk', unified_demo: 'uni', fast_demo: 'fast', rl_demo: 'rl', learning: 'learn' };

export function settingsMenu(_state: SettingsUiState = {}): InlineMenu {
  const rows = [
    [callback('📋 مقادیر مؤثر مسیر فعال', 'cfg:view')],
    [callback('🧪 Unified Demo فعال', 'cfg:cat:uni'), callback('🛡 حجم و ریسک مشترک', 'cfg:cat:risk')]
  ];
  rows.push(
    [callback('🧠 آموزش و Router Unified', 'cfg:cat:learn')],
    [callback('🔍 چرا معامله باز نمی‌شود؟', 'cfg:why')],
    [callback('🧹 ریست امن جلسه Demo', 'demo:ask'), callback('📡 وضعیت ریست', 'demo:status')],
    [callback('🚀 آموزش همین حالا', 'job:view'), callback('🧾 تاریخچه تغییرات', 'cfg:audit')],
    [callback('🔄 نوسازی', 'nav:settings'), callback('🏠 منوی اصلی', 'nav:home')]
  );
  return Markup.inlineKeyboard(rows);
}

export function settingsCategoryMenu(snapshot: RuntimeSettingsSnapshot, group: RuntimeSettingGroup, state: SettingsUiState = {}): InlineMenu {
  const rows = snapshot.settings
    .filter((setting) => setting.group === group && runtimeSettingVisibleForState(setting, state) && isSafeSettingKey(setting.key))
    .map((setting) => [callback(`✏️ ${setting.labelFa}`, `cfg:e:${setting.key}`)]);
  if (group === 'learning') rows.push([callback('📡 وضعیت واقعی یادگیری', 'cfg:learning'), callback('🚀 اجرای دستی', 'job:view')]);
  rows.push([callback('↩️ تنظیمات', 'nav:settings'), callback('🏠 منوی اصلی', 'nav:home')]);
  return Markup.inlineKeyboard(rows);
}

const compactValue = (setting: RuntimeSetting, value: boolean | number | null): string => {
  if (value === null) return 'حد';
  if (typeof value === 'boolean') return value ? 'روشن' : 'خاموش';
  if (setting.unit === 'percent') return `${Number((value * 100).toFixed(2))}%`;
  if (setting.unit === 'r_multiple') return `${Number(value.toFixed(3))}R`;
  if (setting.unit === 'minutes') return `${value}m`;
  if (setting.unit === 'seconds') return value % 3600 === 0 ? `${value / 3600}h` : `${value}s`;
  return String(value);
};

export function settingEditorMenu(setting: RuntimeSetting): InlineMenu {
  const back = `cfg:cat:${groupCodes[setting.group]}`;
  if (setting.kind === 'boolean') {
    return Markup.inlineKeyboard([
      [
        callback(`⚪ خاموش${setting.value === false ? ' ✓' : ''}`, setting.value === false ? 'noop' : `cfg:a:${setting.key}:off`),
        callback(`🟢 روشن${setting.value === true ? ' ✓' : ''}`, setting.value === true ? 'noop' : `cfg:a:${setting.key}:on`)
      ],
      [callback('↩️ بازگشت', back), callback('⚙️ تنظیمات', 'nav:settings')]
    ]);
  }
  const codes: AdjustmentCode[] = ['d5', 'd1', 'u1', 'u5'];
  const labels: Record<AdjustmentCode, string> = { d5: '−۵ گام', d1: '−۱ گام', u1: '+۱ گام', u5: '+۵ گام', on: '', off: '' };
  const adjustmentButtons = codes.map((code) => {
    const value = adjustedSettingValue(setting, code);
    const label = `${labels[code]} · ${compactValue(setting, value)}`;
    return callback(label, value === null ? 'noop' : `cfg:a:${setting.key}:${code}`);
  });
  return Markup.inlineKeyboard([
    adjustmentButtons.slice(0, 2),
    adjustmentButtons.slice(2),
    [callback('🔄 نوسازی مقدار', `cfg:e:${setting.key}`)],
    [callback('↩️ بازگشت', back), callback('⚙️ تنظیمات', 'nav:settings')]
  ]);
}

export function settingConfirmationMenu(intentId: string): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('✅ تأیید و اعمال', `cfg:c:${intentId}`), callback('❌ لغو', `cfg:x:${intentId}`)],
    [callback('⚙️ بازگشت به تنظیمات', 'nav:settings')]
  ]);
}

export const trainingControlMenu = (): InlineMenu => Markup.inlineKeyboard([
  [callback('📈 نمودار پیشرفت آموزش و تست', 'chart:training')],
  [callback('🌐 نمودار و آموزش زبان اخبار', 'chart:language')],
  [callback('🧠 اجرای آموزش Unified', 'job:ask:std')],
  [callback('🌐 اجرای آموزش زبان اخبار', 'job:ask:lang')],
  [callback('🔄 وضعیت درخواست‌ها', 'job:view')],
  [callback('↩️ تنظیمات', 'nav:settings'), callback('🏠 منوی اصلی', 'nav:home')]
]);

export function trainingConfirmationMenu(nonce: string): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('✅ بله، در صف اجرا قرار بده', `job:go:${nonce}`)],
    [callback('❌ لغو', `job:no:${nonce}`), callback('↩️ کنترل آموزش', 'job:view')]
  ]);
}

export function demoResetConfirmationMenu(nonce: string): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('✅ تأیید ریست امن Demo', `demo:go:${nonce}`)],
    [callback('❌ لغو', `demo:no:${nonce}`), callback('⚙️ بازگشت', 'nav:settings')]
  ]);
}

export const demoResetStatusMenu = (): InlineMenu => Markup.inlineKeyboard([
  [callback('🔄 نوسازی وضعیت', 'demo:status'), callback('🧹 درخواست ریست', 'demo:ask')],
  [callback('⚙️ تنظیمات', 'nav:settings'), callback('🏠 منوی اصلی', 'nav:home')]
]);

export function reportMenu(refreshCallback: string, backCallback = 'nav:home'): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 به‌روزرسانی همین گزارش', refreshCallback)],
    [callback('↩️ بازگشت', backCallback), callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export function decisionReportMenu(): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 تازه‌سازی تصمیم‌ها', 'r:decisions'), callback('📄 خروجی JSON', 'dec:json')],
    [callback('🧠 گزارش یادگیری', 'r:tradelearn'), callback('📊 شواهد ۲۴۲ ویژگی', 'chart:learning')],
    [callback('↩️ گزارش معاملات', 'nav:trading'), callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export function tradeLearningReportMenu(): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 تازه‌سازی گزارش', 'r:tradelearn'), callback('📊 نمودار ۲۴۲ ویژگی', 'chart:learning')],
    [callback('🧭 دفتر تصمیم‌های مدل', 'r:decisions'), callback('🧠 مدل اصلی', 'r:models')],
    [callback('↩️ گزارش معاملات', 'nav:trading'), callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export function learningFeatureChartMenu(): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 تازه‌سازی نمودار', 'chart:learning'), callback('🧾 گزارش متنی', 'r:tradelearn')],
    [callback('🧭 تصمیم‌های مدل', 'r:decisions'), callback('🧠 وضعیت مدل', 'r:models')],
    [callback('↩️ گزارش معاملات', 'nav:trading'), callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export function paperReportMenu(): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 به‌روزرسانی گزارش پیپر', 'r:paper')],
    [callback('📊 نمودار عملکرد', 'chart:performance')],
    [callback('🧭 دفتر تصمیم‌های مدل', 'r:decisions')],
    [callback('🧠 امتیاز عوامل و خروج Shadow', 'r:tradelearn')],
    [callback('📈 Equity و Drawdown', 'chart:equity'), callback('🎯 برد و باخت', 'chart:outcomes')],
    [callback('📐 توزیع R حساب Demo', 'chart:risk'), callback('🧠 خروج و تریل Demo', 'chart:exit')],
    [callback('↩️ گزارش معاملات', 'nav:trading'), callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export function paperChartMenu(refresh: 'performance' | 'equity' | 'outcomes' | 'risk' | 'exit'): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 به‌روزرسانی همین نمودار', `chart:${refresh}`)],
    [callback('📊 عملکرد', 'chart:performance'), callback('📈 Equity / DD', 'chart:equity')],
    [callback('🎯 برد و باخت', 'chart:outcomes'), callback('🧾 گزارش متنی', 'r:paper')],
    [callback('📐 توزیع R Demo', 'chart:risk'), callback('🧠 خروج / تریل Demo', 'chart:exit')],
    [callback('↩️ گزارش معاملات', 'nav:trading'), callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export function operationalReportMenu(): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 به‌روزرسانی گزارش', 'r:ops'), callback('📊 نمودار آمادگی', 'chart:ops')],
    [callback('👥 ایجنت‌ها', 'page:agents:0'), callback('🛡 ریسک', 'r:risk')],
    [callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export function operationalChartMenu(): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 به‌روزرسانی نمودار', 'chart:ops'), callback('🧾 گزارش متنی', 'r:ops')],
    [callback('👥 ایجنت‌ها', 'page:agents:0'), callback('🧠 مدل‌ها', 'nav:models')],
    [callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export function trainingProgressChartMenu(): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 به‌روزرسانی نمودار', 'chart:training'), callback('📈 رشد و یادگیری', 'r:growth')],
    [callback('🧠 گزارش مدل‌ها', 'r:models')],
    [callback('🚀 کنترل آموزش', 'job:view'), callback('⚙️ تنظیمات آموزش', 'cfg:cat:learn')],
    [callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export function languageProgressChartMenu(): InlineMenu {
  return Markup.inlineKeyboard([
    [callback('🔄 به‌روزرسانی نمودار زبان', 'chart:language'), callback('🌐 آموزش همین حالا', 'job:ask:lang')],
    [callback('📰 اخبار و تقویم', 'nav:news'), callback('🎓 کنترل آموزش', 'cfg:learning')],
    [callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export function pagedReportMenu(
  kind: string,
  page: number,
  pages: number,
  backCallback: string
): InlineMenu {
  const previous = page > 0 ? `page:${kind}:${page - 1}` : 'noop';
  const next = page + 1 < pages ? `page:${kind}:${page + 1}` : 'noop';
  return Markup.inlineKeyboard([
    [callback('◀️ قبلی', previous), callback(`${page + 1} / ${pages}`, 'noop'), callback('بعدی ▶️', next)],
    [callback('🔄 نوسازی', `page:${kind}:${page}`)],
    [callback('↩️ بازگشت', backCallback), callback('🏠 منوی اصلی', 'nav:home')]
  ]);
}

export const helpText = [
  '🤖 راهنمای کنترل مدل Unified',
  '',
  'نوار ۹ دکمه‌ای پایین چت همیشه ثابت است و فقط مسیر فعال Unified را نشان می‌دهد.',
  '',
  '• «مدل اصلی» وضعیت Bundle و Headهای ۵، ۱۵ و ۳۰ دقیقه را می‌دهد؛ Fast و RL قدیمی از پنل حذف شده‌اند.',
  '• در منوی مدل‌ها، «وزن مدل‌ها» شاهد روز/هفته/ماه و علت وزن صفر، «اثر در معاملات» احتمال قبل/بعد و نتیجهٔ Demo، و «کیفیت RL» آزمون Selection/Locked را جدا نشان می‌دهد.',
  '• «معاملات MT5» سفارش‌ها و پوزیشن‌های حساب Demo را نشان می‌دهد و «چرا معامله نمی‌شود؟» گیت مسدودکننده را توضیح می‌دهد.',
  '• «آموزش» وضعیت، نمودار پیشرفت و اجرای دومرحله‌ای آموزش Unified را در صف کم‌حافظه ارائه می‌کند.',
  '• «تنظیمات» فقط کنترل‌های واقعاً مؤثر Unified، اندازه ریسک و Router را با پیش‌نمایش، تأیید و Audit تغییر می‌دهد؛ Live، حساب و Secret قابل ویرایش نیستند.',
  '• «ریست Demo» فقط epoch پژوهشی را عوض می‌کند تا سهمیهٔ مؤثر معامله و باخت متوالی جلسه از صفر شروع شوند. تاریخچه خام Broker و شواهد افت روزانه/کل حفظ می‌شوند و freshness، اسپرد، خبر، کیفیت/edge و سایر گیت‌های سخت برقرار می‌مانند.',
  '• ریست یا آموزش، معامله اجباری ایجاد نمی‌کند و مدل ردشده را قبول‌شده نشان نمی‌دهد.',
  '',
  'دستورها: /menu /status /trades /models /experts /rlquality /growth /why /news /training /settings /demoreset /health /help',
  'این ابزار توصیه مالی نیست و سود را تضمین نمی‌کند.'
].join('\n');
