import { Body, Controller, ForbiddenException, Get, Headers, Injectable, Module, Post } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { IsArray, IsIn, IsNumber, IsObject, IsOptional, IsString, Matches, Max, MaxLength, Min } from 'class-validator';
import { timingSafeEqual } from 'node:crypto';

export type AgentLifecycle = 'offline' | 'idle' | 'running' | 'waiting' | 'healthy' | 'blocked' | 'error' | 'disabled' | 'stale';
export type AgentHeartbeatState = 'offline' | 'alive' | 'stale';
export type AgentActivationState = 'enabled' | 'disabled_by_config' | 'superseded';
export type AgentActivityState = 'idle' | 'running' | 'waiting' | 'blocked' | 'error' | 'inactive';
type AgentDefinition = { id: string; label: string; role: string; description: string; inputs: string[]; outputs: string[] };
export type AgentRecord = AgentDefinition & {
  status: AgentLifecycle;
  phase: string;
  detail: string;
  error: string | null;
  progress: number | null;
  runId: string | null;
  pid: number | null;
  symbols: string[];
  metrics: Record<string, string | number | boolean>;
  startedAt: string | null;
  finishedAt: string | null;
  lastHeartbeatAt: string | null;
  updatedAt: string;
};
export type AgentStatusRecord = AgentRecord & {
  heartbeatState: AgentHeartbeatState;
  heartbeatAlive: boolean;
  activationState: AgentActivationState;
  activityState: AgentActivityState;
  enabled: boolean;
  supersededBy: string | null;
};
export type AgentStatusSummary = {
  total: number;
  counts: Record<string, number>;
  heartbeatAlive: number;
  enabled: number;
  running: number;
  waiting: number;
  blocked: number;
  superseded: number;
  disabledByConfig: number;
  stale: number;
  offline: number;
  errors: number;
  /** @deprecated Use heartbeatAlive. Kept while older clients migrate. */
  online: number;
};
export type AgentStatusSnapshot = {
  generatedAt: string;
  agents: AgentStatusRecord[];
  summary: AgentStatusSummary;
};

const definitions: AgentDefinition[] = ([
  {
    id: 'offline_cql_current_inference',
    label: 'نظر زندهٔ Offline CQL',
    role: 'exact-current prequential Offline-RL Shadow inference',
    description: 'آخرین Policy سالم و checksumدار CQL را فقط روی همان ردیف ۵دقیقه‌ای Unified، با همان ساعت تصمیم، هزینه، Fill و قرارداد بازخورد اجرا می‌کند. نظر آن ابتدا وزن صفر دارد، هیچ اختیار سفارش مستقلی ندارد و فقط پس از بازخورد بالغ و مثبت می‌تواند داخل سقف مشترک ۱۵٪ Expert+RL وزن محدود بگیرد.',
    inputs: ['valid Offline-CQL artifact', 'exact current Unified M1 state', 'first-passage fill/cost contract'],
    outputs: ['prequential Shadow opinion', 'maturity-feedback evidence', 'zero direct execution authority']
  },
  {
    id: 'news_language_training',
    label: 'آموزش مدل زبان اخبار',
    role: 'multilingual structured-news research',
    description: 'با encoder چندزبانهٔ frozen و headهای محلی، نوع رویداد، مرحله انتشار، ارز/بانک مرکزی، لحن، افق، اعداد Actual/Forecast/Previous و ابهام را استخراج می‌کند؛ ارزیابی فقط روی معلم مستقل است و جهت قیمت یا مجوز سفارش تولید نمی‌کند.',
    inputs: ['source-independent raw news text', 'independent teacher labels', 'multilingual encoder'],
    outputs: ['news-language-structured-v2', 'locked temporal metrics', 'Persian evidence report', 'abstention']
  },
  { id: 'unified_market_training', label: 'آموزش مدل یکپارچه', role: 'multi-horizon shadow training', description: 'یک قرارداد ویژگی مشترک از M1/M5/M15/H1 و تقویم عددی می‌سازد و headهای ۵، ۱۵ و ۳۰ دقیقه را با برچسب 2R/1R و split زمانی آموزش می‌دهد.', inputs: ['M1/M5/M15/H1 closed candles', 'calendar snapshot', 'spread/cost'], outputs: ['5m/15m/30m model heads', 'quality gates'] },
  { id: 'impulse_precursor_learning', label: 'Stage A تشخیص جهش سریع', role: 'research-only cost-aware impulse precursor classifier', description: 'با state کاملاً point-in-time پیش‌نشانگرهای تکرارشوندهٔ رسیدن به 1R، 1.5R یا 2R را در پنج کندل یک‌دقیقه‌ای آینده می‌آموزد. جهش‌ها بر اساس شدت متوسط/قوی/خیلی‌قوی وزن محدود می‌گیرند و نمونه‌های هم‌پوشان کم‌وزن می‌شوند؛ جهت معامله و مجوز سفارش عمداً در اختیار این Stage نیست.', inputs: ['causal multi-timeframe state', 'fully matured five-bar impulse labels', 'spread/cost', 'average sample uniqueness'], outputs: ['OOS impulse probability', 'magnitude-tier and effective-sample diagnostics', 'AUC/AP-lift/Brier/ECE', 'research-only artifact'] },
  { id: 'unified_neural_challenger', label: 'Challenger عصبی TabM', role: 'research-shadow neural training', description: 'شبکه عصبی TabM را روی همان state، برچسب، هزینه و walk-forward مدل LightGBM آموزش می‌دهد تا مقایسه منصفانه باشد؛ حتی پس از عبور از gate به سفارش دسترسی ندارد.', inputs: ['242-feature symbol-aware causal state', '5m/15m/30m cost-aware labels'], outputs: ['neural candidate bundle', 'calibration and OOS metrics'] },
  { id: 'unified_neural_inference', label: 'نظر زندهٔ عصبی TabM', role: 'research-shadow neural inference', description: 'نظر سه Head عصبی را روی آخرین state کاملاً point-in-time ثبت می‌کند و نتیجه را با قرارداد TP/SL-first-passage بالغ می‌کند؛ اختیار مستقل سفارش همیشه صفر است، اما پس از شواهد بالغ، هم‌قرارداد و مثبت می‌تواند با وزن بسیار محدود در Coordinator دمو اثر بگذارد.', inputs: ['latest causal state', 'complete TabM candidate bundle'], outputs: ['auditable neural opinion', 'exact first-passage feedback', 'bounded demo advisory evidence'] },
  { id: 'unified_sequence_challenger', label: 'Challenger عصبی TCN', role: 'research-shadow causal sequence training', description: 'TCN روی توالی دقیق ۶۴ کندل بسته‌شده آموزش می‌بیند تا الگوهای زمانی کوتاه را با split زمانی و بدون نشت مقایسه کند؛ اختیار معامله ندارد.', inputs: ['64-step causal M1 sequence', '5m/15m/30m labels'], outputs: ['TCN candidate bundle', 'OOS and stress metrics'] },
  { id: 'unified_sequence_inference', label: 'نظر زندهٔ عصبی TCN', role: 'research-shadow causal sequence inference', description: 'نظر سه Head شبکه TCN را ثبت می‌کند تا با نتیجهٔ واقعی و قرارداد first-passage سنجیده شود؛ مجوز مستقل سفارش صفر است و اثر احتمالی آن فقط پس از عبور از گیت شواهد، به‌صورت محدود و قابل‌ردیابی در Coordinator دمو اعمال می‌شود.', inputs: ['latest exact 64-step sequence', 'complete TCN bundle'], outputs: ['auditable TCN opinion', 'exact feedback', 'bounded demo advisory evidence'] },
  { id: 'unified_patchtst_challenger', label: 'Challenger پژوهشی PatchTST', role: 'research-shadow transformer training', description: 'PatchTST-lite را روی همان توالی و برچسب برای آزمایش خارج از نمونه آموزش می‌دهد؛ به علت داده محدود فقط Challenger است و سفارش نمی‌فرستد.', inputs: ['64-step patched sequence', '5m/15m/30m labels'], outputs: ['PatchTST candidate bundle', 'OOS and stress metrics'] },
  { id: 'unified_patchtst_inference', label: 'نظر زندهٔ PatchTST', role: 'research-shadow transformer inference', description: 'پیش‌بینی‌های PatchTST را برای بازخورد واقعی و مقایسه با Champion ذخیره می‌کند؛ دسترسی مستقیم MT5 ندارد و فقط پس از شواهد بالغ و مثبت می‌تواند رأی محدود دمو به Coordinator بدهد.', inputs: ['latest exact sequence', 'complete PatchTST bundle'], outputs: ['auditable PatchTST opinion', 'exact feedback', 'bounded demo advisory evidence'] },
  { id: 'unified_causal_ssm_challenger', label: 'Challenger پژوهشی Causal SSM', role: 'research-shadow causal state-space training', description: 'مدل فضای حالت علّی بومی پروژه را روی همان توالی دقیق ۶۴گامی، split زمانی و Headهای fast-profit آموزش می‌دهد؛ این مدل Mamba رسمی نیست و اختیار سفارش ندارد.', inputs: ['64-step causal sequence', '5m/15m/30m labels', 'fast-profit auxiliary targets'], outputs: ['Causal SSM candidate bundle', 'OOS/stress metrics', 'research-only artifact'] },
  { id: 'unified_causal_ssm_inference', label: 'نظر زندهٔ Causal SSM', role: 'research-shadow state-space inference', description: 'نظر Causal SSM و Headهای سرعت سود آن را با قرارداد دقیق و fail-closed ثبت می‌کند تا بعداً با Outcome واقعی سنجیده شود؛ اختیار اجرای مستقل آن صفر است و رأی محدود دمو فقط پس از شواهد بالغ، هم‌قرارداد و مثبت مجاز می‌شود.', inputs: ['latest exact 64-step sequence', 'complete Causal SSM bundle'], outputs: ['auditable SSM opinion', 'fast-profit auxiliary forecast', 'bounded demo advisory evidence'] },
  { id: 'unified_market_inference', label: 'هماهنگ‌کننده چندتایم‌فریم', role: 'adaptive abstain-first decision', description: 'Head پنج‌دقیقه‌ای را Trigger، پانزده‌دقیقه‌ای را Setup و سی‌دقیقه‌ای را Regime می‌بیند؛ وزن‌ها فقط با بازخورد بالغ و تازه، به‌شکل محدود و قابل‌ردیابی تطبیق می‌یابند و خبر عددی، هزینه و edge همچنان گیت مستقل دارند.', inputs: ['shared market state', '5m/15m/30m heads', 'mature feedback', 'numeric calendar'], outputs: ['coordinated decision', 'adaptive router weights', 'reasons and edge'] },
  { id: 'orchestrator', label: 'هماهنگ‌کنندهٔ Worker', role: 'زمان‌بندی و کنترل منابع', description: 'چرخه‌های خبر، داده، آموزش، inference و خروج را در حالت کم‌حافظه صفی اجرا می‌کند.', inputs: ['env', 'service health'], outputs: ['task schedule', 'resource gate'] },
  { id: 'fast_scalp_training', label: 'آموزش Fast Scalp M1', role: 'مدل‌سازی cost-aware', description: 'از کندل‌های M1 و تیک‌های پنج ثانیهٔ اول هر دقیقه برچسب می‌سازد و مدل entry_decision را با split زمانی آموزش می‌دهد.', inputs: ['M1 OHLCV', 'opening ticks', 'spread/slippage'], outputs: ['model version', 'quality metrics'] },
  { id: 'fast_scalp_inference', label: 'Fast Scalp Inference', role: 'پیش‌بینی باقیماندهٔ دقیقه', description: 'هر دقیقه پیش‌بینی Shadow می‌سازد؛ کاندید محدود فقط روی Demo و پس از گیت مدل، هزینه، خبر و ریسک می‌تواند معاملهٔ اکتشافی بفرستد.', inputs: ['opening ticks', 'M1 history', 'news blackout'], outputs: ['prediction', 'demo candidate signal', 'labeled feedback'] },
  { id: 'fast_scalp_exit', label: 'مدیر خروج و یادگیری مسیر سود', role: 'کنترل عمر معامله و Shadow telemetry', description: 'پوزیشن‌های Demo مدیریت‌شده را تا SL/TP یا سقف زمانی دنبال می‌کند و در هر Mark، MFE، MAE و میزان پس‌دادن سود را ذخیره می‌کند؛ فعال‌سازی خروج یادگرفته‌شده فقط پس از آزمون معتبر انجام می‌شود.', inputs: ['MT5 Demo positions', 'current price/PnL', 'time stop'], outputs: ['MFE/MAE/giveback history', 'close request', 'realized PnL'] },
  { id: 'market_sync', label: 'همگام‌سازی بازار', role: 'دریافت داده', description: 'دادهٔ MT5 را به‌صورت incremental در MongoDB ذخیره می‌کند و از بازسازی غیرضروری feature history جلوگیری می‌کند.', inputs: ['MT5 candles'], outputs: ['market candles', 'technical tail'] },
  { id: 'market_data_gap_repair', label: 'ترمیم شکاف تاریخ بازار', role: 'bounded broker-history repair', description: 'روزانه فهرست واقعی کندل‌های بستهٔ اخیر را از MT5 می‌گیرد و فقط شکاف‌های واقعی را idempotent ترمیم می‌کند؛ تعطیلی بازار را کندل جعلی نمی‌سازد و سفارشی ارسال نمی‌کند.', inputs: ['closed broker candle pages', 'Mongo candle coverage', 'disk guard'], outputs: ['repaired candle coverage', 'durable audit snapshot', 'zero execution authority'] },
  { id: 'market_data_deep_backfill', label: 'تکمیل عمیق تاریخ بازار', role: 'bounded resumable archival backfill', description: 'تاریخ واقعی کندل‌های بستهٔ MT5 را با Cursor زمانی و Checkpoint اتمیک، هر بار فقط در چند صفحهٔ محدود و زیر صف سنگین سری تکمیل می‌کند؛ Upsert تکرارپذیر است، Disk Guard دارد و هیچ اختیار سفارشی ندارد.', inputs: ['closed MT5 candle pages', 'durable page/timestamp cursor', 'disk guard'], outputs: ['deeper historical coverage', 'deferred feature rebuild', 'zero execution authority'] },
  { id: 'news_collector', label: 'جمع‌آوری خبر', role: 'فاندامنتال', description: 'RSS/GDELT و منابع مجاز را جمع می‌کند و خوشه‌بندی و تحلیل فارسی را به pipeline می‌دهد.', inputs: ['RSS', 'GDELT', 'scraper policy'], outputs: ['news clusters'] },
  { id: 'economic_calendar', label: 'تقویم اقتصادی', role: 'فاندامنتال', description: 'تقویم اقتصادی را مستقل و با تناوب کوتاه همگام می‌کند تا blackout و actualهای جدید منتظر چرخه خبر نمانند.', inputs: ['Forex Factory calendar', 'point-in-time observations'], outputs: ['calendar vintages', 'blackout events'] },
  { id: 'technical_inference', label: 'مدل تکنیکال استاندارد', role: 'shadow inference', description: 'مدل‌های جهت‌گیری استاندارد را روی تایم‌فریم‌های پژوهشی اجرا می‌کند و تا عبور از گیت approval معامله نمی‌فرستد.', inputs: ['M15/H1 features'], outputs: ['direction prediction'] },
  { id: 'model_feedback', label: 'بازخورد مدل', role: 'ارزیابی پس از وقوع', description: 'پیش‌بینی‌های بالغ‌شده را با قیمت واقعی برچسب می‌زند و hit-rate و بازده خالص را به‌روزرسانی می‌کند.', inputs: ['predictions', 'closed candles'], outputs: ['feedback metrics'] },
  { id: 'unified_learning_canary_analysis', label: 'تحلیل تجربهٔ دمو برای هر نماد', role: 'per-symbol causal entry/outcome research', description: 'معاملات بسته‌شدهٔ Demo را برای هر نماد جدا تحلیل می‌کند؛ Full-TP، استاپ اولیه و انواع Trailing را تفکیک می‌کند و با کندل‌های M1 بسته‌شده ورود فوری، صبر یک کندل، Sweep/Reclaim و تأیید جهت را به‌صورت علّی و پس از هزینه مقایسه می‌کند. خروجی فقط فرضیهٔ نسخه‌بندی‌شده است و تعداد معاملات، وزن یا اختیار معامله را تغییر نمی‌دهد.', inputs: ['exact v7/242 canary experiences', 'immutable broker exit reason and stop geometry', 'strict PIT closed M1 candles', 'per-symbol lineage'], outputs: ['per-symbol outcome and post-stop continuation diagnostics', 'causal entry-variant replay', 'stable/emerging/fading feature hypotheses', 'zero promotion/execution authority'] },
  { id: 'entry_quality_shadow_challenger', label: 'رقیب Shadow کیفیت نقطهٔ ورود', role: 'per-symbol and per-session causal entry-timing challenger', description: 'جهت مدل اصلی را ثابت نگه می‌دارد و ورود فوری، صبر یک کندل بسته، تأیید جهت و proxy محدود Sweep/Reclaim تا سه کندل را روی همان decision key مقایسه می‌کند؛ این proxy ادعای Pullback ساختاری کامل ندارد. Stage-A، Vision، هزینهٔ واقعی R و نسبت فاصلهٔ استاپ به اسپرد فقط با lineage دقیق وارد ارزیابی می‌شوند؛ هیچ معاملهٔ دمو حذف یا تغییر داده نمی‌شود.', inputs: ['exact v7/242 canary experiences', 'causal entry replay', 'Stage-A impulse evidence', 'Vision evidence', 'transaction cost R and exact stop/spread geometry'], outputs: ['per-symbol/session paired arm ranking', 'locked 95% confidence and PF gates', 'zero direction/order/risk authority'] },
  { id: 'trade_path_quality_shadow', label: 'کیفیت مسیر و تشخیص معاملهٔ فرسایشی', role: 'mature post-trade path-quality shadow classifier', description: 'پس از بسته‌شدن معامله، بیشترین سود و زیان شناور، زمان زیر آب، سرعت رسیدن به سود، نوسان رفت‌وبرگشتی، سکون و کارایی مسیر را از نمونه‌های ثبت‌شده تحلیل می‌کند. برچسب مسیر فقط بعد از بلوغ ساخته می‌شود و مدل ورود برای هر نماد، سشن و جهت BUY/SELL جداست؛ فعلاً هیچ اختیار رد معامله یا تغییر آستانه ندارد.', inputs: ['mature closed Demo outcomes', 'persisted minute path observations', 'MFE/MAE and peak/trough PnL', 'exact entry-state symbol/session/direction'], outputs: ['per-symbol/session/direction grind classifier evidence', 'path-quality coverage and exclusions', 'zero execution authority'] },
  { id: 'past_trade_memory_shadow', label: 'حافظهٔ تجربیات معاملات گذشته', role: 'bounded causal prior-trade memory shadow', description: 'نتیجه و کیفیت مسیر معاملات بالغ قبلی را برای هر نماد، جهت و سشن به حافظهٔ نسخه‌بندی‌شده و محدود تبدیل می‌کند تا بفهمیم کدام شرایط بارها به حرکت تمیز، فرسایش، فشار منفی یا پس‌دادن سود منتهی شده‌اند. این حافظه تا عبور از ارزیابی زمانی و شواهد زنده فقط تشخیصی است و رأی اجرایی ندارد.', inputs: ['exact v7/242 entry snapshot', 'mature causal outcome', 'trade-path-quality labels', 'symbol/session/direction history'], outputs: ['bounded per-symbol/session/direction memory', 'reliable/unreliable cohort summaries', 'zero direction/order/risk authority'] },
  { id: 'exit_policy_learning', label: 'یادگیری خروج و حفظ سود', role: 'profit-protection shadow learner', description: 'در هر کندل MFE/MAE، سود پس‌داده‌شده، مومنتوم، اسپرد، خبر و تقویم را ثبت می‌کند؛ همه کندل‌های یک معامله را در یک گروه زمانی نگه می‌دارد و سیاست خروج را فقط به‌صورت Shadow با purged walk-forward ارزیابی می‌کند.', inputs: ['paper positions', 'closed M1 candles', 'entry factor snapshot', 'news/calendar context'], outputs: ['exit observations', 'exit-now/hold labels', 'shadow exit model'] },
  { id: 'momentum_thesis_exit_shadow', label: 'ناظر مومنتوم و سلامت تحلیل معامله', role: 'open-position thesis-health shadow evaluator', description: 'هر کندل بسته‌شدهٔ معاملهٔ باز را با R، MFE/MAE، Giveback، مومنتوم و شتاب، Sweep و واگرایی حجم، جریان تیک، هزینه و state دقیق ۲۴۲ ویژگی بررسی می‌کند. خروجی hold/tighten/close فقط یک نظر پژوهشی است؛ استاپ، سفارش، جهت و حجم معامله را تغییر نمی‌دهد.', inputs: ['broker Demo position marks', 'closed M1 microstructure', 'exact current unified v7 state', 'tick dynamics and complete cost estimate'], outputs: ['versioned thesis-health opinion', 'per-symbol beneficial/harmful replay metrics', 'zero execution and automatic activation authority'] },
  { id: 'foundation_model', label: 'Foundation Model Shadow', role: 'آزمایش پژوهشی', description: 'مدل پیش‌آموزش‌دیدهٔ سری زمانی را فقط در shadow اجرا می‌کند و اجازهٔ اجرای مستقیم سفارش ندارد.', inputs: ['market series'], outputs: ['shadow forecast'] },
  { id: 'foundation_historical_evaluation', label: 'ارزیابی تاریخی Foundation', role: 'causal rolling-origin diagnostic', description: 'Chronos، Kronos و Providerهای Foundation موجود را روی مبدأهای قدیمی و تازهٔ M15 با آیندهٔ نگه‌داشته‌شده ارزیابی می‌کند؛ نتایج صرفاً تشخیصی‌اند و بدون بازخورد زنده وزن Router یا اختیار سفارش نمی‌گیرند.', inputs: ['closed historical M15 origins', 'held-out future candles', 'spread/cost', 'local pretrained checkpoint'], outputs: ['direction/return metrics', 'MAE versus zero-return baseline', 'Brier and interval coverage', 'non-promotional Shadow snapshot'] },
  { id: 'specialist_shadow', label: 'هماهنگ‌کنندهٔ متخصص‌های Shadow', role: 'serial specialist research coordinator', description: 'Diffusion، Cross-Asset GNN و Candlestick Tiny-ViT را نمادبه‌نماد زیر صف سنگین سری اجرا می‌کند، snapshot اتمیک می‌سازد و فقط Predictionهای عبوری از گیت افزایشی OOS را وارد دفتر بازخورد می‌کند.', inputs: ['independent historical/current M1 windows', 'exact Unified first-passage supervision', 'transaction cost', 'real Level-2 readiness'], outputs: ['specialist-shadow snapshot', 'OOS evidence', 'maturity-feedback candidates'] },
  { id: 'specialist_current_inference', label: 'نظر زندهٔ متخصص‌های Shadow', role: 'exact-current portable specialist inference', description: 'Artifact عددی و checksumدار Diffusion، GNN و Vision را بدون Fit دوباره روی کندل بستهٔ دقیق فعلی اجرا می‌کند؛ فقط قرارداد پنج‌دقیقه‌ای هم‌ساعت و هم‌هزینه با Coordinator ثبت می‌شود و هیچ اختیار سفارش مستقلی ندارد.', inputs: ['locked-OOS-gated portable artifacts', 'latest closed M1 candles', 'exact decision/fill/cost contract'], outputs: ['same-modelVersion current opinions', 'maturity feedback candidates', 'zero execution authority'] },
  { id: 'specialist_diffusion_scenarios', label: 'متخصص سناریوی Diffusion', role: 'probabilistic five-minute path shadow expert', description: 'روی چهار پنجرهٔ مستقل M1 سناریوی احتمالاتی پنج‌دقیقه‌ای می‌سازد و MAE، CRPS و پوشش بازه را در Locked OOS با bootstrap تاریخی مقایسه می‌کند؛ اختیار سفارش ندارد.', inputs: ['closed M1 returns', 'four causal replay windows', 'spread/cost'], outputs: ['path quantiles', 'scenario OOS metrics', 'Shadow prediction or blocker'] },
  { id: 'specialist_cross_asset_gnn', label: 'متخصص گراف بین‌دارایی', role: 'point-in-time cross-asset graph shadow expert', description: 'دارایی‌ها را فقط روی timestampهای بسته‌شدهٔ مشترک هم‌تراز می‌کند، adjacency را فقط از Train می‌سازد و SGC/Ridge را در برابر baseline تک‌دارایی روی Locked OOS می‌سنجد.', inputs: ['synchronized multi-asset M1 closes', 'train-only adjacency', 'cost'], outputs: ['cross-asset Shadow opinion', 'paired OOS delta', 'lineage/checksum'] },
  { id: 'specialist_candlestick_vision', label: 'متخصص بینایی کندلی Tiny-ViT', role: 'causal trainable candlestick vision shadow expert', description: 'برای هر نماد از ۶۴ کندل بسته‌شده raster سه‌کانالهٔ OHLCV می‌سازد؛ علاوه بر Head جهت، رخدادهای شارپ ۲ تا ۵ کندلی را با مرجع ATR/حجمِ کاملاً قبل از رخداد استخراج و نتیجهٔ بالغ پنج‌دقیقه‌ای continuation/reversal/trap/stalled را پژوهشی یاد می‌گیرد. Context دقیق v7/242 و نظرهای prequential همان clock فقط برای association ممیزی می‌شوند و هرگز نشت آینده یا مجوز معامله نمی‌سازند.', inputs: ['closed M1 OHLCV', 'exact v7/242 singleton supervision', 'mature sharp-move outcomes', 'bounded historical model-opinion associations', 'historical per-row cost'], outputs: ['vision Shadow opinion', 'sharp continuation/reversal/trap research', 'named-pattern explanation', 'paired OOS delta', 'lineage/checksum'] },
  { id: 'specialist_tlob_lit', label: 'اعتبارسنج TLOB/LiT', role: 'true-Level-2 readiness gate', description: 'فقط depth چندسطحی واقعی و توالی‌دار را می‌پذیرد؛ کندل، tick-count یا top-of-book را جای دفتر سفارش جعل نمی‌کند و تا فراهم‌شدن Level-2 مدل را Block نگه می‌دارد.', inputs: ['true multi-level order-book snapshots'], outputs: ['readiness/block reason', 'zero execution authority'] },
  { id: 'historical_fast_opportunity_census', label: 'سرشماری تاریخی فرصت سریع', role: 'point-in-time fast-profit census', description: 'کل تاریخ ذخیره‌شدهٔ بالغ را صفحه‌به‌صفحه و با asOf ثابت برای رسیدن سریع به 1R/1.5R/2R، سرعت سود، MFE/MAE، سشن و رژیم خلاصه می‌کند؛ ردیف خام نگه نمی‌دارد و خودِ Snapshot مدل را Fit نمی‌کند.', inputs: ['stored M1 candles', 'five-bar matured outcomes', 'spread/cost'], outputs: ['durable aggregate census', 'coverage watermark', 'fast-profit charts'] },
  { id: 'risk_guard', label: 'Risk Guard', role: 'گیت اجرای سفارش', description: 'اسپرد، سن داده، خبر، تعداد معاملات، drawdown و وضعیت approval را پیش از MT5 بررسی می‌کند.', inputs: ['signal', 'account snapshot'], outputs: ['allow/block decision'] },
  { id: 'telegram_reporter', label: 'گزارش‌گر تلگرام', role: 'اطلاع‌رسانی', description: 'وضعیت سیستم، سیگنال، خبر، آموزش و معاملات را با دکمه‌های فارسی گزارش می‌دهد.', inputs: ['API reports'], outputs: ['Telegram messages'] },
  { id: 'rl_training', label: 'آموزش RL مشترک Unified', role: 'PPO advisory meta-policy', description: 'PPO را روی state یک‌دقیقه‌ای ۲۴۲ویژگی و symbol-aware Unified و episodeهای پیوستهٔ تاریخی/تازه آموزش می‌دهد؛ نتیجهٔ واقعی Demo، MFE، MAE، giveback و هزینه وارد reward می‌شوند و Selection، Locked Holdout و Stress مستقل‌اند.', inputs: ['Unified M1 state (242 features)', 'closed Demo outcomes', 'spread/slippage', 'MFE/MAE/giveback'], outputs: ['advisory RL opinion', 'locked-holdout metrics', 'shadow-feedback weight'] },
  { id: 'rl_demo_trader', label: 'معامله‌گر RL دمو', role: 'demo-only adaptive execution', description: 'سیاست ارزیابی‌شده را روی حساب دمو به target long/short/flat تبدیل می‌کند و در حساب Live به‌طور سخت مسدود است.', inputs: ['evaluated policy', 'live M15 state', 'risk snapshot'], outputs: ['demo action', 'order/close result'] },
]).map((definition) => {
  // These lanes remain visible for comparison, but the unified coordinator
  // is the only future execution authority during the redesign.
  if (definition.id === 'fast_scalp_inference') return { ...definition, description: 'Shadow benchmark only. It records opening-aware M1 predictions and feedback; the legacy order path is hard-locked.' };
  if (definition.id === 'fast_scalp_exit') return { ...definition, description: 'Observes legacy positions for reconciliation. It does not force an end-of-minute exit.' };
  if (definition.id === 'rl_training') return {
    ...definition,
    label: 'آموزش RL مشترک Unified',
    role: 'PPO advisory meta-policy',
    description: 'روی همان state یک‌دقیقه‌ای ۲۴۲ویژگی و symbol-aware Unified و نتایج واقعی ورود، خروج، MFE، MAE و giveback آموزش می‌بیند؛ گیت OOS و Shadow تعیین می‌کند چه زمانی با وزن محدود وارد تصمیم واحد شود.',
    inputs: ['Unified M1 state (242 features)', 'closed Demo outcomes', 'spread/slippage', 'MFE/MAE/giveback'],
    outputs: ['advisory RL opinion', 'quality metrics', 'shadow-feedback weight']
  };
  if (definition.id === 'rl_demo_trader') return { ...definition, description: 'Disabled order loop during redesign. PPO/DQN continues in research and evaluation only.' };
  return definition;
});

export class AgentHeartbeatDto {
  @IsString() @Matches(/^[a-z0-9._-]+$/i) @MaxLength(80) agentId!: string;
  @IsOptional() @IsIn(['offline', 'idle', 'running', 'waiting', 'healthy', 'blocked', 'error', 'disabled']) status?: Exclude<AgentLifecycle, 'stale'>;
  @IsOptional() @IsString() @MaxLength(120) phase?: string;
  @IsOptional() @IsString() @MaxLength(500) detail?: string;
  @IsOptional() @IsString() @MaxLength(500) error?: string;
  @IsOptional() @IsNumber() @Min(0) @Max(100) progress?: number;
  @IsOptional() @IsString() @MaxLength(160) runId?: string;
  @IsOptional() @IsNumber() @Min(0) pid?: number;
  @IsOptional() @IsArray() @IsString({ each: true }) @MaxLength(20, { each: true }) symbols?: string[];
  @IsOptional() @IsObject() metrics?: Record<string, unknown>;
}

const primitive = (value: unknown): value is string | number | boolean =>
  (typeof value === 'string' && value.length <= 180) || (typeof value === 'number' && Number.isFinite(value)) || typeof value === 'boolean';
const cleanMetrics = (value: unknown): Record<string, string | number | boolean> => {
  if (!value || typeof value !== 'object') return {};
  return Object.fromEntries(Object.entries(value as Record<string, unknown>).slice(0, 24).filter(([, item]) => primitive(item))) as Record<string, string | number | boolean>;
};
const activationState = (agent: Pick<AgentRecord, 'phase' | 'status'>): AgentActivationState => {
  if (agent.phase === 'legacy_lane_locked') return 'superseded';
  if (agent.phase === 'disabled_by_config' || agent.status === 'disabled') return 'disabled_by_config';
  return 'enabled';
};
const activityState = (agent: Pick<AgentRecord, 'status'>, activation: AgentActivationState): AgentActivityState => {
  if (activation !== 'enabled') return 'inactive';
  if (agent.status === 'running') return 'running';
  if (agent.status === 'waiting') return 'waiting';
  if (agent.status === 'blocked') return 'blocked';
  if (agent.status === 'error') return 'error';
  return 'idle';
};

@Injectable()
export class AgentMonitorService {
  private readonly records = new Map<string, AgentRecord>();

  constructor() {
    const now = new Date().toISOString();
    for (const definition of definitions) {
      this.records.set(definition.id, {
        ...definition,
        status: 'offline', phase: 'waiting_for_heartbeat', detail: 'در انتظار heartbeat سرویس', error: null,
        progress: null, runId: null, pid: null, symbols: [], metrics: {}, startedAt: null, finishedAt: null,
        lastHeartbeatAt: null, updatedAt: now
      });
    }
  }

  heartbeat(dto: AgentHeartbeatDto): AgentRecord {
    const now = new Date().toISOString();
    const previous = this.records.get(dto.agentId);
    const definition = previous ?? { id: dto.agentId, label: dto.agentId, role: 'dynamic agent', description: 'ایجنتی که توسط Worker ثبت شده است.', inputs: [], outputs: [] };
    const status = dto.status ?? previous?.status ?? 'idle';
    const nextRunId = dto.runId === undefined ? (previous?.runId ?? null) : dto.runId || null;
    const enteredRunning = status === 'running'
      && (previous?.status !== 'running' || (nextRunId !== null && nextRunId !== previous?.runId));
    const leftRunning = status !== 'running' && previous?.status === 'running';
    const next: AgentRecord = {
      ...definition, status, phase: dto.phase ?? previous?.phase ?? 'idle', detail: dto.detail ?? previous?.detail ?? '',
      error: dto.error === undefined ? (previous?.error ?? null) : dto.error || null,
      progress: dto.progress === undefined ? (previous?.progress ?? null) : dto.progress,
      runId: nextRunId,
      pid: dto.pid === undefined ? (previous?.pid ?? null) : dto.pid,
      symbols: dto.symbols ?? previous?.symbols ?? [], metrics: dto.metrics ? cleanMetrics(dto.metrics) : (previous?.metrics ?? {}),
      startedAt: enteredRunning ? now : (previous?.startedAt ?? null),
      finishedAt: enteredRunning ? null : leftRunning ? now : (previous?.finishedAt ?? null),
      lastHeartbeatAt: now, updatedAt: now
    };
    this.records.set(dto.agentId, next);
    return next;
  }

  status(): AgentStatusSnapshot {
    const now = Date.now();
    const agents: AgentStatusRecord[] = [...this.records.values()].map((agent) => {
      const heartbeatAt = agent.lastHeartbeatAt ? new Date(agent.lastHeartbeatAt).getTime() : 0;
      const heartbeatState: AgentHeartbeatState = heartbeatAt <= 0
        ? 'offline'
        : now - heartbeatAt > 25_000
          ? 'stale'
          : 'alive';
      const activation = activationState(agent);
      return {
        ...agent,
        status: heartbeatState === 'stale' ? 'stale' : agent.status,
        heartbeatState,
        heartbeatAlive: heartbeatState === 'alive',
        activationState: activation,
        activityState: activityState(agent, activation),
        enabled: activation === 'enabled',
        supersededBy: activation === 'superseded' ? 'unified_market_inference' : null
      };
    });
    const counts = agents.reduce<Record<string, number>>((accumulator, agent) => { accumulator[agent.status] = (accumulator[agent.status] ?? 0) + 1; return accumulator; }, {});
    const heartbeatAlive = agents.filter((agent) => agent.heartbeatState === 'alive').length;
    const summary: AgentStatusSummary = {
      total: agents.length,
      counts,
      heartbeatAlive,
      enabled: agents.filter((agent) => agent.activationState === 'enabled').length,
      running: agents.filter((agent) => agent.heartbeatAlive && agent.activityState === 'running').length,
      waiting: agents.filter((agent) => agent.heartbeatAlive && agent.activityState === 'waiting').length,
      blocked: agents.filter((agent) => agent.heartbeatAlive && agent.activityState === 'blocked').length,
      superseded: agents.filter((agent) => agent.activationState === 'superseded').length,
      disabledByConfig: agents.filter((agent) => agent.activationState === 'disabled_by_config').length,
      stale: agents.filter((agent) => agent.heartbeatState === 'stale').length,
      offline: agents.filter((agent) => agent.heartbeatState === 'offline').length,
      errors: agents.filter((agent) => agent.heartbeatState === 'stale' || agent.activityState === 'error').length,
      online: heartbeatAlive
    };
    return { generatedAt: new Date().toISOString(), agents, summary };
  }
}

@Controller('agents')
export class AgentMonitorController {
  constructor(private readonly monitor: AgentMonitorService, private readonly config: ConfigService) {}
  @Get('status') getStatus(): AgentStatusSnapshot { return this.monitor.status(); }
  @Post('heartbeat') heartbeat(@Body() dto: AgentHeartbeatDto, @Headers('x-internal-secret') secret?: string): Record<string, unknown> {
    const expected = String(this.config.get('API_INTERNAL_SECRET') ?? '');
    const left = Buffer.from(String(secret ?? '')); const right = Buffer.from(expected);
    if (!expected || left.length !== right.length || !timingSafeEqual(left, right)) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
    return { accepted: true, agent: this.monitor.heartbeat(dto) };
  }
}

@Module({ controllers: [AgentMonitorController], providers: [AgentMonitorService], exports: [AgentMonitorService] })
export class AgentsModule {}
