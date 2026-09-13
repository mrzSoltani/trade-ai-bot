export type RuntimeSettingGroup = 'risk' | 'unified_demo' | 'fast_demo' | 'rl_demo' | 'learning';
export type RuntimeSettingKind = 'number' | 'integer' | 'boolean';
export type RuntimeSettingRiskDirection = 'higher' | 'lower' | 'enable' | 'neutral';
export type RuntimeSettingApplyTarget = 'api' | 'trading_engine' | 'workers';

export type RuntimeSettingDefinition = {
  key: string;
  env: string;
  labelFa: string;
  descriptionFa: string;
  group: RuntimeSettingGroup;
  kind: RuntimeSettingKind;
  unit: 'percent' | 'r_multiple' | 'count' | 'seconds' | 'minutes' | 'boolean';
  min?: number;
  max?: number;
  step?: number;
  riskDirection: RuntimeSettingRiskDirection;
  demoOnly?: boolean;
  targets: RuntimeSettingApplyTarget[];
};

export const runtimeSettingDefinitions: RuntimeSettingDefinition[] = [
  { key: 'unifiedMarketTrainingAutoRun', env: 'UNIFIED_MARKET_TRAINING_AUTO_RUN', labelFa: 'آموزش خودکار مدل یکپارچه', descriptionFa: 'بازآموزی هماهنگ headهای ۵، ۱۵ و ۳۰ دقیقه روی state مشترک و قرارداد حداقل 2R.', group: 'learning', kind: 'boolean', unit: 'boolean', riskDirection: 'neutral', targets: ['workers'] },
  { key: 'unifiedMarketTrainingIntervalSeconds', env: 'UNIFIED_MARKET_TRAINING_INTERVAL_SECONDS', labelFa: 'فاصله آموزش مدل یکپارچه', descriptionFa: 'حداقل فاصله بین دو آموزش کامل bundle چندافقی.', group: 'learning', kind: 'integer', unit: 'seconds', min: 1800, max: 604800, step: 1800, riskDirection: 'neutral', targets: ['workers'] },
  { key: 'unifiedRouterMinActiveSamples', env: 'UNIFIED_ROUTER_MIN_ACTIVE_SAMPLES', labelFa: 'حداقل شواهد Router', descriptionFa: 'حداقل پیش‌بینی جهت‌دار بالغ و تازه برای تغییر وزن یک افق؛ داده کمتر باعث بازگشت به وزن پایه می‌شود.', group: 'learning', kind: 'integer', unit: 'count', min: 5, max: 1000, step: 5, riskDirection: 'neutral', targets: ['workers'] },
  { key: 'unifiedRouterFixedShare', env: 'UNIFIED_ROUTER_FIXED_SHARE', labelFa: 'سهم ثابت Router', descriptionFa: 'سهم محافظتی وزن پایه که از تسلط یک افق با موفقیت موقت جلوگیری می‌کند.', group: 'learning', kind: 'number', unit: 'percent', min: 0, max: .5, step: .05, riskDirection: 'neutral', targets: ['workers'] },
  { key: 'unifiedRouterMinimumWeight', env: 'UNIFIED_ROUTER_MIN_WEIGHT', labelFa: 'کف وزن هر افق', descriptionFa: 'حداقل سهم هر Head در ترکیب تطبیقی تا تنوع زمانی حذف نشود.', group: 'learning', kind: 'number', unit: 'percent', min: 0, max: .25, step: .01, riskDirection: 'neutral', targets: ['workers'] },
  { key: 'unifiedExpertBlendEnabled', env: 'UNIFIED_EXPERT_BLEND_ENABLED', labelFa: 'اثر کنترل‌شده مدل‌های متخصص', descriptionFa: 'رأی مدل‌های متخصص را فقط پس از شواهد بالغ، هم‌قرارداد و مثبت روی حساب Demo وارد Coordinator می‌کند؛ هیچ متخصصی مجوز مستقل سفارش ندارد.', group: 'learning', kind: 'boolean', unit: 'boolean', riskDirection: 'neutral', demoOnly: true, targets: ['workers'] },
  { key: 'unifiedExpertBlendMaxWeight', env: 'UNIFIED_EXPERT_BLEND_MAX_WEIGHT', labelFa: 'سقف وزن مدل‌های متخصص', descriptionFa: 'حداکثر سهم مجموع متخصص‌های واجد شرایط در تصمیم Demo؛ Coordinator اصلی حداقل ۸۵ درصد اختیار را نگه می‌دارد.', group: 'learning', kind: 'number', unit: 'percent', min: 0, max: .15, step: .01, riskDirection: 'neutral', demoOnly: true, targets: ['workers'] },
  { key: 'unifiedFactorCalibratorEnabled', env: 'UNIFIED_FACTOR_CALIBRATOR_ENABLED', labelFa: 'وزن‌دهی تدریجی عوامل', descriptionFa: 'اثر محدود عوامل ورود، حجم، جلسه و رابطه جفت‌ارزها را فقط پس از شواهد بالغ همان جلسه فعال می‌کند.', group: 'learning', kind: 'boolean', unit: 'boolean', riskDirection: 'neutral', targets: ['workers'] },
  { key: 'unifiedFactorCalibratorMinSamples', env: 'UNIFIED_FACTOR_CALIBRATOR_MIN_SAMPLES', labelFa: 'حداقل معامله برای وزن‌دهی عوامل', descriptionFa: 'کمتر از این تعداد معامله بسته‌شده در همان جلسه، وزن پارامترها تغییر نمی‌کند.', group: 'learning', kind: 'integer', unit: 'count', min: 100, max: 5000, step: 50, riskDirection: 'neutral', targets: ['workers'] },
  { key: 'unifiedFactorCalibratorMinDays', env: 'UNIFIED_FACTOR_CALIBRATOR_MIN_DAYS', labelFa: 'حداقل روز مستقل عوامل', descriptionFa: 'شواهد باید روی چند روز مستقل پخش شده باشند تا یک روز خوش‌شانس باعث تغییر وزن نشود.', group: 'learning', kind: 'integer', unit: 'count', min: 5, max: 120, step: 1, riskDirection: 'neutral', targets: ['workers'] },
  { key: 'unifiedFactorCalibratorMaxShift', env: 'UNIFIED_FACTOR_CALIBRATOR_MAX_SHIFT', labelFa: 'حداکثر جابه‌جایی رأی عوامل', descriptionFa: 'سقف تغییر احتمال شرطی Buy/Sell توسط کالیبراتور؛ جرم کل معامله و No-trade را تغییر نمی‌دهد.', group: 'learning', kind: 'number', unit: 'percent', min: 0, max: .10, step: .005, riskDirection: 'neutral', targets: ['workers'] },
  { key: 'unifiedCandidateDemoExecutionEnabled', env: 'UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED', labelFa: 'اجرای Unified Candidate روی Demo', descriptionFa: 'کلید عملیاتی Lane فعال فقط پس از فعال‌بودن قفل معماری، Demo بودن تنظیمات و حساب واقعی MT5، خاموش بودن Live و عبور همه گیت‌های عادی.', group: 'unified_demo', kind: 'boolean', unit: 'boolean', riskDirection: 'enable', demoOnly: true, targets: ['api', 'trading_engine', 'workers'] },
  { key: 'unifiedCandidateDemoAllowRejectedExploration', env: 'UNIFIED_CANDIDATE_DEMO_ALLOW_REJECTED_EXPLORATION', labelFa: 'Legacy: مدل ردشده فقط Shadow', descriptionFa: 'این کلید فقط برای سازگاری تنظیمات قدیمی نگه داشته شده و هیچ اختیار اجرایی ندارد؛ مدل ردشده در Worker، API و مرز MT5 همیشه مسدود است.', group: 'unified_demo', kind: 'boolean', unit: 'boolean', riskDirection: 'neutral', demoOnly: true, targets: ['api', 'trading_engine', 'workers'] },
  { key: 'unifiedCandidateDemoMinSignalConfidence', env: 'UNIFIED_CANDIDATE_DEMO_MIN_SIGNAL_CONFIDENCE', labelFa: 'حداقل اطمینان سیگنال Unified Demo', descriptionFa: 'کف probability تصمیم جهت‌دار پیش از ورود به Risk Guard؛ کاهش آن ریسک اکتشاف را بیشتر می‌کند.', group: 'unified_demo', kind: 'number', unit: 'percent', min: 0, max: .95, step: .01, riskDirection: 'lower', demoOnly: true, targets: ['api', 'workers'] },
  { key: 'unifiedCandidateDemoMinTradeConfidence', env: 'UNIFIED_CANDIDATE_DEMO_MIN_TRADE_CONFIDENCE', labelFa: 'حداقل اطمینان معامله Unified Demo', descriptionFa: 'کف confidence در Risk Guard و مرز MT5 برای Lane فعال Unified Candidate.', group: 'unified_demo', kind: 'number', unit: 'percent', min: 0, max: .95, step: .01, riskDirection: 'lower', demoOnly: true, targets: ['api', 'trading_engine', 'workers'] },
  { key: 'unifiedCandidateDemoMinEdgeR', env: 'UNIFIED_CANDIDATE_DEMO_MIN_EDGE_R', labelFa: 'حداقل امید ریاضی Unified Demo', descriptionFa: 'حداقل edge خالص برحسب R پس از هزینه اجرا؛ مقدار منفی مجاز نیست و این کنترل گیت هزینه را حذف نمی‌کند.', group: 'unified_demo', kind: 'number', unit: 'r_multiple', min: 0, max: 5, step: .01, riskDirection: 'lower', demoOnly: true, targets: ['workers'] },
  { key: 'unifiedCandidateDemoMaxTradesPerDay', env: 'UNIFIED_CANDIDATE_DEMO_MAX_TRADES_PER_DAY', labelFa: 'سقف معاملات روزانه Unified Demo', descriptionFa: 'سقف مستقل و غیرقابل‌افزایش بیش از ۳ معامله در روز؛ تاریخچه تغییرناپذیر کارگزار منبع شمارش است.', group: 'unified_demo', kind: 'integer', unit: 'count', min: 1, max: 3, step: 1, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'unifiedCandidateDemoMaxOpenPositions', env: 'UNIFIED_CANDIDATE_DEMO_MAX_OPEN_POSITIONS', labelFa: 'سقف پوزیشن باز Unified Demo', descriptionFa: 'حداکثر یک پوزیشن هم‌زمان برای Unified Candidate؛ پنل فقط می‌تواند این حد را سخت‌تر کند.', group: 'unified_demo', kind: 'integer', unit: 'count', min: 1, max: 1, step: 1, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'unifiedCandidateDemoMaxConsecutiveLosses', env: 'UNIFIED_CANDIDATE_DEMO_MAX_CONSECUTIVE_LOSSES', labelFa: 'سقف باخت متوالی Unified Demo', descriptionFa: 'حد توقف غیرقابل‌افزایش بیش از سه باخت متوالی؛ Reset شواهد خام را پاک نمی‌کند.', group: 'unified_demo', kind: 'integer', unit: 'count', min: 1, max: 3, step: 1, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'unifiedCandidateDemoLossStreakCooldownMinutes', env: 'UNIFIED_CANDIDATE_DEMO_LOSS_STREAK_COOLDOWN_MINUTES', labelFa: 'زمان سردشدن باخت متوالی Unified Demo', descriptionFa: 'پس از این مدت فقط مقدار مؤثر گیت باخت در Demo سرد می‌شود؛ تاریخچه خام و PnL هرگز حذف نمی‌شوند.', group: 'unified_demo', kind: 'integer', unit: 'minutes', min: 1, max: 10080, step: 1, riskDirection: 'lower', demoOnly: true, targets: ['trading_engine'] },
  { key: 'unifiedCandidateDemoMaxDailyDrawdown', env: 'UNIFIED_CANDIDATE_DEMO_MAX_DAILY_DRAWDOWN', labelFa: 'سقف افت روزانه Unified Demo', descriptionFa: 'افت روزانهٔ مستقل با سقف سخت ۲٪؛ پنل فقط می‌تواند مقدار کوچک‌تری اعمال کند.', group: 'unified_demo', kind: 'number', unit: 'percent', min: .001, max: .02, step: .001, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'unifiedCandidateDemoMaxTotalDrawdown', env: 'UNIFIED_CANDIDATE_DEMO_MAX_TOTAL_DRAWDOWN', labelFa: 'سقف افت کل Unified Demo', descriptionFa: 'افت کل مستقل با سقف سخت ۸٪؛ حتی در Demo قابل دورزدن نیست.', group: 'unified_demo', kind: 'number', unit: 'percent', min: .001, max: .08, step: .005, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'demoUnrestrictedExecutionEnabled', env: 'DEMO_UNRESTRICTED_EXECUTION_ENABLED', labelFa: 'آزمایش نامحدود Demo', descriptionFa: 'فقط روی حساب واقعی Demo، سقف افت، تعداد معامله/پوزیشن، باخت متوالی، confidence و blackout خبر را به مانع تبدیل نمی‌کند؛ کنترل‌های فنی MT5 و توقف اضطراری باقی می‌مانند.', group: 'risk', kind: 'boolean', unit: 'boolean', riskDirection: 'enable', demoOnly: true, targets: ['api', 'trading_engine', 'workers'] },
  { key: 'accountRiskPerTrade', env: 'ACCOUNT_RISK_PER_TRADE', labelFa: 'ریسک هر معامله', descriptionFa: 'درصد Equity که مبنای محاسبه حجم سفارش است.', group: 'risk', kind: 'number', unit: 'percent', min: .001, max: .01, step: .001, riskDirection: 'higher', targets: ['api', 'trading_engine'] },
  { key: 'maxDailyDrawdown', env: 'MAX_DAILY_DRAWDOWN', labelFa: 'سقف افت روزانه عمومی', descriptionFa: 'برای Standard، Paper و مسیرهای غیر Fast-Demo.', group: 'risk', kind: 'number', unit: 'percent', min: .005, max: .10, step: .005, riskDirection: 'higher', targets: ['api', 'trading_engine'] },
  { key: 'maxTotalDrawdown', env: 'MAX_TOTAL_DRAWDOWN', labelFa: 'سقف افت کل عمومی', descriptionFa: 'حداکثر افت کل پیش از توقف مسیر عمومی.', group: 'risk', kind: 'number', unit: 'percent', min: .02, max: .20, step: .01, riskDirection: 'higher', targets: ['api', 'trading_engine'] },
  { key: 'maxTradesPerDay', env: 'MAX_TRADES_PER_DAY', labelFa: 'معاملات روزانه عمومی', descriptionFa: 'حد تعداد معاملات Standard در هر روز معاملاتی.', group: 'risk', kind: 'integer', unit: 'count', min: 1, max: 100, step: 1, riskDirection: 'higher', targets: ['api', 'trading_engine'] },
  { key: 'maxOpenPositions', env: 'MAX_OPEN_POSITIONS', labelFa: 'حداکثر پوزیشن باز', descriptionFa: 'سقف سراسری پوزیشن‌های هم‌زمان.', group: 'risk', kind: 'integer', unit: 'count', min: 1, max: 20, step: 1, riskDirection: 'higher', targets: ['api', 'trading_engine'] },
  { key: 'maxConsecutiveLosses', env: 'MAX_CONSECUTIVE_LOSSES', labelFa: 'حد باخت متوالی', descriptionFa: 'پس از رسیدن به این تعداد، سفارش جدید مسدود می‌شود.', group: 'risk', kind: 'integer', unit: 'count', min: 1, max: 20, step: 1, riskDirection: 'higher', targets: ['api', 'trading_engine'] },
  { key: 'minTradeConfidence', env: 'MIN_TRADE_CONFIDENCE', labelFa: 'حداقل اطمینان عمومی', descriptionFa: 'حداقل confidence برای عبور مسیر Standard.', group: 'risk', kind: 'number', unit: 'percent', min: .50, max: .95, step: .01, riskDirection: 'lower', targets: ['api', 'trading_engine'] },

  { key: 'fastScalpDemoExplorationEnabled', env: 'FAST_SCALP_DEMO_EXPLORATION_ENABLED', labelFa: 'اکتشاف Fast Demo', descriptionFa: 'فقط کاندید محدود روی حساب واقعیِ Demo؛ روی Live قابل اعمال نیست.', group: 'fast_demo', kind: 'boolean', unit: 'boolean', riskDirection: 'enable', demoOnly: true, targets: ['api', 'trading_engine', 'workers'] },
  { key: 'fastScalpDemoExplorationRate', env: 'FAST_SCALP_DEMO_EXPLORATION_RATE', labelFa: 'نرخ اکتشاف Fast Demo', descriptionFa: 'سهم سیگنال‌های واجد شرایط که برای جمع‌آوری تجربه انتخاب می‌شوند.', group: 'fast_demo', kind: 'number', unit: 'percent', min: 0, max: 1, step: .05, riskDirection: 'higher', demoOnly: true, targets: ['workers'] },
  { key: 'fastScalpDemoMinTradeConfidence', env: 'FAST_SCALP_DEMO_MIN_TRADE_CONFIDENCE', labelFa: 'حداقل اطمینان Fast Demo', descriptionFa: 'فقط برای کاندید exploration در Demo.', group: 'fast_demo', kind: 'number', unit: 'percent', min: 0, max: .80, step: .05, riskDirection: 'lower', demoOnly: true, targets: ['api', 'trading_engine', 'workers'] },
  { key: 'fastScalpDemoMaxTradesPerDay', env: 'FAST_SCALP_DEMO_MAX_TRADES_PER_DAY', labelFa: 'معاملات روزانه Fast Demo', descriptionFa: 'سقف مستقل exploration؛ معاملات Smoke در آن محاسبه نمی‌شوند.', group: 'fast_demo', kind: 'integer', unit: 'count', min: 1, max: 240, step: 5, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'fastScalpDemoMaxConsecutiveLosses', env: 'FAST_SCALP_DEMO_MAX_CONSECUTIVE_LOSSES', labelFa: 'باخت متوالی Fast Demo', descriptionFa: 'حد توقف مستقل exploration دمو.', group: 'fast_demo', kind: 'integer', unit: 'count', min: 1, max: 50, step: 1, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'fastScalpDemoMaxDailyDrawdown', env: 'FAST_SCALP_DEMO_MAX_DAILY_DRAWDOWN', labelFa: 'سقف افت روزانه Fast Demo', descriptionFa: 'فقط برای rejected_exploration روی حساب Demo.', group: 'fast_demo', kind: 'number', unit: 'percent', min: .01, max: .25, step: .01, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'fastScalpDemoMaxTotalDrawdown', env: 'FAST_SCALP_DEMO_MAX_TOTAL_DRAWDOWN', labelFa: 'سقف افت کل Fast Demo', descriptionFa: 'حد مستقل کل برای exploration دمو.', group: 'fast_demo', kind: 'number', unit: 'percent', min: .05, max: .50, step: .05, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },

  { key: 'rlDemoExecutionEnabled', env: 'RL_DEMO_EXECUTION_ENABLED', labelFa: 'اجرای RL Demo', descriptionFa: 'سیاست RL فقط روی حساب Demo و زیر گیت ریسک.', group: 'rl_demo', kind: 'boolean', unit: 'boolean', riskDirection: 'enable', demoOnly: true, targets: ['trading_engine', 'workers'] },
  { key: 'rlDemoMinTradeConfidence', env: 'RL_DEMO_MIN_TRADE_CONFIDENCE', labelFa: 'حداقل اطمینان RL Demo', descriptionFa: 'حداقل confidence تصمیم RL دمو.', group: 'rl_demo', kind: 'number', unit: 'percent', min: 0, max: .80, step: .05, riskDirection: 'lower', demoOnly: true, targets: ['api', 'trading_engine', 'workers'] },
  { key: 'rlDemoMaxTradesPerDay', env: 'RL_DEMO_MAX_TRADES_PER_DAY', labelFa: 'معاملات روزانه RL Demo', descriptionFa: 'حد تعداد اقدامات معاملاتی RL در روز.', group: 'rl_demo', kind: 'integer', unit: 'count', min: 1, max: 96, step: 1, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'rlDemoMaxConsecutiveLosses', env: 'RL_DEMO_MAX_CONSECUTIVE_LOSSES', labelFa: 'باخت متوالی RL Demo', descriptionFa: 'حد توقف مستقل سیاست RL روی حساب دمو.', group: 'rl_demo', kind: 'integer', unit: 'count', min: 1, max: 50, step: 1, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'rlDemoMaxDailyDrawdown', env: 'RL_DEMO_MAX_DAILY_DRAWDOWN', labelFa: 'سقف افت روزانه RL Demo', descriptionFa: 'سقف مستقل افت روزانه برای اجرای سیاست RL روی Demo.', group: 'rl_demo', kind: 'number', unit: 'percent', min: .005, max: .25, step: .005, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },
  { key: 'rlDemoMaxTotalDrawdown', env: 'RL_DEMO_MAX_TOTAL_DRAWDOWN', labelFa: 'سقف افت کل RL Demo', descriptionFa: 'سقف مستقل افت کل برای اجرای سیاست RL روی Demo.', group: 'rl_demo', kind: 'number', unit: 'percent', min: .02, max: .50, step: .01, riskDirection: 'higher', demoOnly: true, targets: ['api', 'trading_engine'] },

  { key: 'modelTrainingAutoRun', env: 'MODEL_TRAINING_AUTO_RUN', labelFa: 'آموزش خودکار Standard', descriptionFa: 'آموزش دوره‌ای مدل پژوهشی استاندارد.', group: 'learning', kind: 'boolean', unit: 'boolean', riskDirection: 'neutral', targets: ['workers'] },
  { key: 'modelTrainingIntervalSeconds', env: 'MODEL_TRAINING_INTERVAL_SECONDS', labelFa: 'فاصله آموزش Standard', descriptionFa: 'حداقل فاصله بین دو آموزش کامل.', group: 'learning', kind: 'integer', unit: 'seconds', min: 3600, max: 604800, step: 3600, riskDirection: 'neutral', targets: ['workers'] },
  { key: 'fastScalpTrainingAutoRun', env: 'FAST_SCALP_TRAINING_AUTO_RUN', labelFa: 'آموزش خودکار Fast Scalp', descriptionFa: 'بازآموزی cost-aware روی دیتاست M1.', group: 'learning', kind: 'boolean', unit: 'boolean', riskDirection: 'neutral', targets: ['workers'] },
  { key: 'fastScalpTrainingIntervalSeconds', env: 'FAST_SCALP_TRAINING_INTERVAL_SECONDS', labelFa: 'فاصله آموزش Fast Scalp', descriptionFa: 'فاصله زمانی بازآموزی Fast Scalp.', group: 'learning', kind: 'integer', unit: 'seconds', min: 3600, max: 604800, step: 3600, riskDirection: 'neutral', targets: ['workers'] },
  { key: 'rlTrainingAutoRun', env: 'RL_TRAINING_AUTO_RUN', labelFa: 'آموزش خودکار RL', descriptionFa: 'بازآموزی دوره‌ای سیاست PPO cost-aware.', group: 'learning', kind: 'boolean', unit: 'boolean', riskDirection: 'neutral', targets: ['workers'] },
  { key: 'rlTrainingIntervalSeconds', env: 'RL_TRAINING_INTERVAL_SECONDS', labelFa: 'فاصله آموزش RL', descriptionFa: 'فاصله زمانی بازآموزی PPO.', group: 'learning', kind: 'integer', unit: 'seconds', min: 1800, max: 604800, step: 1800, riskDirection: 'neutral', targets: ['workers'] }
];

export const runtimeSettingByKey = new Map(runtimeSettingDefinitions.map((definition) => [definition.key, definition]));

export const runtimeSettingDefaults: Record<string, boolean | number> = {
  unifiedCandidateDemoExecutionEnabled: false,
  unifiedCandidateDemoAllowRejectedExploration: false,
  unifiedCandidateDemoMinSignalConfidence: .20,
  unifiedCandidateDemoMinTradeConfidence: .20,
  unifiedCandidateDemoMinEdgeR: .05,
  unifiedCandidateDemoMaxTradesPerDay: 3,
  unifiedCandidateDemoMaxOpenPositions: 1,
  unifiedCandidateDemoMaxConsecutiveLosses: 3,
  unifiedCandidateDemoLossStreakCooldownMinutes: 360,
  unifiedCandidateDemoMaxDailyDrawdown: .02,
  unifiedCandidateDemoMaxTotalDrawdown: .08,
  demoUnrestrictedExecutionEnabled: false,
  accountRiskPerTrade: .005,
  maxDailyDrawdown: .02,
  maxTotalDrawdown: .08,
  maxTradesPerDay: 3,
  maxOpenPositions: 1,
  maxConsecutiveLosses: 3,
  minTradeConfidence: .72,
  fastScalpDemoExplorationEnabled: false,
  fastScalpDemoExplorationRate: .25,
  fastScalpDemoMinTradeConfidence: .45,
  fastScalpDemoMaxTradesPerDay: 96,
  fastScalpDemoMaxConsecutiveLosses: 12,
  fastScalpDemoMaxDailyDrawdown: .10,
  fastScalpDemoMaxTotalDrawdown: .20,
  rlDemoExecutionEnabled: false,
  rlDemoMinTradeConfidence: .22,
  rlDemoMaxTradesPerDay: 32,
  rlDemoMaxConsecutiveLosses: 3,
  rlDemoMaxDailyDrawdown: .02,
  rlDemoMaxTotalDrawdown: .08,
  modelTrainingAutoRun: false,
  modelTrainingIntervalSeconds: 86_400,
  unifiedMarketTrainingAutoRun: true,
  unifiedMarketTrainingIntervalSeconds: 3_600,
  unifiedRouterMinActiveSamples: 15,
  unifiedRouterFixedShare: .20,
  unifiedRouterMinimumWeight: .08,
  unifiedExpertBlendEnabled: true,
  unifiedExpertBlendMaxWeight: .15,
  unifiedFactorCalibratorEnabled: true,
  unifiedFactorCalibratorMinSamples: 100,
  unifiedFactorCalibratorMinDays: 5,
  unifiedFactorCalibratorMaxShift: .04,
  fastScalpTrainingAutoRun: false,
  fastScalpTrainingIntervalSeconds: 21_600,
  rlTrainingAutoRun: false,
  rlTrainingIntervalSeconds: 1_800
};

export function normalizeRuntimeSettingValue(definition: RuntimeSettingDefinition, raw: unknown): boolean | number {
  if (definition.kind === 'boolean') {
    if (raw === true || raw === false) return raw;
    if (raw === 'true') return true;
    if (raw === 'false') return false;
    throw new Error('SETTING_BOOLEAN_REQUIRED');
  }
  const value = typeof raw === 'number' ? raw : typeof raw === 'string' && raw.trim() ? Number(raw) : Number.NaN;
  if (!Number.isFinite(value)) throw new Error('SETTING_NUMBER_REQUIRED');
  if (definition.kind === 'integer' && !Number.isInteger(value)) throw new Error('SETTING_INTEGER_REQUIRED');
  if (definition.min !== undefined && value < definition.min) throw new Error('SETTING_BELOW_MINIMUM');
  if (definition.max !== undefined && value > definition.max) throw new Error('SETTING_ABOVE_MAXIMUM');
  return value;
}

export function isRiskIncreasing(definition: RuntimeSettingDefinition, current: boolean | number, proposed: boolean | number): boolean {
  if (definition.riskDirection === 'higher') return Number(proposed) > Number(current);
  if (definition.riskDirection === 'lower') return Number(proposed) < Number(current);
  if (definition.riskDirection === 'enable') return proposed === true && current !== true;
  return false;
}
