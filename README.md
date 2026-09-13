# Forex AI Trader

این فایل تنها مرجع پروژه است. معماری فعال، روش اجرا، قرارداد داده و مدل، مسیر معامله، آموزش، ریسک، داشبورد، تلگرام، نگه‌داری و نقشهٔ راه در همین‌جا نگه‌داری می‌شوند. هر تغییر مؤثر در کد باید هم‌زمان این سند را نیز به‌روز کند.

> این سامانه سود را تضمین نمی‌کند و در وضعیت فعلی برای اثبات سوددهی یا اجرای بدون نظارت روی حساب واقعی آماده نیست. آموزش واقعی، زیادبودن تعداد معامله یا مثبت‌شدن یک بازهٔ تاریخی به‌تنهایی Edge پایدار را ثابت نمی‌کند. معیار معتبر، نتیجهٔ خارج از نمونه پس از spread، commission، slippage و کنترل ریسک است.

<a id="toc"></a>
## فهرست

- [وضعیت واقعی امروز](#current-state)
- [آموزش حرکت سریع و Fast Profit](#fast-profit)
- [آموزش، آزمون، گیت کیفیت و بازخورد](#training)
- [خبر، تقویم اقتصادی و زبان](#news)
- [RL و همکاری مدل‌ها](#rl)
- [ورود، خروج، Stop، Trailing و ریسک](#execution)
- [راه‌اندازی سریع](#quick-start)
- [معماری و مسیر تصمیم](#architecture)
- [سرویس‌ها، فناوری‌ها و پورت‌ها](#services)
- [داده، زمان علّی و پایگاه داده](#data)
- [مدل‌ها و نقش واقعی هرکدام](#models)
- [قرارداد ۲۴۲ ویژگی و Sidecar](#features)
- [داشبورد و نمودارها](#dashboard)
- [ربات تلگرام](#telegram)
- [تنظیمات و امنیت](#configuration)
- [فضای دیسک و Retention](#storage)
- [APIها و Endpointها](#apis)
- [نقشهٔ فایل‌ها و ماژول‌ها](#files)
- [تست و عیب‌یابی](#testing)
- [محدودیت‌های فعلی، هدف و نقشهٔ راه](#roadmap)
- [ریسک‌های پروژه](#risks)
- [Snapshotهای تاریخی](#history)
- [منابع پژوهشی](#references)

<a id="current-state"></a>
## وضعیت واقعی امروز

وضعیت زیر از قرارداد و کد فعلی است، نه از یک آرزوی معماری یا اعلان قدیمی:

| جزء | وضعیت فعلی | اختیار ارسال سفارش |
|---|---|---|
| `Unified Candidate` با state نسخهٔ `unified-market-v7` و Headهای ۵، ۱۵ و ۳۰ دقیقه | مسیر اصلی تصمیم | فقط پس از همهٔ گیت‌ها، روی حسابی که واقعاً Demo تشخیص داده شود؛ Bundle ردشده در هیچ لایه‌ای اجرا نمی‌شود |
| `Unified Learning Canary` | تجربه‌گیری پرحجمِ جداگانه از Bundle ردشدهٔ دقیق همان نماد، فقط minimum-lot و MT5 Demo | حداکثر ۴۸ معامله در روز با Magic/ریسک/آمار مستقل؛ تحلیل ۱۵دقیقه‌ایِ broker-backed برای R/MFE/MAE/giveback/مدت/جهت/علت خروج و ۲۴۲ ویژگی stable/emerging/fading؛ هرگز عملکرد تأییدشده، Promotion یا سیگنال عمومی محسوب نمی‌شود |
| Entry Quality Shadow Challenger | مقایسهٔ نماد/سشن‌محور ورود فوری، تأخیر یک M1 بسته، تأیید جهت و proxy محدود Pullback روی همان decision key؛ همراه با costR و stop/spread واقعی | مدل جهت و تعداد معاملات Canary را تغییر نمی‌دهد؛ رتبه فقط پس از حداقل ۳۰۰ معامله/۲۰ روز در هر scope، انتخاب ثابت روی ۲۴۰ معامله/۱۶ روز، Locked Holdout دست‌نخوردهٔ ۶۰ معامله/۴ روز و گیت PF/CI/coverage منتشر می‌شود |
| Market Structure Geometry v2 | بازپخش PIT سطح‌های swing، sweep/reclaim، equal high/low، FVG، سشن/روز قبل و BOS/CHoCH برای stop/TP ساختاری | فقط dataset/Shadow؛ استاپ موجود را گشاد نمی‌کند، RR خالص زیر ۲ را رد می‌کند و تا fit خارج‌نمونه probability جعل نمی‌کند |
| Momentum / Thesis Exit Shadow | پایش هر M1 معاملهٔ باز با R، MFE/MAE، giveback، مومنتوم/شتاب، میکروساختار، تیک، هزینه و state جاری v7 | فقط نظر hold/tighten/close و replay مفید/مضر؛ هیچ تغییر خودکار در stop، order، جهت یا حجم ندارد |
| LightGBM/Hurdle | Baseline اصلی Unified | رأی مدل وارد Coordinator می‌شود |
| TabM | Challenger عصبی جدولی | مستقیم سفارش نمی‌فرستد؛ رأی هم‌قرارداد آن فقط پس از شواهد بالغ و مثبت می‌تواند با سهم محدود در Coordinator دمو اثر بگذارد |
| TCN، PatchTST-lite و Causal SSM | Challengerهای عصبی توالی ۶۴گامی | مستقیم سفارش نمی‌فرستند؛ رأی واجد شرایط می‌تواند محدود وارد Coordinator دمو شود؛ SSM بومی پروژه Mamba رسمی نیست |
| Chronos/TimesFM | Foundation forecast | Research/Shadow؛ مستقیم سفارش نمی‌فرستد |
| Kronos-mini | Foundation model مخصوص OHLCV مالی؛ کد رسمی و checkpoint محلی | Research/Shadow؛ وزن اولیه صفر و بدون اختیار سفارش |
| Bounded Expert Router | وزن‌دهی الگوریتم‌ها به تفکیک Symbol، افق، سشن، رژیم، Outcome و lineage | فقط رأی Advisory را داخل Coordinator دمو ترکیب می‌کند؛ اختیار مستقل سفارش ندارد و مجموع سهم متخصص‌ها و RL از ۱۵٪ بیشتر نمی‌شود |
| Adaptive Conformal | سنجش پوشش احتمال، اندازهٔ prediction-set، abstain و drift | فقط مانیتور Shadow؛ هنوز veto یا مجوز سفارش ندارد |
| PPO Unified RL Critic | منتقد و Meta-policy یادگیری تقویتی | وزن کنترل‌شده در Coordinator/Shadow؛ Endpoint مستقل اجرا عمداً مسدود است |
| Terminal Offline-CQL | یادگیری محافظه‌کارانه از transitionهای واقعی و بسته‌شدهٔ MT5 Demo | Research/Shadow؛ OPE و quality gate؛ بدون اختیار سفارش، با امکان رأی محدود دمو فقط پس از شواهد هم‌قرارداد |
| Diffusion Scenario Expert | تولید توزیع مسیر پنج‌دقیقه‌ای از تاریخچهٔ علّی M1 | Research/Shadow؛ وارد دفتر مشترک Prediction→Feedback می‌شود ولی اختیار سفارش ندارد |
| Cross-Asset GNN | متخصص سبک CPU روی گراف هم‌زمان چند دارایی؛ adjacency فقط از Train ساخته می‌شود | Research/Shadow؛ فقط پس از برتری افزایشی در Locked OOS prediction ثبت می‌کند و سفارش نمی‌فرستد |
| Candlestick Tiny-ViT Vision | تصویر علّی ۳×۳۲×۶۴، Tiny-ViT آموزش‌پذیر، شاخهٔ خام OHLCV و Head پژوهشی continuation/reversal/trap/stalled برای حرکت شارپ | نمادبه‌نماد و Research/Shadow؛ فقط پس از شکست baseline خام در Validation، Locked OOS و stress پس از هزینه prediction ثبت می‌کند |
| TLOB/LiT | اعتبارسنج آمادگی دفتر سفارش چندسطحی | بدون تاریخچهٔ Level 2 واقعی مسدود است و هیچ depth یا معیار ساختگی تولید نمی‌کند |
| مدل محلی چندزبانهٔ خبر | فهم و برچسب‌گذاری خبر | ورودی Feature/گیت خبر؛ خودش معامله نمی‌کند |
| Exit challenger | پیشنهاد زمان خروج | Shadow recommendation-only؛ Stop یا پوزیشن را مستقل تغییر نمی‌دهد |
| Fast Scalp، Standard و RL trader مستقل قدیمی | Legacy/superseded | قفل معماری مانع اجرای مستقل است |

بنابراین «سرویس روشن است»، «Heartbeat دارد»، «مدل آموزش دیده» و «اجازهٔ معامله دارد» چهار مفهوم جدا هستند. ممکن است Worker زنده باشد ولی مدل به‌دلیل رد گیت فقط Shadow بماند. ممکن است مدل معتبر باشد ولی freshness، spread، خبر، ریسک یا حساب غیرDemo سفارش را مسدود کند.

سه حقیقت مهم:

1. یادگیری با Restart پاک نمی‌شود؛ مدل‌ها، نسخه‌ها، Training runها، Decision snapshotها، Tradeها و Experienceها در MongoDB و Artifact storage ماندگارند. Restart فقط پردازش‌ها را دوباره بالا می‌آورد.
2. زیادکردن اجباری معامله، گیت کیفیت را بهتر نمی‌کند. No-trade یک Action معتبر است و وقتی Edge پس از هزینه منفی باشد، تصمیم درست می‌تواند معامله‌نکردن باشد.
3. مسیر Live در کد وجود دارد، اما نیازمند فعال‌سازی مستقل، تأیید صریح، تشخیص واقعی نوع حساب و عبور همهٔ کنترل‌هاست. قرارگرفتن مشخصات یک حساب در تنظیمات به‌تنهایی مجوز Live نیست.

[بازگشت به فهرست](#toc)

<a id="fast-profit"></a>
## آموزش حرکت سریع و Fast Profit

هدف Scalping در این پروژه «بستن اجباری در پایان هر دقیقه» نیست. هدف یافتن معامله‌ای است که بعد از هزینه، سریع به حرکت مطلوب برسد و اگر شواهد فرسوده شد سود را بی‌دلیل پس ندهد.

برچسب جهت اصلی:

```text
cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3
```

- ورود فرضی از Open کندل M1 بعدی است، نه Close کندلی که Feature را ساخته؛
- Stop برابر ۱R و Target حداقل ۲R پس از هزینه است؛
- اگر در یک کندل OHLC هم Stop و هم Target لمس شوند و ترتیب Tick معلوم نباشد، حالت محافظه‌کارانه انتخاب می‌شود؛
- Label فقط بعد از بلوغ کل افق ساخته می‌شود.

برچسب Stage-A حرکت سریع:

```text
fast_profit_1R_1p5R_2R_speed_and_xau6_within_5_m1_bars_v4
```

در پنج کندل M1 آینده موارد زیر ثبت می‌شوند:

- `barsTo1R`, `barsTo1p5R`, `barsTo2R`؛
- `MFE` و `MAE` هم برحسب قیمت و هم R؛
- bucket سرعت: فوری ۱–۲ کندل، سریع ۳ کندل، دیر ۴–۵ کندل، یا نرسیده؛
- برای XAUUSD یک Audit کمکی: آیا حرکت خام quote حداقل ۶ دلار در پنج کندل رخ داده است.

حرکت ۶دلاری طلا سود حساب نیست؛ اندازهٔ حرکت قیمت است و به lot، tick value، spread و جهت وابسته نیست. در state نسخهٔ v7 هویت نماد وجود دارد و هر estimator به‌صورت تک‌نمادی آموزش می‌بیند، اما این هدف همچنان فقط Audit مخصوص XAUUSD است و به‌تنهایی مجوز معامله یا تعریف سود حساب نیست.

قرارداد Target Stage-A برابر `binary_cost_aware_1R_1p5R_2R_fast_profit_within_5m_v5` و قرارداد وزن آن `average_uniqueness_x_bounded_recency_magnitude_and_first_1R_speed_v4` است. Average uniqueness هم‌پوشانی افق نمونه‌ها را کم‌وزن می‌کند؛ یک جهش بازار نباید ده‌ها ردیف تقریباً تکراری و اعتماد کاذب بسازد. Magnitude، سرعت و تازگی فقط در دامنهٔ محدود وزن می‌گیرند تا یک جهش تصادفی یا چند روز جدید کل مدل را تسخیر نکند.

در Head پنج‌دقیقه‌ای Unified نیز نمونه‌های واقعاً هم‌جهت و سریع در سلسله‌مراتب 1R/1.5R/2R در **Fit** ضریب محدود می‌گیرند. قرارداد وزن Fit آن `average_inverse_concurrency_plus_bounded_recency_plus_aligned_tier_speed_v4` است. TabM، TCN، PatchTST و Causal SSM نیز همین قرارداد Fit را می‌گیرند تا مسئلهٔ متفاوتی یاد نگیرند.

وزن Fit عمداً از وزن ارزیابی جداست. در Validation، Locked holdout و Stress هیچ پاداش speed/magnitude به معیار داده نمی‌شود؛ فقط وزن خنثی هم‌پوشانی با قرارداد `average_inverse_label_concurrency_per_symbol_v1` اعمال می‌شود. در نتیجه مدل نمی‌تواند با سنگین‌کردن نمونه‌هایی که برای آموزش دوست داشته، معیار OOS خود را مصنوعی بهتر نشان دهد. Stage-A نیز همین جداسازی `sample_weights` و `evaluation_sample_weights` را دارد.

معاملهٔ فرسایشی با زمان رسیدن به اولین سود، `0.25R`, `0.5R`, `1R`، زمان زیر آب و مدت کل تشخیص داده می‌شود. این اطلاعات هم در آموزش entry timing و هم در reward خروج استفاده می‌شوند، ولی نباید باعث خروج کور فقط به‌دلیل عبور یک دقیقه شوند.

برای اینکه آموزش فقط به چند پنجرهٔ نمونه‌برداری‌شده محدود نماند، Worker یک سرشماری تاریخی resumable با قرارداد `historical-fast-opportunity-census-pit-v1` دارد. این سرشماری همهٔ candidateهای بالغ M1 را تا یک `asOf` ثابت، از قدیمی به جدید مرور می‌کند و فقط aggregateهای bounded را در `storage/runtime/fast-opportunity-census.snapshot.json` نگه می‌دارد؛ ردیف خام تکراری ذخیره نمی‌شود. خروجی شامل CDF زمان رسیدن به 1R/1.5R/2R، target-before-stop، hard negative، MFE/MAE، سرعت سود، Session، Regime، ماه و Audit شش‌دلاری XAUUSD است. Snapshot ناقص صریحاً `partial` می‌ماند و قابل جا زدن به‌عنوان Census کامل نیست.

TCN، PatchTST و Causal SSM برای افق پنج‌دقیقه علاوه بر Head اصلی Buy/Sell/Hold، Headهای کمکی قرارداد `fast-profit-multitask-sequence-v2` را می‌آموزند: احتمال اولین رسیدن به 1R در کندل‌های ۱ تا ۵، جهت حرکت سریع، احتمال tradeability، MFE و MAE. v2 زمان رسیدن واقعی به `0.5R` را هم نگه می‌دارد، اما این خروجی فقط برای ارزیابی timing است و وارد Loss یا مجوز اجرای مدل نمی‌شود. سلسله‌مراتب احتمال‌ها باید همیشه `P(2R) <= P(1.5R) <= P(1R)` باشد؛ artifact یا inference ناسازگار fail closed می‌شود. این Headها Shadow هستند و تا calibration و OOS کافی مستقیماً معامله را gate نمی‌کنند.

[بازگشت به فهرست](#toc)

<a id="training"></a>
## آموزش، آزمون، گیت کیفیت و بازخورد

### چرخهٔ کامل

```text
ingest → quality/PIT checks → immutable dataset manifest
      → chronological split + purge/embargo
      → train folds/seeds
      → validation OOS
      → locked holdout
      → stressed costs
      → compare with champion/baseline
      → approve or reject
      → shadow/demo feedback
      → next cycle
```

اصطلاح‌ها:

- `Validation OOS`: دادهٔ بعدتر که Fit آن را ندیده و برای انتخاب نسخه استفاده می‌شود؛
- `Locked holdout`: بخش دست‌نخورده‌ای که نباید با هر تغییر دوباره برای تنظیم مدل مصرف شود؛
- `Stress`: همان ارزیابی با هزینه، spread یا slippage سخت‌تر؛
- `purge/embargo`: حذف هم‌پوشانی زمانی نزدیک مرز Train/Test برای جلوگیری از نشت آینده؛
- `seed`: مقدار آغاز تصادفی؛ نتیجه باید فقط به یک seed خوش‌شانس وابسته نباشد؛
- `fold`: پنجرهٔ زمانی مستقل Walk-forward؛
- `Champion/Challenger`: نسخهٔ مرجع فعلی و نسخهٔ تازه‌ای که باید آن را منصفانه شکست دهد.

گیت کیفیت عمداً سخت است. دلایلی مانند `VALIDATION_NET_RETURN_NOT_POSITIVE`, `TEST_ACTIVE_TRADES_BELOW_MINIMUM`, `DIRECTIONAL_HIT_RATE_BELOW_MINIMUM` یا `STRESS_TEST_RETURN_NOT_ABOVE_MINIMUM` یعنی شواهد کافی برای ارتقا وجود ندارد. کم‌کردن threshold فقط برای سبزشدن اعلان، مدل را سودده نمی‌کند.

برای Unified v7، Accuracy یا AUC به‌تنهایی هیچ اختیار ارتقایی ندارد. هر scope واقعاً فعالِ نماد، Session و نماد×Session باید در Validation OOS، Locked holdout و Stress حداقل نمونه، بازده خالص مثبت، امیدریاضی مثبت و Profit Factor بیشتر از یک داشته باشد. ثبات Feature و آزمون‌های مستقل برای `PBO` و `Deflated Sharpe` نیز اجباری است. در نبود ledger بیرونی، Trainer یک ledger داخلیِ nested و قابل‌ممیزی می‌سازد: مدلِ threshold-calibrated با Trend causal و No-trade در هر Fold مقایسه می‌شود؛ seedها داخل همان Fold با median ادغام می‌شوند و Trial مستقل جعل نمی‌شوند؛ Locked holdout هرگز وارد انتخاب/PBO/DSR نمی‌شود. اگر مدل در Calibration انتخاب نشود، حداقل چهار Fold کامل یا ۲۰ بازده فعال OOS نداشته باشد، نتیجه صریحاً `Shadow/Rejected` می‌ماند. مدل ردشده حتی با Runtime قدیمی اجازهٔ سفارش ندارد.

سه نوع پایان چرخه را جدا کنید:

1. **خطای فنی:** Fit یا دیتاست کامل نشده؛ هیچ معیار معتبری تولید نشده است. نمونه: timeout، کمبود RAM، missing label class یا خطای serialization.
2. **آموزش کامل ولی رد کیفیت:** Fit و آزمون واقعی اجرا شده‌اند، اما نتیجهٔ خارج از نمونه بد یا کم‌نمونه است. این رفتار درست گیت است.
3. **قبولی پژوهشی:** همهٔ گیت‌ها پاس شده‌اند؛ هنوز به‌تنهایی مجوز Live نیست و باید Shadow/Demo و کنترل عملیاتی نیز عبور کند.

`TRAINING_RESOURCE_GUARD` یعنی سرویس پیش از OOM/Crash آموزش را به‌تعویق انداخته است. افزایش کور epoch/fold/seed در هر نیم‌ساعت می‌تواند فقط Overfit، مصرف CPU و تست مکرر روی همان holdout بسازد. Scheduler می‌تواند هر ۳۰ دقیقه آماده‌بودن را بررسی کند، اما آموزش سنگین باید وقتی دادهٔ تازهٔ کافی، منابع آزاد و فاصلهٔ آزمایشی معتبر وجود دارد اجرا شود.

دریافت دیتاست‌های بزرگ Unified با client مخصوص درخواست‌های طولانی انجام می‌شود؛ timeout کل، سقف اندازهٔ پاسخ و علت زنجیره‌ای transport ثبت می‌شوند و محدودیت پنهان ۳۰۰ثانیه‌ای `fetch` معمولی دیگر چرخه‌های Unified، Stage-A یا RL را به `fetch failed` مبهم تبدیل نمی‌کند. سازندهٔ API پیش از هر ردیف ۲۴۲‌ویژگی به event loop فرصت می‌دهد تا health، heartbeat و دفتر سفارش پشت یک batch محاسباتی معطل نمانند. Sequence از بودجهٔ مشترک ۶۰۰ثانیه‌ای دیتاست استفاده می‌کند؛ timeout/transport قابل‌بازیابی باقی Headها را همان‌جا متوقف و چرخه را Deferred می‌کند تا Producerهای سنگین پس از قطع caller روی هم تکثیر نشوند. شکست transport به‌عنوان Deferred با backoff زمان‌بندی می‌شود و Artifact کامل قبلی را جایگزین نمی‌کند. بازخورد predictionها نیز از Aggregation سراسری جداست: هر دقیقه یک batch محدود را برچسب می‌زند، gap موقت را با `feedbackNextAttemptAt` و backoff نگه می‌دارد، و فقط پس از ۲۴ تلاش و هفت روز فرصت repair، مسیر واقعاً ناقص را با دلیل صریح Excluded می‌کند؛ Summary کامل از endpoint خواندنی مستقل ساخته می‌شود تا write موفق بعد از timeout دوباره اجرا نشود.

### Dataset و کلاس‌ها

`UNIFIED_SPLIT_MISSING_LABEL_CLASS` یعنی یکی از splitهای زمانی حداقل یکی از کلاس‌های Buy/Sell/Flat را ندارد. راه درست، بررسی Label، horizon، symbol، حداقل نمونه و split زمانی است؛ تکرار Fit یا جعل نمونه راه‌حل نیست. هر Training run باید count کلاس‌ها، ردیف‌های حذف‌شده، علت حذف، بازهٔ زمانی، hash دیتاست و نسخهٔ قرارداد را ثبت کند.

### بازخورد هر معامله

Decision snapshot زمان ورود immutable است. بعداً نتیجه به آن متصل می‌شود، نه اینکه Featureهای گذشته بازنویسی شوند. مسیر `trade-path-telemetry-v1` موارد زیر را ذخیره می‌کند:

- `MFE`: بهترین حرکت مطلوب برحسب R؛
- `MAE`: بدترین حرکت نامطلوب برحسب R؛
- `Giveback`: فاصلهٔ بهترین سود شناور تا نتیجهٔ نهایی؛
- زمان رسیدن به سود مثبت، `0.25R`, `0.5R`, `1R`؛
- `Time under water`، مدت معامله، سرعت سود و دلیل خروج.

یادگیری نتیجه سه بخش جدا دارد:

1. `Direction outcome`: جهت فرصت درست بود؟
2. `Entry timing`: ورود خیلی زود/دیر بود یا سریع حرکت کرد؟
3. `Exit outcome`: چه میزان از MFE حفظ شد و آیا trailing/خروج دیر سود را پس داد؟

مثال: معامله‌ای با `MFE=1.2R` و نتیجهٔ `0.2R` نباید Buy را اشتباه بنامد؛ جهت فرصت ساخته ولی خروج `1R` Giveback داشته است. اگر path موجود نباشد مقدار `N/A` می‌ماند، نه صفر جعلی.

### گزارش اثر ۲۴۲ Feature

`GET /v1/reports/decision-learning` بردار واقعی هر تصمیم را از `UnifiedDecision → Signal → Trade` به نتیجه وصل می‌کند. داده به بخش کشف زودتر و ارزیابی دیرتر تقسیم و نزدیک مرز embargo می‌شود. گزارش:

- ثبات علامت/اندازهٔ رابطهٔ هر Feature با R در بخش دیرتر؛
- تعداد نمونه و روز مستقل همراه shrinkage؛
- جفت‌Featureهایی که افزودهٔ خارج از نمونه دارند؛
- مقایسهٔ سبد امتیاز بالا و پایین فقط در بخش دیرتر؛
- Brier score و Log loss کالیبراسیون ثبت‌شده.

این گزارش SHAP، علت‌ومعلول یا مجوز تغییر خودکار مدل نیست. Feature یا جفتی که یک روز خوب بوده باید در روزها، sessionها، symbolها و رژیم‌های مستقل تکرار شود.

### Router افق، Router متخصص‌ها و Factor calibrator

دو Router متفاوت داریم. Router افق با حداقل شواهد تازه وزن Headهای ۵، ۱۵ و ۳۰ دقیقهٔ Coordinator را تطبیق می‌دهد. Router متخصص‌ها با قرارداد `bounded-demo-advisory-algorithm-moe-v2` رأی الگوریتم‌های ناهمگون را فقط در scope دقیق `symbol + timeframe + horizon + session/regime + outcome/fill/cost contract + model lineage` مقایسه می‌کند. Featureهای یک GNN یا مدل تصویری لازم نیست همان Featureهای TabM باشند، اما ساعت تصمیم، افق، برچسب و هزینه باید دقیقاً هم‌معنا باشند؛ mismatch به وزن صفر ختم می‌شود.

چرخهٔ سنگین Specialist در بازهٔ تنظیم‌شده روی گذشته Fit و Locked-OOS ارزیابی می‌شود. Diffusion، GNN و Vision فقط وقتی گیت افزایشی خودشان را پاس کنند یک artifact عددیِ checksum‌دار می‌سازند. سپس Worker در هر چرخهٔ یک‌دقیقه‌ای Unified همان artifact و همان `modelVersion` را، بدون Fit یا انتخاب دوباره، روی آخرین کندل بسته‌شده اجرا می‌کند. timestamp، M1، افق پنج‌دقیقه، fill، cost، risk/target و قرارداد feedback باید دقیقاً با Coordinator یکی باشند؛ stale/missing/mismatch یا checksum خراب به وزن صفر و حالت blocked ختم می‌شود. این مسیر فقط Prediction→Feedback می‌سازد و `executionAllowed=false` است. inference پایدار Vision v2 وزن‌های Tiny‑ViT را با NumPy اجرا می‌کند و برای infer به import سنگین Torch نیاز ندارد؛ TLOB بدون Level-2 واقعی همچنان در این مسیر نیست.

متخصص هیچ endpoint سفارش و هیچ دسترسی مستقل MT5 ندارد. در حساب Demo، cold-start فقط پس از حداقل ۱۲ نتیجهٔ بالغ، ۶ رأی فعال، دو روز مستقل، Hit بالاتر از ۵۰٪ و بازده مثبت شروع می‌شود و سهم هر متخصص حداکثر ۳٪ است. مرحلهٔ کامل به حداقل ۴۸ نتیجهٔ بالغ، ۲۴ رأی فعال، سه روز مستقل، freshness چهارده‌روزه، Wilson lower-bound بهتر از شانس و بازده مثبت نیاز دارد. مجموع سهم همهٔ متخصص‌ها و RL حداکثر ۱۵٪ است؛ Coordinator پایه همیشه دست‌کم ۸۵٪ باقی می‌ماند. تغییر مستقیم Buy به Sell توسط رأی جانبی مجاز نیست و به Abstain/No-trade تبدیل می‌شود.

بخشی از prior ثابت و کف وزن حفظ می‌شود تا یک بازهٔ خوش‌شانس تمام تصمیم را تسخیر نکند. شواهد روزانه، هفتگی و ماهانه قابل گزارش‌اند، ولی فقط نمونهٔ بالغ point-in-time وارد وزن می‌شود. Retrain سازگار حافظه را صفر نمی‌کند؛ نسخه‌ها فقط در lineage هم‌قرارداد pool می‌شوند و نسخهٔ تازه نمی‌تواند اعتبار artifact نامرتبط را قرض بگیرد.

Factor calibrator به‌صورت prequential کار می‌کند؛ برای هر نقطه فقط گذشتهٔ آن نقطه را می‌بیند. R آموزشی برای مقاومت در برابر outlier به `[-2R,+4R]` Winsorize می‌شود، درحالی‌که R خام در گزارش می‌ماند. اثر تطبیقی فقط پس از حداقل ۱۰۰ معاملهٔ بسته‌شده و ۵ روز مستقل در همان session مجاز است. ۹۰٪ رأی شرطی پایه حفظ، سهم تطبیقی حداکثر ۱۰٪ و جابه‌جایی نهایی حداکثر ۴ واحد درصد است. جرم No-trade تغییر نمی‌کند؛ Calibrator نمی‌تواند از هیچ یک معامله بسازد.

[بازگشت به فهرست](#toc)

<a id="news"></a>
## خبر، تقویم اقتصادی و زبان

### معماری سه‌لایه

1. **فهم خبر:** مدل محلی چندزبانه متن را به ساختار قابل‌ممیزی تبدیل می‌کند؛ زبان، خانوادهٔ رویداد، دارایی، جهت، شدت، تازگی، confidence و spanهای شاهد.
2. **واکنش بازار:** Surprise عددی، Forecast/Previous/Revision، session، regime، spread و واکنش تاریخی فقط از رخدادهای قدیمی‌تر، اثر احتمالی ۵/۱۵/۳۰ دقیقه را می‌سازند.
3. **گزارش فارسی:** دلیل تصمیم و خلاصهٔ خبر به فارسی تولید می‌شود. در فاز فعلی قالب و واژه‌نامهٔ کنترل‌شده بر تولید آزاد اولویت دارد تا hallucination کمتر شود.

ترکیب چند خبر با deduplication و clustering انجام می‌شود. کپی یک خبر از چند سایت نباید چند رأی مستقل بسازد. تعارض، تعداد منابع، تازگی و اهمیت در Feature جدا ثبت می‌شوند. وقتی جمع‌آوری موفق است ولی خبر مرتبطی وجود ندارد، کیفیت `empty` است؛ `missing` فقط خرابی یا نبود فید است.

مدل زبان هرروز می‌تواند روی خبرهای تازه و برچسب‌های بالغ بازآموزی شود، اما ارزیابی زبان و ارزیابی سود دو مسئلهٔ جدا هستند. گیت فهم خبر شامل F1/Calibration و آزمون چندزبان/منبع است؛ گیت واکنش شامل OOS پس از هزینه؛ گیت گزارش فارسی شامل faithfulness و پوشش اعداد منبع است. خواندن بهتر خبر لزوماً Edge معاملاتی نمی‌سازد.

### منابع و scraping

ورودی‌ها می‌توانند API رسمی، RSS یا scraping دارای مجوز باشند. سیستم باید Terms، robots، rate limit، cache، شناسهٔ منبع و timestamp را رعایت کند. ادعای «غیرقابل‌ردیابی» یا دورزدن کنترل سایت جزو معماری نیست. Forex Factory یک منبع ممکن است، اما تنها حقیقت نیست؛ دادهٔ آن و تقویم MT5 جدا ذخیره و conflict آن‌ها گزارش می‌شود.

کلیدهای منبع خبر/اقتصاد باید در تنظیمات امن تعریف شوند؛ این سند هیچ مقدار Secret یا Credential را نمایش نمی‌دهد. گزینه‌های متداول برای پژوهش شامل APIهای اقتصادی رسمی، Trading Economics، FRED realtime/vintage، RSS منابع معتبر و MT5 Calendar است.

### پل تقویم MT5

فایل `services/trading-engine/mql5/ForexAiCalendarBridge.mq5` فقط تقویم را می‌خواند و معامله نمی‌کند:

1. در MT5 از `File → Open Data Folder` وارد `MQL5/Experts` شوید.
2. EA را کپی و در MetaEditor Compile کنید.
3. در `Tools → Options → Expert Advisors` آدرس `http://127.0.0.1:4000` را در WebRequest مجاز کنید.
4. EA را فقط یک بار برای هر account/server روی Chart وصل کنید و Secret پل را در ورودی EA وارد کنید؛ Secret نباید در README یا log قرار گیرد.

Bridge با `CalendarValueLast` و `change_id` کار می‌کند. اجرای اول checkpoint می‌سازد و backfill جعلی نمی‌کند؛ checkpoint فقط بعد از ارسال موفق batch جلو می‌رود. مقدارهای fixed-point بر یک‌میلیون تقسیم و `LONG_MIN` به null تبدیل می‌شوند. زمان server/offset و `actualAvailableAt` ثبت و Revision append-only می‌شود. برای میزبان remote از HTTPS و احراز هویت استفاده کنید. حذف checkpoint فقط با آگاهی از idempotency انجام شود.

### ترکیب با معامله

خبر و تقویم چهار نقش دارند: Feature عددی، blackout اطراف رویداد پراثر، کاهش confidence هنگام conflict/stale data، و برچسب‌گذاری واکنش تاریخی. مدل نباید Actual آینده را از تقویم برنامه‌ریزی‌شده بداند. خبرهای نامرتبط و ترجمهٔ تزئینی نباید وارد تصمیم شوند.

[بازگشت به فهرست](#toc)

<a id="rl"></a>
## RL و همکاری مدل‌ها

RL مخفف Reinforcement Learning، یعنی یادگیری تقویتی است. در این پروژه RL یک ربات دوم مستقل نیست؛ منتقدی است که با همان ۲۴۲ Feature، تصمیم Unified و نتیجهٔ معامله آموزش می‌بیند.

```text
Unified heads propose probabilities and Edge
                    │
                    ├── RL critic records Long/Short/Flat opinion
                    │
Coordinator chooses one controlled action
                    │
Demo trade/path matures
                    │
direction + entry timing + exit quality → signed reward
                    │
replay/walk-forward/stress → policy accepted or rejected
```

Actionهای مفهومی شامل هدف Long، هدف Short، Flat، Hold، tighten و partial/exit هستند؛ سازگاری دقیق Action space با نسخهٔ Policy کنترل می‌شود. Endpoint `/execute` در RL Lab عمداً `403` می‌دهد تا RL Risk Guard را دور نزند.

قرارداد reward فعلی:

```text
unified-demo-fast-profit-target-and-explicit-weight-v3
```

Reward:

- نتیجهٔ خالص پس از هزینه را پایه می‌گیرد؛
- MAE، زیان، Giveback و نگهداری بی‌دلیل بیش از پنج Bar را جریمه می‌کند؛
- سود مثبت سریع حداکثر سه Bar را با سقف محدود پاداش می‌دهد؛
- اگر جهت درست ولی خروج بد بوده، جهت را حفظ و خطا را به خروج نسبت می‌دهد؛
- اگر بعد از پنج دقیقه حتی `0.5R` حرکت مطلوب و نتیجهٔ مفید وجود نداشته باشد، با path معتبر می‌تواند `target_flat` شود؛
- Reward علامت‌دار را از Sample weight جدا می‌کند. وزن آموزش همیشه مثبت، محدود به ۰٫۵ تا ۱٫۵ و نرمال‌شده است؛ زیان بزرگ نباید همان Action بد را قوی‌تر کند.

Policy فقط وقتی وزن بیشتر می‌گیرد که روی Selection validation، walk-forward انتخاب، locked holdout مستقل و stress همان holdout، پس از هزینه و در چند رژیم بهتر باشد. قرارداد زمانی `chronological-source-window-purged-locked-holdout-v2` داده را به Train، فاصلهٔ purge/embargo، Selection validation، فاصلهٔ دوم و Locked holdout تقسیم می‌کند. Fit و انتخاب hyperparameter هرگز Locked holdout را نمی‌بینند؛ Policy پس از انتخاب freeze و فقط یک‌بار روی Holdout نهایی سنجیده می‌شود. هیچ transitionی اجازه ندارد از مرز پنجرهٔ replay، gap یا تعطیلی بازار عبور کند.

تجربهٔ هر معامله ذخیره می‌شود، اما چند نمونه برای Online learning قابل‌اعتماد کافی نیست. Policy version، feature hash، action/reward/temporal-split contract، symbol و cost assumptions باید دقیقاً سازگار باشند؛ ناسازگاری fail closed است. Fingerprint پایدار dataset، تنظیمات و replay بالغ نیز از Fit دوباره روی دادهٔ کاملاً یکسان جلوگیری می‌کند؛ رسیدن کندل/تجربهٔ بالغ تازه یا تغییر واقعی تنظیمات fingerprint را عوض می‌کند.

Offline-CQL مکمل PPO است، نه جایگزین یا Executor دوم. PPO محیط و replay خود را ارزیابی می‌کند؛ CQL فقط transitionهای terminal بازسازی‌شده از lifecycle واقعی Demo را می‌بیند و با OPE محافظه‌کارانه بررسی می‌شود. هر دو نظرشان را ابتدا با وزن صفر ثبت می‌کنند و فقط شواهد بالغ، هم‌قرارداد و مثبت می‌تواند سهم Advisory محدود بسازد. Diffusion و Expertهای عصبی نیز در `ModelPrediction` ثبت می‌شوند؛ Router فقط بازخورد بالغ را وزن می‌کند. بنابراین همکاری به‌صورت «clock/label/fill/cost/feedback مشترک، lineage جدا و وزن تطبیقی» است، نه جمع سادهٔ رأی‌ها یا میانگین‌گیری کور.

یادگیری روزانه/هفتگی/ماهانه به معنی پاک‌شدن حافظهٔ قبل نیست. مدل جدید از artifact یا replay سازگار warm-start می‌کند، ولی Champion قدیمی تا اثبات برتری حفظ می‌شود. Drift می‌تواند وزن متخصصان را تغییر دهد؛ حق ندارد گیت ایمنی را خاموش کند.

[بازگشت به فهرست](#toc)

<a id="execution"></a>
## ورود، خروج، Stop، Trailing و ریسک

### مسیر سفارش

`Signal → risk/check → risk/authorize → order plan/check → order/send → broker reconciliation`.

Trading Engine پیش از ارسال دوباره نوع حساب، symbol metadata، tick size/value، volume step، stop level، spread، SL/TP، RR، margin و idempotency را کنترل می‌کند. نتیجهٔ broker مرجع نهایی fill، قیمت، position و PnL است؛ رکورد داخلی با broker reconcile می‌شود.

### Stop، TP و Trailing

- هر سفارش باید Stop معتبر داشته باشد؛ TP نیز طبق تنظیم مسیر اجباری است.
- RR مؤثر پس از هزینه محاسبه می‌شود، نه فقط فاصلهٔ خام قیمت. هدف طراحی حداقل ۲R است، اما spread/slippage می‌تواند RR مؤثر را کاهش دهد و Block ایجاد کند.
- Stop بر پایهٔ ATR، ساختار، فاصلهٔ broker و حجم ریسک‌محور طرح می‌شود؛ lot از equity risk و tick value محاسبه می‌شود.
- محافظ MT5 Demo فقط می‌تواند Stop را به سمت کاهش ریسک ببرد؛ هرگز Stop را بازتر نمی‌کند.
- Break-even یا trailing تنها پس از شواهد مسیر و با حداقل فاصلهٔ broker اعمال می‌شود تا نویز یک‌کندلی زود Stop نزند.
- خروج اضطراری می‌تواند از افت مومنتوم، جهش spread، تعارض Headها، regime shift، خبر تازه، Giveback و عدم پیشروی زمانی استفاده کند؛ مدل Exit فعلاً پیشنهاددهنده است و محافظ قطعی حد ایمنی را اجرا می‌کند.

خروج صرفاً چون «معامله زمانی در سود بود» درست نیست؛ باید سود نسبت به هزینه، MFE، سرعت، volatility و احتمال ادامه سنجیده شود. در مقابل، نگهداری تا برگشت کامل به Stop نیز هدف نیست. مسیر تاریخی خروج با episodeهای واقعی backfill و سپس OOS ارزیابی می‌شود.

### گیت‌های سخت

- Auto-trade و مسیر اجرایی مجاز؛
- تشخیص معتبر Demo/Live و فعال‌سازی مستقل Live؛
- SL و TP معتبر، RR مؤثر و spread مجاز؛
- freshness بازار/خبر و blackout رویداد پراثر؛
- confidence و Edge حداقلی؛
- منع martingale و grid؛
- idempotency، snapshot تازه و broker reconciliation.

### محدودیت‌های نرم Demo

افت روزانه/کل، تعداد معامله، پوزیشن باز و باخت متوالی محدودیت‌های نرم‌اند و فقط در حالت صریح Demo unrestricted می‌توان بخشی از آن‌ها را برای پژوهش bypass کرد. اما حساب باید واقعاً Demo باشد و کنترل‌های فنی، دادهٔ stale، اعتبار سفارش، Stop/TP، idempotency و توقف اضطراری باقی می‌مانند. پیاده‌سازی Risk Rules مرجع نهایی است؛ توضیح قدیمی UI نباید به‌عنوان مجوز bypass confidence یا blackout واقعی تعبیر شود.

Reset امن Demo نسخهٔ ۲ تاریخچهٔ broker، PnL، تصمیم، تجربه، counter خام ریسک یا idempotency را پاک نمی‌کند. فقط state گذرای session و research epoch را آزاد می‌کند. دکمهٔ Reset راه فرار از شواهد زیان نیست.

### Live

برای Live چهار شرط مستقل لازم است: تنظیم Live، تأیید صریح کاربر، تشخیص حساب واقعی توسط MT5 و عبور Risk Guard. تغییر حساب در فایل تنظیمات نباید به‌طور خودکار مسیر Demo-unrestricted را به Live منتقل کند. قبل از Live، حداقل دورهٔ کافی Shadow/Demo، reconciliation بدون mismatch، آزمون emergency stop، backup، audit log و شواهد OOS لازم است.

[بازگشت به فهرست](#toc)

<a id="quick-start"></a>
## راه‌اندازی سریع

پیش‌نیازها: Windows، Node.js 22 یا جدیدتر، `pnpm` نسخهٔ ۹، Python سازگار با سرویس‌ها، MongoDB، MetaTrader 5 نصب و واردشده به حساب Demo، و دسترسی شبکهٔ محلی به پورت‌های پروژه.

در CMD داخل ریشهٔ پروژه:

```bat
start-all.cmd
```

این فرمان API، Dashboard، Worker، Telegram، MongoDB/وابستگی‌های لازم، Feature Engine، Trading Engine، Inference، Backtest، RL Lab و Model Training را هماهنگ بالا می‌آورد. Foundation model در صورت فعال‌بودن به‌شکل subprocess پژوهشی اجرا می‌شود.

فرمان‌های روزمره:

```bat
start-all.cmd status
stop-all.cmd app
stop-all.cmd
cleanup-storage.cmd
cleanup-storage.cmd apply
corepack pnpm census:fast-opportunity
corepack pnpm repair:market-data
corepack pnpm --filter @forex-ai/workers shadow:foundation
```

- `status` وضعیت PID، پورت، Heartbeat و پروفایل منابع را نشان می‌دهد.
- `stop-all.cmd app` فقط پردازش‌های برنامه را متوقف می‌کند.
- `stop-all.cmd` کل استک مدیریت‌شده را می‌بندد.
- `cleanup-storage.cmd` فقط گزارش می‌دهد؛ افزودن `apply` سیاست Retention را اعمال می‌کند.
- `census:fast-opportunity` سرشماری تاریخی M1 را از checkpoint ادامه می‌دهد؛ `-- --force-new` یک `asOf` تازه و immutable می‌سازد.
- `repair:market-data` همان ممیزی روزانهٔ محدود و بدون دسترسی سفارش را فوراً اجرا می‌کند؛ فقط کندل‌های بستهٔ واقعی MT5 را با MongoDB تطبیق می‌دهد و گزارش اتمیک می‌سازد.
- `shadow:foundation` jobهای Chronos و Kronos را سری و فقط Shadow اجرا می‌کند.

Worker زیر یک Supervisor تک‌نمونه‌ای اجرا می‌شود. خروج غیرمنتظره با backoff محدود `2/5/15/30/60` ثانیه حداکثر پنج بار در پنجرهٔ پانزده‌دقیقه‌ای بازیابی می‌شود؛ اجرای پایدار ده‌دقیقه‌ای شمارندهٔ crash را صفر می‌کند و crash-loop مدار را باز می‌کند تا restart بی‌نهایت رخ ندهد. Watchdog، «Process زنده» را از «Automation عملیاتی» جدا می‌کند: سه شکست API حالت `degraded_api` می‌سازد و هرگز با restart کور Worker فشار را بیشتر نمی‌کند؛ فقط وقتی API سالم است و heartbeat دقیق همان PID دست‌کم شش probe و سی ثانیه stale بماند، همان Child مالکیت‌سنجی‌شده وارد restart محدود می‌شود. `stop-all` پیش از توقف، stop marker مالکیت‌شده می‌نویسد تا توقف عمدی دوباره راه‌اندازی نشود. وضعیت زنده و آخرین Exit در `storage/runtime/workers-supervisor.state.json` و رخدادهای bounded در `storage/logs/workers-supervisor.events.jsonl` ثبت می‌شوند؛ `start-all.cmd status` نیز PID سرپرست/فرزند، طبقه‌بندی Watchdog، شمارنده‌های API/heartbeat، آمادگی عملیاتی، تعداد restart و زمان تلاش بعدی را جدا نشان می‌دهد. فعال‌بودن تنظیم معامله به‌تنهایی به معنی زنده‌بودن Automation نیست؛ فیلد `AutomationOperationalReady` باید هم‌زمان درست باشد.

ارتباط Worker با subprocessهای Python نیز fail-safe است: listenerهای `stdin/stdout/stderr` پیش از نوشتن نصب می‌شوند، `EPIPE`/`EOF` ویندوز به خطای کنترل‌شده تبدیل می‌شود، خروجی و زمان محدودند و مالک task فقط پس از بسته‌شدن واقعی child آزاد می‌شود. بنابراین بسته‌شدن زودهنگام Python نباید دیگر با `Unhandled 'error' event: write EOF` کل Worker را متوقف کند.

URLهای اصلی:

- Dashboard: [http://localhost:3000](http://localhost:3000)
- Dashboard مستقیم روی IP خود سرور: [https://185.250.249.75](https://185.250.249.75)
- آدرس hostname پشتیبان: [https://185-250-249-75.sslip.io](https://185-250-249-75.sslip.io)
- API health: [http://localhost:4000/v1/health](http://localhost:4000/v1/health)
- Swagger: [http://localhost:4000/docs](http://localhost:4000/docs)
- Trading health: [http://localhost:5002/health](http://localhost:5002/health)

### دسترسی امن از گوشی یا کامپیوتر شخصی

با اجرای `start-all.cmd`، دروازهٔ HTTPS مدیریت‌شدهٔ Caddy نیز بالا می‌آید. برای مشاهدهٔ پنل از بیرون VPS آدرس مستقیم خود سرور، یعنی `https://185.250.249.75`، را در مرورگر باز کنید و نام کاربری/رمز مشاهده‌گر را وارد کنید. به سایت واسط برای پیدا کردن پنل نیاز نیست. رمز واقعی عمداً در این سند نوشته نمی‌شود و باید فقط در تحویل خصوصی نگه‌داری شود.

- فقط TCP/443 عمومی است؛ Dashboard روی `127.0.0.1:3000` و API روی `127.0.0.1:4000` باقی می‌مانند.
- دسترسی خارجی فقط خواندنی است؛ Caddy همهٔ `POST/PUT/PATCH/DELETE/CONNECT/TRACE`ها را با 403 متوقف می‌کند.
- مرورگر خارجی داده‌ها را فقط از پراکسی هم‌مبدأ و allowlist‌شدهٔ `/api/read/*` می‌خواند؛ API، Swagger، Python و MongoDB مستقیماً منتشر نمی‌شوند.
- Caddy برای IP عمومی از پروفایل ACME کوتاه‌عمر `shortlived` متعلق به Let’s Encrypt استفاده می‌کند و آن را خودکار تمدید می‌کند؛ اعتبار کوتاه گواهی IP طبیعی است و به معنی موقتی‌بودن آدرس پنل نیست.
- اعتبارسنجی گواهی IP فقط با TLS-ALPN روی پورت 443 انجام می‌شود. endpoint قدیمی hostname در Site Block و سیاست صدور جدا باقی مانده است؛ شکست احتمالی صدور IP تنظیم گواهی hostname را جایگزین نمی‌کند.
- مسیر عمومی و بدون دادهٔ معاملاتی برای پایش لبه `/_ops/health` است.
- Apache/XAMPP موجود همچنان مالک پورت 80 است و به این داشبورد مربوط نیست؛ Caddy redirect و HTTP challenge روی پورت 80 ایجاد نمی‌کند.

برای تغییر رمز راه دور، دستور `tools\caddy\caddy.exe hash-password` را به‌صورت تعاملی اجرا کنید، خروجی bcrypt را فقط در `DASHBOARD_BASIC_AUTH_HASH` فایل `.env` بگذارید و استک را ری‌استارت کنید. از آرگومان plaintext در خط فرمان استفاده نکنید، چون ممکن است در history باقی بماند. مقدار `DASHBOARD_PUBLIC_IPV4` فقط باید IPv4 عمومی و استاندارد، بدون `https://`، پورت یا مسیر باشد؛ اسکریپت راه‌اندازی مقدار نامعتبر را پیش از اجرای Caddy رد می‌کند.

Health probe داشبورد مسیر سبک `/api/health` است؛ صفحهٔ اصلی برای Health probe استفاده نمی‌شود، چون گزارش‌ها و نمودارهای سنگین دارد. اگر صفحه خطای Client-side داد، ابتدا `start-all.cmd status`، سپس `/api/health` و `/v1/health` را بررسی کنید؛ Restart کورکورانه جای تشخیص سرویس ناسالم را نمی‌گیرد.

در پنل عامل‌ها، «رد گیت کیفیت پژوهشی» خرابی سرویس نیست و با وضعیت زرد/Shadow نمایش داده می‌شود؛ چنین مدل یا Policy تا اثبات OOS وزن صفر دارد. فقط خطای اجرای واقعی، heartbeat قدیمی یا Offline قرمز است. اگر Worker از دسترس خارج شود، کارت صف به‌جای نمایش انتظار و overdue زندهٔ جعلی، صریحاً `snapshot منجمد` و زمان آخرین heartbeat را نشان می‌دهد.

حالت کم‌حافظه سرویس‌ها را حذف نمی‌کند؛ Jobهای سنگین را سری می‌کند. در پروفایل میزبان ۸ CPU/۲۰GB نیز پژوهش‌های سنگین بهتر است هم‌زمان Fit نشوند تا API، MT5 و داشبورد پاسخ‌گو بمانند. مقدار مؤثر منابع را از `start-all.cmd status` بخوانید، نه از Snapshot قدیمی این سند.

بعد از Restart، اولین enqueue آموزش عصبی سنگین به‌طور پیش‌فرض ۳۰۰ ثانیه عقب می‌افتد تا due-checkهای Exit، Unified و RL ابتدا وارد صف priority-aware شوند. این grace فقط وارونگی اول راه‌اندازی را حل می‌کند؛ Fit فعال عمداً preempt نمی‌شود. inference عصبی Shadow با حداقل مرز ۶۰ ثانیه اجرا می‌شود و مقدار `UNIFIED_NEURAL_SHADOW_INFERENCE_INTERVAL_SECONDS=60` واقعاً همان cadence یک‌دقیقه‌ای را اعمال می‌کند.

[بازگشت به فهرست](#toc)

<a id="architecture"></a>
## معماری و مسیر تصمیم

```text
MT5 candles/ticks/spread/broker metadata       news + economic calendar
                 │                                      │
                 └──────────────┬───────────────────────┘
                                ▼
                point-in-time ingestion and quality checks
                                │
                 closed candles + availableTime only
                                ▼
          Unified state v7: 242 features, six timeframes + instrument identity
                                │
          ┌─────────────────────┼──────────────────────┐
          ▼                     ▼                      ▼
  5m/15m/30m heads      neural/sequence shadow    30-feature sidecar
  LightGBM baseline      TabM/TCN/PatchTST       impulse research only
          └─────────────────────┼──────────────────────┘
                                ▼
  adaptive horizon router + bounded expert router + factor calibrator + RL critic
                                │
                                ▼
            coordinator: Buy / Sell / No-trade + confidence + Edge R
                                │
                                ▼
       freshness → calendar/news → spread/cost → risk → MT5 Demo guard
                                │
                 ┌──────────────┴───────────────┐
                 ▼                              ▼
             order/position                  blocked reason
                 │
                 ▼
      broker reconciliation + path telemetry + exit protection
                 │
                 ▼
  immutable decision snapshot → closed outcome → scorecard/RL feedback/retrain
```

اصل معماری «یک Coordinator و یک مرجع ریسک» است. مدل‌ها می‌توانند چند متخصص باشند، اما چند حلقهٔ مستقل حق ندارند روی یک حساب بدون هماهنگی سفارش بفرستند. این دلیل وجود چند مدل تخصصی و درعین‌حال یک مسیر اجرایی واحد است.

ترتیب تصمیم زنده:

1. آخرین کندل بسته‌شده و timestamp معتبر گرفته می‌شود.
2. دادهٔ بازار، spread، خبر و تقویم از نظر freshness و کیفیت بررسی می‌شوند.
3. بردار ۲۴۲تایی با ترتیب ثابت و هویت صریح نماد/کلاس دارایی ساخته می‌شود.
4. Headهای ۵/۱۵/۳۰ دقیقه احتمال Buy، Sell و No-trade را می‌دهند.
5. Router با شواهد بالغ وزن افق‌ها را تنظیم می‌کند؛ در نبود شواهد به prior برمی‌گردد.
6. Factor calibrator فقط رأی جهت را به‌اندازهٔ محدود و بدون ساختن فرصت از هیچ تنظیم می‌کند.
7. RL critic نظر خود را با همان قرارداد state/action ثبت می‌کند.
8. هزینهٔ اجرا، Edge برحسب R، هماهنگی افق‌ها و خبر/کلندر محاسبه می‌شود.
9. Risk Guard و Trading Engine حساب، حجم، Stop، TP، spread و idempotency را دوباره کنترل می‌کنند.
10. سفارش یا دلیل دقیق No-trade ثبت می‌شود.
11. مسیر پوزیشن و نتیجهٔ نهایی به تصمیم زمان ورود وصل می‌شوند تا جهت، زمان ورود و خروج جداگانه ارزیابی شوند.

`SIGNAL_CANDLE_STALE` یعنی کندلی که مبنای تصمیم بوده از سقف سن مجاز گذشته است؛ این Block درست است، چون ارسال سفارش با سیگنال قدیمی می‌تواند تصمیم را به بازاری متفاوت اعمال کند. راه‌حل، رفع مشکل data sync/زمان broker است، نه خاموش‌کردن freshness.

[بازگشت به فهرست](#toc)

<a id="services"></a>
## سرویس‌ها، فناوری‌ها و پورت‌ها

| جزء | فناوری | پورت | مسئولیت |
|---|---|---:|---|
| `tools/caddy` + `config/Caddyfile` | Caddy 2.11.4 | 443 | HTTPS، Basic Auth، هدرهای امنیتی و پراکسی فقط‌خواندنی به Dashboard |
| `apps/dashboard` | Next.js 15، React 19 | 3000 | پنل، نمودارها و Control Center |
| `apps/api` | NestJS 11، Mongoose، Socket.IO | 4000 | قرارداد مرکزی، MongoDB، گزارش، تنظیمات، ریسک و Registry |
| `apps/workers` | Node/TypeScript | — | Scheduler، ingestion، training، inference، feedback و orchestration |
| `apps/telegram-bot` | Node/TypeScript | — | منوی ثابت، اعلان، نمودار و کنترل دومرحله‌ای |
| `services/feature-engine` | FastAPI/Python | 5001 | محاسبهٔ Featureهای تکنیکال |
| `services/trading-engine` | FastAPI/Python + MT5 | 5002 | خواندن broker، طرح/ارسال/حفاظت/تطبیق سفارش |
| `services/model-inference` | FastAPI/Python | 5003 | inference مدل‌های ثبت‌شده |
| `services/backtest-engine` | FastAPI/Python | 5004 | backtest و مقایسهٔ نسخه‌ها |
| `services/rl-lab` | FastAPI/Python | 5005 | PPO و Terminal Offline-CQL/OPE؛ اجرای مستقیم 403 |
| `services/model-training` | FastAPI/Python | 5006 | LightGBM، TabM، TCN، PatchTST، Causal SSM و مدل زبان خبر |
| MongoDB | پایگاه داده | 27017 | داده، lineage، تصمیم، معامله، مدل و تنظیمات |
| Redis | cache/هماهنگی | 6379 | صف/قفل/دادهٔ کوتاه‌عمر در مسیرهای استفاده‌کننده |
| `services/foundation-model` | Python CLI/subprocess | — | Chronos/TimesFM/Kronos پژوهشی |
| `services/specialist-models` | Python CLI/subprocess | — | Diffusion، Cross-Asset GNN و Candlestick Tiny-ViT آموزش‌پذیر CPU؛ TLOB فقط readiness؛ همه Shadow |

پروفایل سنگین فعلی از single-flight برای ساخت دیتاست یکسان و یک Scheduler سریِ priority/age-aware برای Fitهای سنگین استفاده می‌کند. Single-flight یعنی چند درخواست همسان یک Producer مشترک دارند و سه ماتریس بزرگ هم‌زمان ساخته نمی‌شود. Unified، RL، Exit و زبان خبر اولویت عملیاتی بالاتری از Challengerهای طولانی دارند؛ عمر انتظار مانع گرسنگی task قدیمی می‌شود و trigger تکراری همان task coalesce می‌شود. فقط یک Fit سنگین هم‌زمان اجرا می‌شود، زمان ورود/شروع/heartbeat و overdue در telemetry ثبت می‌شود و timeout هرگز lane را تا پایان واقعی Promise آزاد نمی‌کند؛ بنابراین برای سریع‌شدن، overlap پرخطر ساخته نمی‌شود.

[بازگشت به فهرست](#toc)

<a id="data"></a>
## داده، زمان علّی و پایگاه داده

قرارداد بازار `market-observation-v2` و Manifest دیتاست `dataset-manifest-v2` است. چهار زمان باید از هم جدا بمانند:

- `eventTime`: زمان رخداد اقتصادی/بازاری؛
- `availableTime`: نخستین لحظه‌ای که سیستم واقعاً مجاز بود داده را بداند؛
- `sourceTime`: timestamp اعلام‌شده توسط منبع؛
- `ingestionTime` و `processingTime`: ورود و پردازش داخل سامانه؛
- در دادهٔ MT5، `brokerTime` و offset آن نیز ذخیره می‌شوند.

قانون point-in-time: برای تصمیم در زمان `t` فقط رکوردی مجاز است که `availableTime <= t` باشد. کندل تا زمان بسته‌شدن کامل در Feature وارد نمی‌شود. Revisionهای تقویم append-only هستند؛ مقدار جدید، تاریخچهٔ چیزی را که مدل قبلاً دیده بازنویسی نمی‌کند. Hash معنایی دیتاست clockهای عملیاتی را حذف می‌کند اما نسخهٔ Feature، Label، هزینه و fast-profit metadata را دربر می‌گیرد.

Adapter تاریخچهٔ Specialist هر دو clock واقعی Trading Engine یعنی Unix-seconds در `timestamp` و ISO در `sourceTimestamp` را می‌پذیرد و در صورت اختلاف بیش از یک ثانیه ردیف را رد می‌کند. این مرز مانع می‌شود وجود ۱۸۰۰ کندل واقعی به‌علت تفاوت قالب زمان، اشتباهاً «تاریخچه ناموجود» گزارش شود یا clock ناسازگار وارد آموزش شود.

MongoDB اکنون ۳۲ مدل دامنه دارد:

| حوزه | Collection/Modelها |
|---|---|
| بازار و broker | `MarketCandle`, `MarketTick`, `Spread`, `BrokerSymbolMetadata` |
| خبر | `NewsRaw`, `NewsAiAnalysis`, `NewsCluster`, `NewsReaction` |
| اقتصاد کلان | `EconomicEvent`, `EconomicEventObservation`, `EconomicEventReaction`, `MacroSeries` |
| Feature و دیتاست | `TechnicalFeature`, `ModelFeature`, `DatasetManifest` |
| تصمیم و اجرا | `Signal`, `Order`, `Position`, `Trade`, `ExitLearningObservation`, `DemoExperience` |
| مدل و آموزش | `ModelVersion`, `ModelPrediction`, `UnifiedDecision`, `TrainingRun` |
| RL | `RlEpisode`, `RlPolicy`, `RlBacktest` |
| کنترل و عملیات | `RiskEvent`, `OperationalNotification`, `SystemLog`, `SystemSetting` |

دادهٔ گمشده هیچ‌وقت به‌طور خام «صفر» فرض نمی‌شود. Maskهای missing بخشی از Feature contract هستند. اگر تاریخچه، spread، volume، خبر یا تقویم کافی نباشد، رکورد باید `missing/partial/N/A` بماند یا از دیتاست حذف شود و علت حذف شمرده شود.

### آموزش هم‌زمان گذشته و بازار تازه

دیتاست Unified با قرارداد دو‌مقیاس زمانی ساخته می‌شود. برای هر Symbol، ۳۰٪ بودجهٔ ردیف‌ها از جدیدترین پنجرهٔ پیوستهٔ بازار و ۷۰٪ از ۱۵ پنجرهٔ پراکنده در تاریخ ۱۰۰٬۰۰۰ کندلی M1 می‌آید. بنابراین مدل هم رژیم تازه را می‌بیند و هم جهش‌ها، خبرها، سشن‌ها و شرایط کم‌نوسان گذشته را فراموش نمی‌کند. تخصیص پنجره‌ها deterministic است، در Manifest و hash دیتاست ثبت می‌شود و هر تغییر دادهٔ جدید dataset version تازه می‌سازد.

در Fit، تازگی به‌صورت نمایی و جداگانه برای هر Symbol وزن می‌گیرد: نیمه‌عمر پیش‌فرض ۳۰ روز، کف ۰٫۸۵ و سقف ۱٫۲۵ است. این کف اجازه نمی‌دهد تاریخچه پاک یا بی‌اثر شود و سقف نیز مانع می‌شود یک روز یا یک رژیم جدید مدل را ناگهان منحرف کند. این وزن فقط برای Fit است؛ Validation، Locked holdout و Stress همچنان از وزن uniqueness-only استفاده می‌کنند. پس سازگاری سریع‌تر با حال بازار، معیار OOS را مصنوعی بهتر نمی‌کند.

برای Headهای شدیداً نامتوازن، نخستین Fold ممکن است در Warm-up اولیه هنوز یکی از کلاس‌های Sell/No-trade/Buy را ندیده باشد. Planner با قرارداد causal label-complete prefix، فقط مرز پایان Train اولیه را تا نخستین timestampی که هر سه کلاس در **گذشتهٔ همان مرز** مشاهده شده‌اند جلو می‌برد و در عوض بلوک‌های Calibration/Validation بعدی را کوچک‌تر می‌کند؛ Locked holdout، purge و embargo جابه‌جا یا ضعیف نمی‌شوند. اگر بعد از این Warm-up شواهد OOS کافی باقی نماند، چرخه صریحاً رد می‌شود. این اصلاح خطای فنی `WALK_FORWARD_TRAINING_SPLIT_MISSING_LABEL_CLASS` را بدون oversampling تصادفی، نشت آینده یا شل‌کردن گیت سود حل می‌کند.

سرشماری fast-profit هر روز با `asOf` ثابت به‌روز می‌شود و فرصت‌های بالغ گذشته را مرور می‌کند. دادهٔ تازه نیز پس از بسته‌شدن کامل افق و مشخص‌شدن outcome وارد چرخهٔ بعدی می‌شود؛ نمونهٔ هنوز بالغ‌نشده هرگز به‌عنوان برد/باخت آموزش داده نمی‌شود. PPO قرارداد `source-window-and-exact-m1-contiguity-v1` را می‌گیرد: هر پنجرهٔ تاریخی یک Episode واقعی است و گذار بین دو پنجره، آخرهفته یا فاصلهٔ زمانی دقیقاً Block می‌شود؛ بنابراین جهش مصنوعی قیمت به Reward تبدیل نمی‌شود. Offline-CQL فقط معاملهٔ Demo بسته‌شده را مصرف می‌کند. Diffusion/GNN/Vision تا هشت پنجرهٔ مستقل موجود را بدون bridge مصرف می‌کنند؛ sampler هم نردبان نزدیکِ بدون هم‌پوشانی و هم نقاط دور تاریخ را probe می‌کند تا کمبود موقت backfill پنجره‌های قابل‌استفادهٔ نزدیک را حذف نکند. fingerprint قرارداد `specialist-input-fingerprint-v1` تمام داده، supervision، تنظیمات، قراردادها و نسخهٔ کد مؤثر را قفل می‌کند و اگر هیچ ورودی عوض نشده باشد Fit و آزمون تکراری Locked-OOS صریحاً `skipped_unchanged` می‌شود. مدل‌های pretrained Foundation بازآموزی محلی نمی‌شوند؛ یک job مستقل Rolling-Origin آن‌ها را روی مبدأهای قدیمی و اخیر M15 با آیندهٔ کاملاً نگه‌داشته‌شده ارزیابی می‌کند و مسیر جاری نیز بازخورد prequential زنده می‌سازد.

فاصلهٔ بازبینی RL برابر ۱۸۰۰ ثانیه است. Registry، Worker و `.env` همگی همین حداقل/گام را می‌پذیرند؛ این به معنی Fit اجباری نیم‌ساعته نیست: fingerprint بدون تغییر باعث skip صریح می‌شود. TabM، TCN، PatchTST و Causal SSM چهار task مستقل در Scheduler اولویت/عمر دارند. برای هرکدام از TCN/PatchTST/SSM، Worker پیش از اولین Fit دیتاست واقعی هر سه افق را با یک `asOf` ثابت یک‌بار می‌سازد و در Attempt اتمیک `unified-sequence-slice-attempt-v2` به‌صورت stage پایدار و checksum‌شده نگه می‌دارد. در هر نوبت صف فقط یک Head از ۵/۱۵/۳۰ دقیقه دقیقاً همان bytes منجمد را مصرف می‌کند؛ late-ingest یا backfill نمی‌تواند وسط Bundle داده را عوض کند. Bundle ID، `asOf`، lineage، byte length و SHA-256 پس از ری‌استارت ثابت می‌مانند؛ stage گمشده/خراب کل Attempt نیمه‌کاره را fail-closed باطل می‌کند و Bundle تازه می‌سازد، بنابراین Headهای ناهم‌داده هرگز ترکیب نمی‌شوند. Head کامل دوباره Fit نمی‌شود و اعلان نهایی فقط پس از terminal شدن هر سه Head صادر می‌شود. همچنان فقط یک Fit سنگین هم‌زمان مجاز است، اما Unified، RL، زبان خبر، Exit، Foundation، Census و Specialistها بین Headهای عصبی فرصت اجرا می‌گیرند و وضعیت صف/overdue و «Headهای کامل‌شده از ۳» قابل مشاهده است؛ درصد Epoch ناشناخته هرگز به‌صورت پیشرفت جعلی نمایش داده نمی‌شود.

برای اینکه خاموشی Worker بیش از tail معمول ۳۰۰ کندلی در تاریخچه سوراخ نسازد، job روزانهٔ `market_data_gap_repair` فهرست واقعی ۲۰۰۰ کندل بستهٔ اخیر هر Symbol/Timeframe را از خود MT5 می‌گیرد و همان فهرست را idempotent در Mongo upsert می‌کند. چون مبنا کندل‌های موجود در broker است، تعطیلی آخرهفته به‌اشتباه «gap» محسوب نمی‌شود. این job فقط داده را ترمیم می‌کند، هیچ endpoint سفارش را صدا نمی‌زند، زیر Disk Guard و صف سنگین سری است و شاهد آن در `storage/runtime/market-data-gap-repair.last.json` می‌ماند.

Backfill عمیق با قرارداد `market-data-deep-backfill-v2` نیز خودکار اما کم‌فشار است: هر نوبت پیش‌فرض فقط دو صفحه را در صف سنگین سری و با پایین‌ترین اولویت می‌گیرد، برای هر Symbol/Timeframe هم `nextStartPosition` و هم قدیمی‌ترین timestamp پذیرفته‌شده را اتمیک checkpoint می‌کند و پس از قطع دقیقاً از همان مرز ادامه می‌دهد. overlap ناشی از جلوآمدن سرِ تاریخ MT5، ردیف تکراری و صفحهٔ خارج از cursor حذف می‌شود؛ cursor فقط بعد از upsert موفق جلو می‌رود. Disk Guard پیش از هر صفحه دوباره بررسی می‌شود و این مسیر `executionAuthority=false` دارد.

بازسازی Feature نیز یک درخواست بزرگ و شکننده نیست. قرارداد `technical-feature-rebuild-slice-v1` در هر نوبت فقط یک صفحهٔ حداکثر ۵٬۰۰۰ کندلی از یک محدودهٔ زمانی ثابت را می‌سازد و `rangeStart/rangeEnd`، cursor درخواست/بعدی، تعداد هدف/پردازش‌شده و وضعیت completion را برمی‌گرداند. Worker فقط پاسخ دقیق و سازگار را اتمیک checkpoint می‌کند؛ Timeout یا Restart cursor را جلو نمی‌برد و Retry همان صفحه idempotent است. Insert شدن داده داخل محدوده، attempt فیچر را بدون پاک‌کردن پیشرفت کندل‌ها از نو snapshot می‌کند. فیچر زنده و Backfill هر دو نسخهٔ `technical-features-v4-bounded-240` را با میدان دید علّی صریحِ کندل جاری + حداکثر ۲۳۹ کندل قبل می‌سازند، بنابراین نتیجه به مرز صفحه یا state پنهان EMA وابسته نیست. کلید `(symbol,timeframe,timestamp)` در Mongo یکتا است و راه‌انداز Index پیش از ساخت آن وجود duplicate را fail-closed ممیزی می‌کند. Snapshot در مسیر `MARKET_DATA_BACKFILL_REPORT_PATH` می‌ماند؛ فرمان `pnpm backfill:market-data` نیز همین slice محدود و ادامه‌پذیر را دستی اجرا می‌کند، نه یک بارگذاری نامحدود در RAM.

### دادهٔ توالی

قرارداد sequence برابر `causal-sequence-v1` است: طول ۶۴، cadence شصت‌ثانیه، شکل `B × T × F`، بدون padding، فقط در یک Symbol، با reset روی gap/تغییر پنجره و شرط `availableTime <= stepTime`. زمان تعطیلی بازار به‌عنوان کندل جعلی وارد نمی‌شود.

[بازگشت به فهرست](#toc)

<a id="models"></a>
## مدل‌ها و نقش واقعی هرکدام

### ۱. Unified LightGBM/Hurdle

Baseline جدولی اصلی با state مشترک و سه Head برای ۵، ۱۵ و ۳۰ دقیقه است. Hurdle ابتدا قابل‌معامله‌بودن/No-trade را از جهت جدا می‌کند تا کلاس Flat غالب، یادگیری Buy/Sell را خراب نکند. خروجی خام مدل مجوز معامله نیست؛ Coordinator، هزینه و گیت ریسک روی آن اعمال می‌شوند.

### ۲. TabM

شبکهٔ عصبی ویژهٔ دادهٔ جدولی و Challenger نسخهٔ Unified است. همان split، Feature contract، Label، هزینه و گیت Baseline را مصرف می‌کند تا مقایسه منصفانه باشد. اجرای موفق Epoch به معنی ارتقا نیست؛ باید Champion را خارج از نمونه شکست دهد. خطاهای `ATTRIBUTE_ERROR` قدیمی یک خطای فنی آموزش بودند، نه «رد کیفیت»؛ چرخه‌ای که Fit کامل نشده معیار معتبر تولید نمی‌کند.

در Windows یک اختلاف ریشهٔ Artifact نیز اصلاح شده است: Python مسیر نسبی `MODEL_ARTIFACTS_DIR` را نسبت به ریشهٔ پروژه می‌سازد، درحالی‌که Worker با current working directory پوشهٔ `apps/workers` اجرا می‌شود. تابع `neuralArtifactRoot()` اکنون مسیر نسبی را نسبت به ریشهٔ پروژه resolve، مقایسه را در Windows case-insensitive و خروج از root را رد می‌کند؛ سپس نام فایل موردانتظار و SHA-256 ثبت‌شده را اعتبارسنجی می‌کند. این اصلاح فقط بارگذاری Artifact را درست می‌کند و گیت کیفیت را دور نمی‌زند.

### ۳. TCN و PatchTST-lite

TCN شبکهٔ کانولوشنی علّی و PatchTST مدل Transformer مبتنی بر patchهای زمانی است. هر دو sequence ۶۴گامی را می‌بینند و برای مومنتوم، تغییر رژیم، فشردگی و حرکت سریع طراحی شده‌اند. Encoder مشترک می‌تواند پیش‌آموزش causal masked داشته باشد و سپس هم Head اصلی جهت و هم Headهای کمکی fast-profit را آموزش دهد. Head کمکی زمان اولین رسیدن به 1R/1.5R/2R، جهت سریع، tradeability، MFE و MAE را پیش‌بینی می‌کند؛ خروجی آن فقط با قرارداد `fast-profit-multitask-sequence-v1` پذیرفته می‌شود. `executionAllowed=false` برای این Agentها یعنی Research inference؛ خاموش‌بودن اختیار سفارش ایراد نیست. اگر inference پژوهشی در تنظیمات غیرفعال شود، Dashboard باید آن را به‌عنوان Challenger غیرفعال نشان دهد، نه مدل اصلی خراب.

### ۳.۱. Causal SSM

Challenger با معماری `causal_ssm_v1` یک **State Space Model علّی قطری** بومی PyTorch است: state را از چپ به راست روی ۶۴ کندل بسته‌شده به‌روزرسانی می‌کند، decay آن محدود و پایدار است و هیچ مشاهدهٔ آینده‌ای وارد scan نمی‌شود. ورودی، split، normalization هر Fold، وزن uniqueness/speed، Head اصلی و Headهای fast-profit آن دقیقاً با TCN/PatchTST هم‌قرارداد است؛ بنابراین مقایسهٔ OOS معنی‌دار می‌ماند. این پیاده‌سازی عمداً «Mamba رسمی» نامیده نمی‌شود؛ بستهٔ رسمی Mamba به محیط Linux/CUDA متکی است و روی میزبان Windows/CPU فعلی به‌صورت معتبر نصب نشده است.

آموزش SSM با `pnpm train:ssm` یا Scheduler مشترک انجام می‌شود. Artifact فقط وقتی بارگذاری می‌شود که checksum، architecture، lineage، قرارداد Feature/Label و پرچم‌های `researchOnly=true`, `executionAllowed=false` همگی درست باشند. خروجی آن مانند سایر Challengerها وارد `ModelPrediction` و feedback بالغ می‌شود و فقط پس از شواهد کافی می‌تواند رأی Advisory محدود در Coordinator دمو بگیرد؛ خود SSM همچنان سفارش نمی‌فرستد.

### ۴. مدل فرصت سریع Stage-A

این مدل با ۲۴۲ Feature اصلی و ۳۰ Feature ساختار بازار بررسی می‌کند آیا یک فرصت سریع و هزینه‌آگاه در پنج کندل آینده وجود دارد. جهت Buy/Sell فقط برای ممیزی ذخیره می‌شود و Stage-A حق تعیین جهت یا ارسال سفارش ندارد.

Stage-A نیز pooled نیست: در هر نوبت فقط ردیف‌های یک `trainingSymbol` را می‌پذیرد، Artifact همان نماد را می‌سازد و با checkpoint اتمی بین `EURUSD/GBPUSD/USDJPY/XAUUSD/DJIUSD` نوبت‌دهی می‌کند. هویت نماد در بخش ۲۴۲‌تایی و Sidecar سی‌ویژگی هر دو دقیقاً اعتبارسنجی می‌شوند؛ ردیف مخلوط، Artifact قدیمی یا درخواست بدون نماد پیش از Fit رد می‌شود. این نوبت‌دهی عمداً یک Fit سنگین در هر چرخه انجام می‌دهد تا تاریخ عمیق هر نماد بررسی شود ولی صف RL، Exit، Backfill و مدل‌های عصبی برای ساعت‌ها گرسنه نماند.

### ۵. Foundation model

Provider پیش‌فرض پژوهشی Amazon Chronos با checkpoint `amazon/chronos-bolt-tiny` است و رفتار Chronos-Bolt/Chronos-2 حفظ شده است. TimesFM اختیاری و فقط با پکیج رسمی `timesfm==2.0.2` و مدل `google/timesfm-2.5-200m-pytorch` فعال می‌شود. سقف context سرویس ۲۰۴۸ و horizon پیش‌فرض ۳۲ است؛ خود مدل سقف context برابر ۱۶٬۳۸۴ و سقف quantile-head horizon برابر ۱٬۰۲۴ دارد. چند سری کنار هم به معنی مدل joint multivariate نیست؛ Provider هر سری را مستقل forecast می‌کند.

نصب Providerهای اختیاری در محیط جدا:

```powershell
python -m pip install -r services/foundation-model/requirements-timesfm.txt
python -m pip install -r services/foundation-model/requirements-timesfm-xreg.txt
```

حالت local-only باید صریح انتخاب شود؛ اگر package یا checkpoint محلی موجود نباشد، سرویس خطای روشن می‌دهد و نباید بی‌صدا دانلود یا به Provider دیگری fallback کند.

Kronos-mini نیز با adapter رسمی و fail-closed اضافه شده است. کد رسمی در commit `67b630e67f6a18c9e9be918d9b4337c960db1e9a` زیر `storage/vendor/Kronos` و checkpointهای `NeoQuasar/Kronos-mini` و `NeoQuasar/Kronos-Tokenizer-2k` در cache محلی نگه‌داری می‌شوند. Runtime هیچ clone یا download انجام نمی‌دهد و فقط `local_files_only=true` را می‌پذیرد. ورودی آن OHLC بسته‌شدهٔ M15 و `tickVolume` بروکر است؛ این حجم فقط proxy فعالیت همان بروکر است و حجم متمرکز بازار فارکس نامیده نمی‌شود. برای کنترل CPU سقف context برابر ۵۱۲، horizon برابر ۱۶ و مسیرهای sampling برابر ۳ تا ۱۶ است. نتیجه شامل احتمال جهت، q10/median/q90 مسیر قیمت و Audit محافظه‌کارانهٔ first-passage برای 1R/1.5R/2R است؛ همه با `researchOnly=true`, `shadowOnly=true`, `executionAllowed=false` ثبت می‌شوند.

Chronos، Kronos و TimesFM Expertهای مستقل‌اند. خطای job اختیاری، اجرای jobهای دیگر را خراب نمی‌کند و jobها زیر heavy-research lock کاملاً سری اجرا می‌شوند تا دو مدل CPU هم‌زمان RAM را اشغال نکنند. هر عضو اختیاری `FOUNDATION_MODEL_JOBS` می‌تواند `intervalSeconds` صحیح بین ۹۰۰ و ۶۰۴٬۸۰۰ و یک `revision` دقیق ۴۰-hex داشته باشد؛ revision با `FOUNDATION_MODEL_REVISION` به Provider منتقل می‌شود. cadence فقط اجرای live همان Provider را در حافظه محدود می‌کند، اجرای اول را مجاز می‌داند و به ارزیابی تاریخی Rolling-Origin دست نمی‌زند. همهٔ Providerها تا جمع‌شدن feedback بالغ و هم‌قرارداد وزن صفر دارند؛ pretrained بودن یا محبوبیت مقاله دلیل دخالت در سفارش نیست.

ارزیابی تاریخی Foundation با قرارداد `foundation-rolling-origin-evaluation-v1` روزانه و زیر همان صف سنگین اجرا می‌شود. Worker تا ۴۰٬۰۰۰ کندل M15 موجود هر نماد را در صفحه‌های ۵٬۰۰۰تایی و بدون پاسخ نامحدود می‌خواند، سپس در هر چرخه حداکثر ۲۰ مبدأ را از بخش‌های قدیمی و جدید این تاریخ انتخاب می‌کند؛ مدل فقط ۲۵۶ کندل بستهٔ پیش از مبدأ را می‌بیند و چهار کندل آینده صرفاً برای Outcome نگه داشته می‌شوند. Snapshot اتمیک در `storage/runtime/foundation-historical-evaluation.json` شامل تعداد نمونه و روز مستقل، Hit فعال، بازده جهت‌دار پس از هزینه، Brier سه‌کلاسه، MAE در برابر پیش‌بینی صفر و پوشش بازهٔ احتمالاتی است. پنل برای هر Provider سه نمودار مستقل جهت/بازده، بهبود MAE و پوشش بازه نمایش می‌دهد و مقدار ناموجود را `N/A` نگه می‌دارد.

این Snapshot صریحاً `promotionEvidence=false` و `executionAllowed=false` دارد. یعنی نتیجهٔ خوب تاریخی فقط برای تشخیص و مقایسه است و به‌تنهایی وزن Router، Promote یا سفارش ایجاد نمی‌کند؛ وزن فقط از بازخورد بالغ prequential با نماد، افق، رژیم و Outcome contract یکسان ساخته می‌شود. اجرای دستیِ bounded:

```powershell
corepack pnpm --filter @forex-ai/workers evaluate:foundation-history
```

Kronos چهار کانال قیمت را مستقل تولید می‌کند و ممکن است در خروجی خام، `High` از بدنه پایین‌تر یا `Low` از بدنه بالاتر باشد. Adapter با قرارداد `minimal-positive-ohlc-feasible-cone-v1` فقط `High/Low` مثبت را به نزدیک‌ترین هندسهٔ معتبر کندل Project می‌کند و هرگز `Open/Close` را تغییر نمی‌دهد؛ قیمت غیرمثبت، timestamp ناسازگار یا shape نامعتبر همچنان Fail-closed و حذف می‌شود. برای جلوگیری از پنهان‌شدن ضعف مدل، `projectedOhlcPathCount`، `rejectedInvalidOhlcPathCount` و علت‌های رد هر مسیر در `pathDistribution` ذخیره می‌شوند.

Snapshot واقعی ۲۰۲۶-۰۸-۰۹ صرفاً برای ممیزی تاریخی: Chronos-Bolt-tiny روی ۴۰ مبدأ/۱۹ تصمیم فعال، Hit برابر ۳۶٫۸۴٪ و بازده پس از هزینه حدود منفی ۰٫۷۷٪ داشت و MAE آن از baseline «بازده صفر» بدتر بود. Kronos-mini پس از اعتبارسنجی و Projection صریح OHLC روی ۲۰ مبدأ/۱۵ تصمیم فعال، Hit برابر ۶۶٫۶۷٪ و بازده پس از هزینه حدود مثبت ۰٫۶۷٪ داشت؛ اما فقط ۸ روز مستقل و پوشش بازهٔ ۴۵٪ دارد. این تعداد برای اتکا یا وزن اجرایی کافی نیست و طبق قرارداد، هر دو نتیجه `promotionEvidence=false` و `executionAllowed=false` می‌مانند تا feedback زندهٔ بالغ، چند رژیم و روزهای مستقل بیشتری جمع شود.

شروع و پایان این job با منبع مستقل `foundation_historical_evaluation` در گزارش عملیاتی/تلگرام ثبت می‌شود. گزارش تعداد مبدأ و شاهد انباشته، Providerهای ارزیابی‌شده/مسدود/خطادار و برای هر Provider نمونه، Hit، بازده خالص، بهبود MAE و پوشش را نشان می‌دهد و صریحاً می‌گوید این نتیجه وزن Router یا مجوز سفارش نیست.

قرارداد covariate علّی TimesFM برابر `timesfm-xreg-causal-v1` است. Covariate آینده فقط وقتی مجاز است که در لحظهٔ تصمیم واقعاً معلوم باشد؛ مانند تقویم زمان‌بندی‌شده، نه Actual آینده. اگر Provider نتواند این قرارداد را تضمین کند، fail closed می‌شود و covariate را نادیده می‌گیرد. Quantileهای `q10` تا `q90` برای عدم‌قطعیت‌اند، نه تضمین بازهٔ قیمت.

### ۶. مدل محلی زبان خبر

مدل چندزبانه headline/body، زبان، نوع رویداد، دارایی/ارزهای مرتبط، جهت، شدت، تازگی، منبع و confidence را استخراج می‌کند. ترجمهٔ فارسی لایهٔ گزارش است؛ Featureهای معاملاتی باید از ساختار و اعداد منبع ساخته شوند تا خطای ترجمه تصمیم را تغییر ندهد.

بازآموزی ساعتی یک corpus محدود اما teacher-stratified می‌سازد: نمونه‌های دارای برچسب معلم مستقل پیش از پرکردن ظرفیت با برچسب‌های ضعیف/محلی رزرو می‌شوند، سپس تازگی اعمال می‌شود. `LOCAL_LANGUAGE` در Query، نگهبان درون‌پردازش و Retention نهایی حذف می‌شود تا خروجی قبلی خود مدل دوباره به‌عنوان حقیقت وارد آموزش، fingerprint یا split نشود. `asOf` هم Analysis آینده و هم Raw خبر آینده را حذف می‌کند و زمان قابل‌استفادهٔ هر ردیف برابر دیرترین زمان Raw availability و `analyzedAt` است؛ بنابراین teacher قدیمی با backfill جدید به گذشته نشت نمی‌کند. Dedup محتوا در صورت تعارض، برچسب مستقل را برچسب ضعیف ترجیح می‌دهد.

### ۷. Unified PPO RL Critic

PPO با همان state و قرارداد Action نقش منتقد/Meta-policy دارد. از تجربهٔ واقعی Demo، نتیجهٔ جهت، زمان ورود، خروج و مسیر MFE/MAE/Giveback یاد می‌گیرد. Policy ردشده در Shadow می‌ماند؛ مستقیم روی MT5 اجرا نمی‌شود. جزئیات در [بخش RL](#rl) آمده است.

### ۷.۱. Terminal Offline-CQL

مسیر `discrete-cql-terminal-v1` یک Offline RL محافظه‌کارانه و **terminal contextual** است، نه یک trajectory چندمرحله‌ای خیالی. هر transition فقط از معاملهٔ جهت‌دار واقعاً اجرا و بسته‌شدهٔ MT5 Demo ساخته می‌شود: state زمان تصمیم، Action ثبت‌شده، احتمال رفتار همان لحظه، reward خالص و exit-aware، زمان بسته‌شدن، و اولین state هم‌نسخه پس از Close. اگر probability، next-state، timestamp یا lineage ناقص باشد نمونه حذف می‌شود. Hold فقط baseline دقیق صفر در شبکه است و به‌عنوان سفارش جعلی بروکر وارد corpus نمی‌شود.

مدل MLP سه Action را با جریمهٔ CQL آموزش می‌دهد و split زمانی ۶۰/۲۰/۲۰ دارد. WIS، Doubly Robust، bootstrap lower bound، effective sample size و Stress-OPE باید کیفیت را تأیید کنند. Artifact با checksum و انتشار اتمیک مقاوم به قفل ویندوز ذخیره می‌شود. نتیجه `offline_cql_shadow` است: هیچ اختیار سفارش ندارد و فقط پس از شواهد بالغ هم‌قرارداد ممکن است رأی Advisory محدود دمو بگیرد. GRPO عمداً پیاده‌سازی اجرایی نشده، چون grouped counterfactual trajectory واقعی نداریم؛ ساختن آن‌ها از روی حدس، leakage و reward hacking ایجاد می‌کند.

از ۱۱ اوت ۲۰۲۶، Artifactهای checksumدار Offline-CQL یک مسیر inference جاری مستقل نیز دارند: `offline-cql-exact-current-prequential-shadow-v1`. این مسیر همان ردیف دقیق M1/افق ۵ دقیقهٔ Unified، همان ۲۴۲ Feature، همان next-open fill، هزینه، حداقل 2R و زمان بلوغ را مصرف می‌کند و برای هر کندل `ModelPrediction` قابل‌برچسب‌گذاری می‌سازد. Policy ردشده فقط با `allow_rejected_shadow` و وزن مستقیم صفر دیده می‌شود؛ حتی Policy قبول‌شده نیز پیش از شاهد بالغ مثبت هیچ وزن Demo نمی‌گیرد. هیچ Outcome خلاف‌واقع یا trajectory ساختگی برای CQL/GRPO تولید نمی‌شود.

### ۸. Exit challenger

مدل خروج از episodeهای تاریخی و مسیر معامله پیشنهاد Hold، tighten، partial یا exit می‌دهد. فعلاً recommendation-only است. حفاظت قطعی MT5 مستقل است تا خرابی یا Drift مدل Stop را بازتر نکند.

Exit learner نیز با قرارداد `single-symbol-exit-policy-v1` برای هر نماد Estimator جدا می‌سازد. API پیش از sampling روی همان نماد فیلتر می‌کند، Worker با checkpoint پایدار نمادها را round-robin می‌کند و Python درخواست بدون `training_symbol` یا ردیف‌های مخلوط را رد می‌کند. کمبود observation یک نماد با episode نماد دیگر پر نمی‌شود؛ آن نماد تا رسیدن به حداقل position/OOS evidence در حالت Waiting/Shadow می‌ماند.

### ۹. سبد متخصص‌ها، MoE و Conformal

Endpoint `GET /v1/models/experts/portfolio` یک registry واقعی برای الگوریتم‌های جاری و کاندیداهای آینده می‌سازد و `GET /v1/models/experts/router` نمای فیلترشدهٔ chart-ready آن است. Router با قرارداد `bounded-demo-advisory-algorithm-moe-v2` یک MoE در سطح **الگوریتم** است؛ یعنی برای هر `symbol + timeframe + horizon + session/regime + outcomeContract` عملکرد LightGBM، TabM، TCN، Causal SSM، PatchTST، Chronos، TimesFM، Kronos، Diffusion، Cross-Asset GNN، Candlestick Vision و Offline-CQL را جدا می‌سنجد. فقط `feedbackEligible=true` با `maturedAt` معتبر، قرارداد صریح Label/Feedback/Fill/Cost و lineage جدا پذیرفته می‌شود؛ fallback legacy مجاز نیست.

مرحلهٔ کامل حداقل ۴۸ prediction بالغ، ۲۴ Action فعال، سه روز مستقل، freshness چهارده‌روزه، بازده جهت‌دار مثبت و Wilson lower-bound بهتر از شانس می‌خواهد. حداقل دو Expert واجد شرایط باید حاضر باشند؛ وزن پژوهشی هرکدام حداکثر ۶۰٪، floor برابر ۵٪ و سهم ثابت تنوع ۱۰٪ است و Drift روز/هفته/ماه آن را shrink می‌کند. برای اثر Demo، cold-start سخت‌گیرانهٔ ۱۲/۶/۲ و سقف ۳٪ هر متخصص داریم؛ سهم کامل هر متخصص حداکثر ۱۰٪ و مجموع رأی خارجی همراه RL حداکثر ۱۵٪ است. `shadowOnly=true/executionAllowed=false` در Portfolio یعنی Router خودش Executor نیست؛ Coordinator تنها مصرف‌کنندهٔ مجاز رأی bounded است.

تاریخچهٔ وزن از feedback بالغ به‌صورت علّی بازسازی می‌شود؛ هر نقطه فقط شواهد قبل از زمان خودش را می‌بیند و اتصال بین scope یا lineage متفاوت ممنوع است. Query شواهد یک پنجرهٔ ۳۱روزهٔ bounded با سقف ۱۲۰هزار ردیف و watermark پوشش دارد؛ truncation پنهان نمی‌شود. دو خروجی فقط وقتی با هم رقابت می‌کنند که clock، نماد، افق و قرارداد Outcome دقیقاً یکسان باشد؛ در غیر این صورت جدا می‌مانند.

مسیر سفارش دیگر گزارش کامل و سنگین Portfolio را محاسبه نمی‌کند. Endpoint داخلی `GET /v1/models/experts/coordinator-router?symbol=...` برای هر نماد یک materialization کوچک و پایدار در `SystemSetting` دارد؛ miss اول فوری و با وزن صفر برمی‌گردد، refresh به‌صورت single-flight در پس‌زمینه انجام می‌شود، Snapshot تازه ۵ دقیقه و stale کنترل‌شده حداکثر ۱۵ دقیقه اعتبار دارد و پس از آن fail closed می‌شود. گزارش کامل Dashboard نیز durable SWR با TTL پانزده‌دقیقه‌ای و stale نمایشی حداکثر ۲۴ ساعت است و سن/کامل‌بودن/refresh آن را صریح نشان می‌دهد. Evidence سی‌ویک‌روزه پیش از خروج از Mongo بر پایهٔ scope، lineage و باکت زمانی مستقل de-overlap می‌شود و برای هر cohort سقف منصفانه دارد؛ بنابراین رشد تعداد prediction نه API را قفل می‌کند و نه کل وزن‌ها را به‌علت عبور یک سقف سراسری صفر می‌کند. Evidence ناقص یا contract-incompatible همچنان هرگز وزن نمی‌سازد.

وضعیت قابلیت‌ها سه محور مستقل دارد: `operationalState` مانند active/collecting_feedback/queued_training/quality_rejected/blocked_data، `authorityState` مانند coordinator/bounded_demo_advisory/feature_provider/monitor/shadow_only و `evidenceState` مانند none/historical_only/prequential_insufficient/prequential_negative/eligible. بنابراین `researchOnly` دیگر در پنل معادل «خاموش» یا «خراب» نمایش داده نمی‌شود. وزن Router خارجی LightGBM با وزن واقعی مدل اصلی اشتباه گرفته نمی‌شود: Coordinator همیشه ۸۵ تا ۱۰۰ درصد جرم تصمیم را نگه می‌دارد و مجموع Expertها و RL حداکثر ۱۵ درصد است.

Adaptive Conformal با قرارداد `adaptive-prequential-conformal-shadow-v1` روی احتمال‌های بالغ، هدف پوشش ۹۰٪، پنجرهٔ rolling حداکثر ۲۵۰ و update rate برابر ۰٫۰۱ دارد. حداقل ۳۰ نمونه calibration و ۲۰ نمونه evaluation لازم است. پیش از آن coverage، set size و abstain برابر `null/N/A` هستند، نه صفر. این لایه اکنون فقط کیفیت عدم‌قطعیت و drift را گزارش می‌کند؛ هنوز veto اجرای معامله ندارد.

Coordinator، Diffusion/GNN/Vision و Offline-CQL همگی از helper مشترک `unified-current-decision-state-v1` استفاده می‌کنند: دیتاست inference هر نماد فقط یک‌بار و single-flight ساخته می‌شود، cache از پایان build حداقل ۱۲۰ ثانیه اعتبار دارد، و جدیدترین ردیف واقعی Unified در یا پیش از ساعت بالایی انتخاب می‌شود. تاریخچهٔ Specialist دقیقاً تا event candle همان ردیف بریده می‌شود؛ اختلاف ۱–۲کندلی MT5/Mongo دیگر قرارداد را بی‌دلیل مسدود نمی‌کند و هیچ کندل آینده‌ای نیز وارد نظر قدیمی نمی‌شود. پنج نماد به‌صورت موازی prefetch می‌شوند، اما نبود/تاخیر/ناهماهنگی همچنان فقط رأی Shadow را حذف می‌کند و Coordinator پایه را fail closed نگه می‌دارد.

مسیر تخصصی با قرارداد `specialist-shadow-v1` هر شش ساعت و زیر همان صف سنگین سری بازبینی می‌شود. Expert سناریوی Diffusion با قرارداد `causal-return-ridge-ddpm-dual-timescale-v2` تا هشت پنجرهٔ مستقل M1 را در عمق حداکثر ۵۰۰٬۰۰۰ کندل موجود می‌گیرد: پنجرهٔ صفر نمایندهٔ وضعیت تازه و پنجره‌های دورتر replay تاریخی‌اند. هر پنجره جداگانه به نمونه تبدیل می‌شود و هیچ context/targetی از روی فاصلهٔ آخرهفته، قطعی یا مرز پنجره ساخته نمی‌شود. سپس مدل forward/reverse DDPM کم‌حجم با denoiser چندخروجی Ridge، split زمانی purge‌شدهٔ ۶۰/۲۰/۲۰ و locked holdout می‌سازد و median-path MAE، CRPS، پوشش بازهٔ ۸۰٪ و hit جهت را در برابر bootstrap تاریخی گزارش می‌کند. این baseline «یک DDPM عصبی بزرگ» معرفی نمی‌شود؛ یک سناریوساز احتمالاتی CPU و قابل ممیزی است. فقط آخرین پنجره برای prediction وضعیت جاری استفاده می‌شود. رأی جاری با قرارداد دقیق first-passage مشترک Unified، یعنی ساعت تصمیم، M1، افق، next-open fill، هزینه، حداقل 2R و زمان بلوغ یکسان ثبت می‌شود؛ Feature lineage متخصص مستقل و صریح می‌ماند و به‌دروغ ۲۴۲ Feature Unified نامیده نمی‌شود. فقط Outcome بالغ و هم‌قرارداد می‌تواند وارد Router شود.

پیش از Fit، hash پایدار `specialist-input-fingerprint-v1` روی حداکثر هشت پنجرهٔ مستقل OHLCV/spread/timestamp، supervision دقیق بالغ، قرارداد تصمیم، تنظیمات مؤثر، Level-2 واقعی در صورت وجود و `CODE_COMMIT` ساخته می‌شود. اگر hash با Snapshot قبلی برابر باشد، هر سه متخصص بدون ساخت prediction یا آزمون تکراری `skipped_unchanged` می‌شوند؛ رسیدن کندل یا برچسب بالغ تازه، تغییر تنظیمات یا نسخهٔ کد Fit بعدی را مجاز می‌کند. این مانع بهترشدن ظاهری معیارها بر اثر آزمون مکرر روی همان tail قفل‌شده می‌شود.

در همان چرخه دو متخصص واقعی دیگر نیز Fit و ارزیابی می‌شوند. `Cross-Asset GNN` پنجره‌های مستقل گذشته/حال را بین حداقل سه دارایی روی timestampهای M1 مشترک هم‌تراز می‌کند، adjacency علامت‌دار Pearson را **فقط از Train** می‌سازد، دو گام پیام‌رسانی SGC اجرا می‌کند و یک Head‌ Ridge را با baseline تک‌دارایی مقایسه می‌کند. چون `start_pos` یکسان در FX، طلا و شاخص به‌علت ساعات معاملهٔ متفاوت لزوماً ساعت یکسانی نیست، Worker offset هر نماد را با clock پایان واقعی پنجره به‌صورت bounded تخمین می‌زند و در نهایت Python فقط تقاطع timestamp دقیق را می‌پذیرد؛ شمارهٔ کندل مشترک هرگز جای ساعت مشترک فرض نمی‌شود. `Candlestick Tiny‑ViT Vision` برای هر نمونه فقط از ۶۴ کندل بسته‌شده raster سه‌کانالهٔ ۳×۳۲×۶۴ می‌سازد، آن را به ۳۲ patch می‌شکند و Patch Projection، positional embedding، Q/K/V، self-attention، FFN و Head سه‌کلاسه را واقعاً آموزش می‌دهد؛ شاخهٔ خام OHLCV به‌صورت residual حفظ می‌شود. supervision هر ردیف باید دقیقاً از دیتاست singleton همان نماد، v7/242، next-open first-passage بالغ و هزینهٔ تاریخی همان ردیف آمده باشد. Doji/Hammer/Shooting-Star/Engulfing/Inside/Outside/Compression/Breakout صرفاً توضیح causal پنجرهٔ دیده‌شده‌اند و مستقیماً target سود یا مجوز سفارش نیستند.

Vision علاوه بر Head جهت، در هر پنجرهٔ مستقل تاریخی—برای طلا و هر نماد جدا—اولین عبور یک حرکت شارپ ۲ تا ۵ کندلی را با ATR و median حجمِ ۲۰ کندلِ کاملاً قبل از شروع رخداد، اندازهٔ بدنه/دامنه، efficiency، compression، pre-trend و شکست سقف/کف قبلی استخراج می‌کند. فقط پس از بسته‌شدن پنج کندل بعد outcome یکی از `continuation/reversal/trap/stalled` می‌شود؛ outcome آینده هرگز feature لحظهٔ تصمیم نیست. بردار دقیق v7/242 و هزینه/ریسک همان ساعت کنار رخداد نگه داشته می‌شود و association پارامترها فقط وقتی در بخش قدیمی‌تر و جدیدتر تاریخ هم‌علامت باشد گزارش می‌شود. Predictionهای مدل‌های دیگر نیز فقط اگر واقعاً در پنجرهٔ حداکثر ۶۰ثانیه‌ای همان decision ثبت شده باشند join می‌شوند و چون معمولاً چند ثانیه بعد persist شده‌اند، صریحاً `association-only` هستند، نه ورودی قابل‌استفاده در گذشته. Head چهارکلاسه و همهٔ این گزارش‌ها Research/Shadow با `executionAuthority=false` می‌مانند؛ هیچ تغییر خودکار feature، وزن یا سفارش از این associationها انجام نمی‌شود.

هر دو مسیر split زمانی purge‌شدهٔ ۶۰/۲۰/۲۰، Locked OOS حداقل ۵۰۰ نمونه، هزینهٔ معامله و paired block bootstrap دارند. تنها وقتی برتری Validation و Locked OOS مثبت، کران پایین bootstrap مثبت و حداقل تعداد Action فعال برقرار باشد، خروجی تازهٔ Shadow در `ModelPrediction` ثبت می‌شود. در غیر این صورت علت دقیق مثل `GNN_INCREMENTAL_OOS_VALUE_NOT_PROVEN`، `VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN` یا stale بودن M1 ثبت می‌شود؛ دادهٔ تعطیلی بازار به prediction جعلی تبدیل نمی‌شود. Router فقط پس از بلوغ Outcome و جمع‌شدن شواهد مستقل روز/هفته/ماه می‌تواند در scope دقیق نماد/افق/رژیم به آن‌ها وزن Shadow بدهد. TLOB/LiT همچنان فقط validator سخت‌گیرانهٔ Level-2 است و بدون depth چندسطحی واقعی مسدود می‌ماند.

وضعیت خانواده‌های درخواستی:

| خانواده | استفادهٔ درست در این پروژه | وضعیت و علت |
|---|---|---|
| Kronos | پیش‌بینی OHLCV، نوسان و مسیرهای کندلی | adapter رسمی و checkpoint mini محلی؛ Shadow/OOS |
| Mixture of Experts | انتخاب وزن الگوریتم مناسب در هر Symbol/افق/رژیم/هدف | Router v2 پیاده شده؛ بدون authority مستقل، با اثر bounded فقط در Coordinator دمو و پس از شواهد واقعی |
| Mamba / SSM | توالی بلند و inference کم‌هزینه | Causal SSM بومی PyTorch فعال Shadow است؛ Mamba رسمی روی Windows/CPU فعلی dependency معتبر ندارد و جداگانه وزن صفر است |
| TLOB / LiT | microstructure و دفتر سفارش | validator سخت‌گیرانهٔ Level-2 وصل است؛ بدون تاریخچهٔ واقعی چندسطحی از کندل یا top-of-book نمونهٔ جعلی ساخته نمی‌شود، وزن صفر |
| Chronos / TimesFM / Kronos | foundation forecasting | Chronos و Kronos فعال Shadow؛ TimesFM اختیاری و local-only |
| Diffusion | تولید سناریوی احتمالاتی | baseline واقعی CPU با forward/reverse DDPM و denoiser ریج، split زمانی purge‌شده، CRPS/coverage/Stress و Prediction→Feedback فعال Shadow |
| PPO | نقد Action و مدیریت پوزیشن | موجود و تحت OOS/Shadow feedback |
| CQL / IQL | Offline RL محافظه‌کارانه | Terminal CQL روی transitionهای واقعی Demo و OPE پیاده شده؛ IQL و authority اجرایی هنوز اضافه نشده‌اند |
| GRPO | بهینه‌سازی policy با گروه trajectory | بدون counterfactual/group contract معتبر مسدود است |
| Multimodal | قیمت + تقویم + خبر + macro | در state مشترک و مدل زبان موجود است؛ مدل متن مستقلاً سفارش نمی‌دهد |
| Conformal | confidence، prediction-set و No-trade | مانیتور adaptive prequential پیاده شده؛ Shadow |
| Cross-Asset GNN/SGC | رابطهٔ جفت‌ارزها، طلا و شاخص | Fit واقعی روی حداکثر هشت پنجرهٔ هم‌زمان PIT، adjacency فقط-Train، baseline تک‌دارایی و gate افزایشی Locked OOS؛ prediction فقط Shadow و پس از عبور گیت |
| Candlestick Tiny‑ViT Vision | سرعت/ساختار کندل، حجم تیک و الگوهای توضیحی | raster علّی OHLCV، patch/self-attention کاملاً آموزش‌پذیر و residual خام در برابر baseline Logistic؛ prediction فقط Shadow و پس از Validation+Locked-OOS+stress پس از هزینه |

«وجود در registry» با «مدل نصب‌شده»، «آموزش‌دیده»، «دارای وزن» و «مجاز به اجرا» فرق دارد. کاندیدای مسدود در پنل باید علت واقعی و `N/A` نشان دهد و هیچ رأی مصنوعی نگیرد.

### چرا یک مدل فیزیکی نداریم؟

«یک ربات» الزاماً «یک فایل مدل» نیست. LightGBM روی دادهٔ جدولی قوی و سریع است؛ TCN/PatchTST ترتیب زمانی را بهتر می‌بینند؛ مدل زبان متن را می‌فهمد؛ RL کیفیت Action و مدیریت پوزیشن را می‌آموزد. یکی‌کردن اجباری همهٔ این وظایف، آزمون و تشخیص خطا را سخت می‌کند. وحدت لازم در state، Label، هزینه، Coordinator، Risk Guard و Feedback است؛ همان‌جایی که معماری فعلی یکپارچه شده است.

[بازگشت به فهرست](#toc)

<a id="features"></a>
## قرارداد ۲۴۲ ویژگی و Sidecar

نسخهٔ state اصلی `unified-market-v7` است. ترتیب Featureها بخشی از سازگاری مدل است و تغییر آن بدون نسخهٔ جدید، Model/Policy قدیمی را ناسازگار می‌کند. Artifact و Policy نسخهٔ v6 عمداً ناسازگار و فقط Historical/Shadow است تا مدل pooled نتواند طلا، FX و شاخص را یک ابزار فرض کند.

### ۱۸۰ ویژگی چندتایم‌فریم

۳۰ ویژگی زیر برای هر یک از `M1`, `M5`, `M15`, `H1`, `H4`, `D1` با پیشوند همان تایم‌فریم ساخته می‌شوند؛ `6 × 30 = 180`:

| Feature | معنی |
|---|---|
| `age_minutes_norm` | سن آخرین کندل نسبت به تایم‌فریم؛ تشخیص stale |
| `valid_history` | کفایت تاریخچهٔ معتبر |
| `return_1`, `return_3`, `return_12` | بازده لگاریتمی ۱، ۳ و ۱۲ کندل |
| `atr_pct` | ATR نسبت به قیمت |
| `body_atr`, `range_atr` | بدنه و دامنه برحسب ATR |
| `close_location` | محل Close در دامنهٔ کندل |
| `ema_spread_atr` | فاصلهٔ EMA سریع و کند برحسب ATR |
| `realized_volatility` | نوسان تحقق‌یافته |
| `parkinson_volatility` | نوسان برآوردی از High/Low |
| `garman_klass_volatility` | نوسان برآوردی از OHLC |
| `return_skewness`, `return_kurtosis` | چولگی و دنباله‌سنگینی بازده |
| `autocorrelation_1` | تداوم/بازگشت یک‌گام بازده |
| `volume_zscore`, `volume_missing` | غیرعادی‌بودن Tick volume و ماسک فقدان |
| `spread_pct`, `spread_missing` | هزینهٔ spread و ماسک فقدان |
| `trend_direction` | جهت روند استخراج‌شده |
| `gap_atr` | Gap نسبت به ATR |
| `volatility_compression_5_20` | فشردگی نوسان ۵ نسبت به ۲۰ کندل |
| `range_compression_5_20` | فشردگی دامنه ۵ نسبت به ۲۰ کندل |
| `range_acceleration_1_5` | شتاب دامنهٔ کندل آخر |
| `volume_acceleration_3_20` | شتاب Tick volume |
| `spread_acceleration_1_20` | جهش spread نسبت به مبنا |
| `directional_efficiency_5` | حرکت خالص نسبت به رفت‌وبرگشت |
| `breakout_position_20` | جای قیمت میان سقف/کف ۲۰ کندل |
| `return_acceleration_3_6` | تغییر سرعت بازده ۳ نسبت به ۶ کندل |

### ۱۰ ویژگی جلسه و کیفیت

`session_asia`, `session_london`, `session_new_york`, `session_overlap`, `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`, `calendar_group_missing`, `news_group_missing`.

نمایش سینوسی/کسینوسی باعث می‌شود ساعت ۲۳ و ۰۰ یا یکشنبه و دوشنبه به‌شکل درست چرخه‌ای دیده شوند. Session فقط یک پرچم نیست؛ نتایج عوامل جداگانه در آسیا، لندن، نیویورک و overlap ارزیابی می‌شوند.

### ۳۳ ویژگی تقویم اقتصادی

- رویداد آینده: `cal_upcoming_high_5m`, `cal_upcoming_high_15m`, `cal_upcoming_high_60m`, `cal_upcoming_medium_60m`, `cal_upcoming_count_4h`, `cal_next_high_imminence`؛
- پنجرهٔ بعد خبر: `cal_post_high_5m`, `cal_post_high_15m`, `cal_post_high_60m`؛
- Actual و زمان: `cal_last_actual_known`, `cal_last_minutes_since_release`؛
- Surprise/Revision: `cal_last_surprise_z_oriented`, `cal_last_surprise_z_abs`, `cal_last_revision_z`, `cal_last_actual_revision_delta`؛
- کیفیت: `cal_last_event_importance`, `cal_last_source_conflict`, `cal_last_data_quality`, `cal_missing_actual_mask`؛
- خانواده: `cal_family_central_bank`, `cal_family_labor`, `cal_family_prices`, `cal_family_growth`, `cal_family_activity`, `cal_family_trade`, `cal_family_housing`, `cal_family_other`؛
- واکنش تاریخی علّی: `cal_hist_mean_move_5m`, `cal_hist_hit_rate_5m`, `cal_hist_abs_move_5m`, `cal_hist_sample_confidence`, `cal_hist_mean_move_15m`, `cal_hist_hit_rate_15m`.

### ۹ ویژگی خبر

`news_directional_score`, `news_confidence`, `news_high_impact`, `news_recent_high_impact_15m`, `news_count_norm`, `news_conflict`, `news_source_count_norm`, `news_age_norm`, `news_missing_mask`.

### ۱۰ ویژگی هویت ابزار

شش one-hot نماد `symbol_eurusd`, `symbol_gbpusd`, `symbol_usdjpy`, `symbol_xauusd`, `symbol_djiusd`, `symbol_other` و چهار one-hot کلاس دارایی `asset_class_fx`, `asset_class_metal`, `asset_class_equity_index`, `asset_class_other` به هر ردیف افزوده می‌شوند. این هویت فقط از Symbol درخواست‌شده می‌آید و هیچ Account، Broker ID یا Secret وارد مدل نمی‌کند. Worker و Trainer تطابق دقیق هویت هر ردیف با lineage نماد را fail-closed بررسی می‌کنند.

جمع: `180 + 10 + 33 + 9 + 10 = 242`.

### آموزش جداگانهٔ هر نماد و تعریف سود

LightGBM/Hurdle، TabM، TCN، PatchTST-lite و Causal SSM هیچ estimator مشترک چندنمادی نمی‌سازند. واحد آموزش و Artifact دقیقاً `یک نماد × یک الگوریتم × یک افق` با قرارداد `single-symbol-supervised-v1` است. Dataset، ردیف‌ها، one-hot هویت، Bundle، ModelVersion و درخواست inference باید همان `trainingSymbol` را داشته باشند؛ Artifact قدیمی pooled یا هر mismatch به‌صورت fail-closed رد می‌شود. دادهٔ نمادهای دیگر فقط می‌تواند به‌عنوان context علّی بازارِ مرتبط وارد state شود، نه به‌عنوان ردیف هدف همان estimator.

تعریف اصلی سود قرارداد `net-profit-after-cost-and-risk-v1` است: expectancy و بازده مرکب پس از spread/slippage/cost مثبت، Profit Factor بیشتر از یک، Drawdown محدود، و نتیجهٔ مثبت در walk-forward زمانی، Locked Holdout دست‌نخورده و Stress هزینه. Accuracy، AUC یا تعداد آموزش به‌تنهایی سود نیستند و هیچ نتیجه‌ای سود آینده را تضمین نمی‌کند.

هر Fit، شواهد Feature را در Foldهای زمانی مستقل بررسی می‌کند و گزارش `per-symbol-temporal-feature-reasoning-v1` می‌سازد: Featureهای پایدار، تازه‌مهم‌شده و کم‌اثر‌شده برای همان نماد/افق، همراه با فرضیه‌های جدید. این فرضیه‌ها خودکار وارد مدل یا معامله نمی‌شوند؛ ابتدا باید Feature نسخه‌بندی‌شده ساخته شود و دوباره purged walk-forward، Holdout قفل‌شده و Forward Demo را پاس کند.

مسیر `unified_learning_canary` حجم تجربهٔ Demo را حذف نمی‌کند: حداکثر ۴۸ معاملهٔ حداقل-lot در روز با Magic، بودجهٔ افت و cohort مستقل دارد. آمار آن از عملکرد تأییدشده جداست و هر ۱۵ دقیقه snapshot `unified-learning-canary-analysis-v1` برای هر نماد، برد/باخت، بازده خالص، Profit Factor و تغییر ارتباط ۲۴۲ Feature بین بخش قدیمی و جدید را در `storage/runtime/unified-learning-canary-analysis.json` می‌نویسد. این مسیر نه Promotion authority دارد، نه وزن خودکار و نه در کانال عمومی منتشر می‌شود.

### Sidecar سی‌ویژگی

۱۵ Feature زیر برای M1 و M5 ساخته می‌شوند و در مدل فرصت پژوهشی `242 + 30 = 272` ورودی می‌سازند:

`quality`, `priorHighDistanceAtr`, `priorLowDistanceAtr`, `equalHighPoolStrength`, `equalLowPoolStrength`, `upperSweepReclaimAtr`, `lowerSweepReclaimAtr`, `upperRejectionWickAtr`, `lowerRejectionWickAtr`, `bullishDisplacement`, `bearishDisplacement`, `bullishImbalanceAtr`, `bearishImbalanceAtr`, `compressionBeforeMove`, `tickActivityExpansion`.

این‌ها Proxy ساختار بازار و نقدشوندگی‌اند؛ Proxy یعنی جانشین تقریبی برای چیزی که مستقیم اندازه‌گیری نمی‌شود. MT5 Tick volume حجم واقعی کل بازار و این Sidecar دفتر سفارش یا هویت بانک‌ها نیست. `sweep/reclaim` فقط الگوی قیمت مشاهده‌شده را توصیف می‌کند؛ از آن نمی‌توان نیت «پول بزرگ» را اثبات کرد.

### Reliability و تعارض شاهد

Snapshot نسخهٔ `trade-factor-snapshot-v4` قرارداد `observable-evidence-reliability-v1` را ثبت می‌کند:

- `Evidence reliability`: پوشش و کیفیت داده، spread، volume، بازارهای مرتبط و ثبات رژیم؛
- `Evidence conflict risk`: مخالفت Headها/بازارهای مرتبط، جهش spread، واگرایی فعالیت و sweep مبهم؛
- `Market-trap risk proxy`: فقط وقتی ساختار کافی مشاهده شده باشد.

ورودی گمشده در `evidenceMissingInputs` ثبت می‌شود و Reliability را کم می‌کند؛ دادهٔ ناموجود نباید Trap خیالی بسازد. این مقادیر ادعای شناسایی بانک، دست‌کاری یا مهاجم نیستند.

[بازگشت به فهرست](#toc)

<a id="dashboard"></a>
## داشبورد و نمودارها

Routeهای اصلی پنل:

| مسیر | کاربرد |
|---|---|
| `/` | Control room، وضعیت broker، مدل و عملکرد |
| `/agents` | Heartbeat، نقش و مجوز واقعی Agentها |
| `/models` | Champion/Challenger، Bundle و Headها |
| `/training-runs` | چرخه‌ها، fold/seed، خطا و گیت |
| `/rl-lab` | Policy، Reward، Action و Shadow feedback |
| `/signals` | تصمیم‌ها، confidence، Edge و دلایل No-trade |
| `/risk-monitor` | Risk event، DD و Blockها |
| `/positions` | پوزیشن، حفاظت و reconciliation |
| `/news-feed` | خبر، cluster، زبان و اثر |
| `/economic-events` | تقویم، Actual/Forecast/Revision و conflict |
| `/market-data` | freshness و کیفیت بازار |
| `/settings` | Runtime settings و اقدام‌های دومرحله‌ای |

نمودارها باید تنها از دادهٔ واقعی API ساخته شوند:

- Balance/Equity/Drawdown از snapshot حساب MT5 و Tradeهای Demo؛
- بازده، Profit factor، win rate و outcome از معاملهٔ بسته‌شده؛
- احتمال ۵/۱۵/۳۰ دقیقه و Edge از `UnifiedDecision`؛
- نمودار OOS هر Head جدا از inference زنده؛
- Reward، advantage، توزیع Action و کیفیت Policy برحسب `symbol + policyVersion`؛
- MFE، MAE، Giveback، زمان زیر آب و دلیل خروج؛
- اثر Featureها و جفت‌Featureها از گزارش decision-learning؛
- خبر/تقویم، conflict، session و freshness؛
- Training progress، fold/seed/epoch و گیت‌ها؛
- CPU/RAM/disk، latency سرویس، queue و heartbeat.

پنل «سبد متخصص‌های الگوریتمی» برای هر Expert یک selector مستقل و چند نمای مکمل دارد:

- ماتریس آمادگی الگوریتم، داده، وابستگی، اختیار اجرا، وزن و آخرین شاهد؛
- کارت شواهد روز، هفته و ماه با sample count، hit rate، بازده جهت‌دار و Brier؛
- وزن Router در هر Symbol/افق/رژیم/وظیفه با دلیل eligibility یا رد؛
- احتمال پایه و نهایی Coordinator، وزن واقعی هر Expert/RL، disagreement، تغییر Action، تبدیل اختلاف جهت به Abstain و ارتباط وزن با PnL معاملات Demo؛
- Adaptive Conformal با target/empirical coverage، prediction-set size، abstain rate و coverage drift؛
- برای Causal SSM، Diffusion و Terminal CQL همان نمودارهای مستقل روز/هفته/ماه، hit/return/Brier، وزن per-scope و Conformal از feedback بالغ ساخته می‌شوند؛ پیش از بلوغ به‌جای خط صفر `N/A` دیده می‌شود؛
- وضعیت شفاف `N/A/blocked` برای Mamba رسمی، LOB Transformer و GRPO تا وقتی ورودی/Runtime معتبر ندارند؛ Diffusion، Cross-Asset GNN، Candlestick Vision و Terminal CQL Expertهای Shadow واقعی‌اند، اما پیش از عبور گیت افزایشی و feedback بالغ، نمودار کیفیت/وزن آن‌ها `N/A` می‌ماند و خط صفر جعلی رسم نمی‌شود.
- برای Diffusion/GNN/Vision، snapshot اتمیک Worker جدا از prediction بالغ نمایش داده می‌شود: نمودار صفرمحور اختلاف بازده Candidate با baseline در Locked OOS، اختلاف Validation، کران پایین paired bootstrap، Hit، تعداد Action، تعداد پنجره‌های تاریخی و دلیل دقیق رد؛ بنابراین رد گیت به‌عنوان موفقیت یا خط صفر جا زده نمی‌شود.

در نمای Agentها، خروجی Specialist به‌ازای الگوریتم تجمیع می‌شود و همهٔ نمادها و شمارنده‌های `predicted/ready/blocked/failed` را نگه می‌دارد؛ آخرین نماد دیگر وضعیت نمادهای قبلی را overwrite نمی‌کند.

پنل fast-profit/neural نیز CDF واقعی رسیدن به 1R/1.5R/2R در کندل‌های ۱ تا ۵، target-before-stop، histogramهای MFE/MAE، profit velocity، Session/Regime، پوشش Census تاریخی، calibration پیش‌بینی در برابر outcome بالغ و خطاهای سلسله‌مراتب Headها را نشان می‌دهد. خط نمودار برحسب provenance، Symbol و family قطعه‌بندی می‌شود؛ نقطهٔ گمشده اتصال را قطع می‌کند.

Telemetry آموزش دو ساعت مستقل دارد: `modelTraining` زمان آخرین Run کامل/ثبت‌شده است و `modelTrainingActive` آخرین heartbeat یک Fit واقعاً در حال اجرا. کارت فعال نام مدل، فاز، زمان شروع و heartbeat را نشان می‌دهد؛ `progress` آن فقط پیشرفت task گزارش‌شدهٔ Worker است و هرگز به‌عنوان «درصد یادگیری یا کیفیت مدل» تعبیر نمی‌شود. بنابراین یک Fit چندساعته کنار نمودار نتیجهٔ قبلی «فعال» دیده می‌شود، بدون اینکه Run ناتمام به تاریخچهٔ کیفیت وصل شود.

قواعد صداقت نمودار:

- مقدار گمشده `N/A` است و خط در آن نقطه قطع می‌شود؛ صفر مصنوعی ممنوع است.
- دادهٔ دو Symbol، Policy یا Head با یک خط به هم وصل نمی‌شود.
- نمودار رویدادمحور وقتی رویداد تازه نیست طبیعی است ثابت بماند؛ timestamp و sample count باید این را روشن کنند.
- دادهٔ fixture/mock باید watermark واضح داشته باشد و در مسیر production نمایش داده نشود.
- اتصال سبز فقط با پاسخ کامل همهٔ منابع لازم است؛ پاسخ ناقص `partial` و snapshot قدیمی `stale` است.
- performance broker و performance ثبت داخلی کنار هم نمایش داده می‌شوند تا mismatch پنهان نشود.

کامپوننت‌های مهم شامل `broker-performance`, `exit-protection`, `language-learning`, `live-chart-suite`, `model-rl-analytics`, `neural-challenger`, `operational-observability`, `raw-feature-learning`, `trade-scorecards`, `trade-outcomes`, `training-progress` و `settings-control-center` هستند.

کامپوننت‌های جدید این حوزه `expert-portfolio-charts`, `fast-profit-neural-charts` و parserهای fail-closed در `expert-portfolio`, `historical-fast-opportunity` و `fast-profit-analytics` هستند. منبع expert portfolio نهمین منبع سلامت telemetry است؛ تازه‌بودن HTTP جای watermark آخرین شاهد واقعی را نمی‌گیرد.

[بازگشت به فهرست](#toc)

<a id="telegram"></a>
## ربات تلگرام

منوی Reply ثابت پایین صفحه ۹ دکمه دارد:

1. وضعیت سیستم؛
2. اجرای MT5؛
3. مدل Unified؛
4. چرا معامله نشد؛
5. خبر و تقویم؛
6. آموزش و بازخورد؛
7. سلامت سرویس‌ها؛
8. تنظیمات Unified؛
9. Reset امن Demo.

فرمان‌ها:

```text
/menu /help /status /trainingchart /trades /models /growth
/why /training /health /settings /demoreset /news /tradechannelid
```

گزارش‌های Inline شامل عملکرد، Equity، outcome، risk، exit، عملیات، یادگیری معاملات، آموزش و زبان هستند. `/why` آخرین Block را با کد فنی، freshness، confidence، Edge، spread، خبر/کلندر و ریسک توضیح می‌دهد. Export تصمیم، snapshot واقعی ۲۴۲ Feature و اتصال آن به نتیجه را ارائه می‌کند؛ Secret یا Credential هرگز در پیام نمی‌آید.

تغییر تنظیمات حساس دومرحله‌ای است: کاربر intent می‌سازد، تغییر و جهت ریسک را می‌بیند و سپس confirm/cancel می‌کند. API/Engine/Worker revision اعمال‌شده را گزارش می‌کنند. فقط chat/userهای allowlist مجازند. Pause اعلان با توقف معامله یا سرویس فرق دارد.

اعلان چرخهٔ مدل باید این موارد را روشن بگوید: مدل/Head، الگوریتم، نمونه و کلاس‌ها، مدت، fold/seed/epoch، Validation/Holdout/Stress، معامله فعال، بازده/Sharpe/DD/Hit، دلیل گیت، Bundle و تفاوت خطای فنی با رد کیفیت. درصد رشد فقط با baseline یکسان و خارج از نمونه معنی دارد؛ درصد ساختگی «چیزی که یاد گرفت» وجود ندارد.

### کانال تصویری معاملات MT5

ربات می‌تواند یک کانال جداگانه را به دفتر معاملات تصویری تبدیل کند. این مسیر فقط از `Position` و `Trade` تأییدشدهٔ بروکر استفاده می‌کند و Signal، No-trade یا معاملهٔ Paper را به‌عنوان معاملهٔ واقعی منتشر نمی‌کند:

- پس از تأیید ورود MT5 یک تصویر PNG شامل کندل‌های بستهٔ ذخیره‌شده، جهت، Entry، حدضرر اولیه و TP ارسال می‌شود؛
- پس از ثبت خروج واقعی، تصویر دوم مسیر قیمت، Exit، PnL، R، MFE/MAE، حدضرر نهایی و علت خروج را نشان می‌دهد. زمان خروج از آخرین Deal تغییرناپذیر MT5 و با تصحیح ساعت بروکر می‌آید؛ fallback ساعت دریافت API در audit نگه داشته می‌شود و فقط Presentation فنی `verified` آن را عمومی می‌کند؛
- نمودار با توجه به طول معامله از M1/M5/M15/H1 انتخاب می‌شود. اگر کندل معتبر کافی نباشد، تصویر صریحاً نبود داده را اعلام می‌کند و مسیر ساختگی رسم نمی‌شود؛
- نتیجهٔ بسته‌شدن فقط به‌صورت Reply مستقیم همان پیام ورود منتشر می‌شود. شناسهٔ کانال/چت، Topic و Message ID پیام ورود ابتدا روی `Position` پایدار می‌شوند؛ اگر correlation وجود نداشته باشد، پیکربندی کانال یا Topic تغییر کرده باشد، یا Telegram هدف Reply را نپذیرد، نتیجهٔ مستقل فرستاده نمی‌شود، Acknowledge نمی‌شود و برای retry در صف می‌ماند. `allow_sending_without_reply=false` است؛
- قیمت بسته‌شدن همیشه از History تغییرناپذیر Dealهای MT5 می‌آید. در Presentation عمومی پیش‌فرض فقط «خروج/`EXIT`» دیده می‌شود؛ جزئیات فنی «قیمت خروج واقعی Deal بروکر»، `BROKER EXIT` و provenance ساعت فقط در حالت opt-in و غیرخصوصی `verified` نمایش داده می‌شوند؛
- زمان‌بندی ورود صادقانه اعلام می‌شود: مسیر فعلی Unified در همان چرخه، پس از بسته‌شدن کندل و تأیید شرط‌ها تصمیم می‌گیرد و سپس اجرا می‌کند، بنابراین Caption می‌نویسد «ورود لحظه‌ای پس از تأیید شروط». Signal ممیزی که بلافاصله پیش از execution ذخیره می‌شود، سیگنال از پیش تعیین‌شده نیست. عبارت «سیگنال از پیش تعیین‌شده» فقط برای یک پلن شرطی پایدار مجاز است که `planCreatedAt < decisionAt`، شناسهٔ پلن و شرط فعال‌سازی واقعی داشته باشد؛ چنین پلنی فعلاً در مسیر اجرا وجود ندارد؛
- برای BUY فقط هندسهٔ `SL < Entry < TP` و برای SELL فقط `TP < Entry < SL` معتبر است. رکورد ناقص یا معکوس منتشر نمی‌شود؛
- حدضرر تصویر ورود همیشه `initialStopLoss` تأییدشده است، نه Stop تریل‌شدهٔ بعدی؛
- نسخهٔ فعلی یک TP دارد. تغییرات بین‌راهی Stop در تصویر خروج به‌صورت Stop نهایی دیده می‌شود، اما هنوز رویداد مستقل برای تک‌تک جابه‌جایی‌های Stop منتشر نمی‌شود؛
- علت عمومی خروج از متن Worker یا نام Strategy حدس زده نمی‌شود. `full_take_profit` فقط وقتی همهٔ Dealهای خروج دلیل تغییرناپذیر TP دارند، `initial_stop_loss`/`trailing_stop_loss` فقط با Deal دلیل SL و شاهد Stop نهایی، `manual_exit` فقط با کدهای Client/Mobile/Web، و `strategy_exit` فقط با کد Expert همراه با reason داخلی allowlistشده ساخته می‌شود. Break-even نیز به قیمت و PnL سربه‌سر نیاز دارد؛ شاهد ناقص، ترکیبی یا متناقض فقط `other` می‌شود. Captionهای فارسی کوتاه به‌ترتیب «TP کامل شد»، «استاپ اولیه خورد» و «استاپ تریل فعال شد و معامله بسته شد» هستند؛ raw reason داخلی هرگز وارد کانال عمومی نمی‌شود؛
- حریم خصوصی عمومی به‌طور پیش‌فرض روشن است و نام Demo/Live، MT5، بروکر، Ticket، Model و هر اشاره به Bot/AI/اجرای خودکار را هم از Caption و هم از SVG پنهان می‌کند. گزارش‌های خصوصی مدیر بدون تغییر و با جزئیات عملیاتی قبلی باقی می‌مانند؛
- ارسال و ثبت تحویل idempotent است؛ Acknowledge فقط بعد از پذیرش تصویر توسط Telegram ذخیره می‌شود. در فاصلهٔ بسیار کوچک بین پذیرش Telegram و ذخیرهٔ Acknowledge، تکرار پیام پس از Crash همچنان ممکن است و شناسهٔ ثابت معامله برای تشخیص آن در Caption وجود دارد؛
- فقط Position/Tradeهایی که پس از فعال‌شدن این قرارداد ساخته می‌شوند واجد انتشارند؛ فعال‌سازی اولیه آرشیو قدیمی را داخل کانال Spam نمی‌کند.

راه‌اندازی:

1. در Telegram یک Channel بسازید و همین Bot را با دسترسی `Post Messages` مدیر کنید؛
2. برای کانال عمومی، `@channel_username` را استفاده کنید. برای کانال خصوصی بعد از مدیرکردن Bot، دستور `/tradechannelid` را یک‌بار داخل کانال بفرستید؛ Bot شناسهٔ عددی `-100...` (و Topic اختیاری) را فقط به چت مدیر ثبت‌شده می‌فرستد؛
3. برای دورهٔ آزمایشی `TELEGRAM_TRADE_CHANNEL_SOURCES=demo` را نگه دارید و `TELEGRAM_TRADE_CHANNEL_ENABLED=true` کنید؛
4. Telegram Bot را Restart کنید. Poller هر ۲۰ ثانیه رخدادهای جدید را می‌خواند، تصویر را در حافظه می‌سازد و هیچ فایل موقتی روی دیسک باقی نمی‌گذارد.

کلیدهای اصلی این مسیر عبارت‌اند از `TELEGRAM_TRADE_CHANNEL_ENABLED`, `TELEGRAM_TRADE_CHANNEL_ID`, `TELEGRAM_TRADE_CHANNEL_THREAD_ID` (فقط برای Topic اختیاری)، `TELEGRAM_TRADE_CHANNEL_SOURCES`, `TELEGRAM_TRADE_CHANNEL_POLL_INTERVAL_SECONDS`, `TELEGRAM_TRADE_CHANNEL_LOOKBACK_MINUTES` و `TELEGRAM_TRADE_CHANNEL_BATCH_LIMIT`. Presentation عمومی فقط با گزینه‌های bounded زیر تنظیم می‌شود و template/HTML دلخواه نمی‌پذیرد:

- `TELEGRAM_TRADE_CHANNEL_PUBLIC_PRIVACY=true` (پیش‌فرض امن؛ `style=discreet` و account/ticket مخفی را تحمیل می‌کند)؛
- `TELEGRAM_TRADE_CHANNEL_PUBLIC_BRAND` عنوان plain-text حداکثر ۳۲ نویسه برای بالای تصویر و Caption؛ کنترل‌کاراکتر، جهت‌دهی پنهان و `<>&` پاک می‌شوند؛
- `TELEGRAM_TRADE_CHANNEL_PUBLIC_STYLE=discreet|verified`، فقط وقتی Privacy صریحاً `false` باشد؛
- `TELEGRAM_TRADE_CHANNEL_PUBLIC_ACCOUNT_VISIBILITY=hidden|mode` و `TELEGRAM_TRADE_CHANNEL_PUBLIC_IDENTITY_VISIBILITY=hidden|ticket`؛
- `TELEGRAM_TRADE_CHANNEL_PUBLIC_REASON_STYLE=concise|detailed` برای دو بیان ثابت و حقیقت‌محور علت خروج.

مقدار پیش‌فرض Source فقط `demo` و قابلیت پیش‌فرض کانال خاموش است؛ واردکردن حساب Live به‌تنهایی این کانال یا معاملهٔ Live را فعال نمی‌کند.

تنظیم عملیاتی فعلی پروژه: کانال `@forex_signal_mrz` فعال است، Source فقط `demo` است و دسترسی Bot به‌صورت خواندنی از Telegram تأیید شده است (`administrator` و `can_post_messages=true`). این وضعیت فقط پس از Restart نسخهٔ جدید وارد Runtime می‌شود و آرشیو قبلی را منتشر نمی‌کند.

### گزارش خصوصی روزانهٔ کل حساب MT5

با `TELEGRAM_DAILY_REPORT_ENABLED=true`، ربات بعد از کامل‌شدن روز تقویمی بروکر و گذشت Grace، گزارش Realized P&L را **فقط** به چت خصوصی `TELEGRAM_ADMIN_CHAT_ID` می‌فرستد؛ این گزارش هرگز به `TELEGRAM_TRADE_CHANNEL_ID` یا Topic کانال معاملات ارسال نمی‌شود. Poll پیش‌فرض هر ۹۰۰ ثانیه و Grace پیش‌فرض ۵ دقیقه است و با `TELEGRAM_DAILY_REPORT_POLL_INTERVAL_SECONDS` و `TELEGRAM_DAILY_REPORT_BROKER_GRACE_MINUTES` تنظیم می‌شود.

- منبع فقط `history_deals_get` تغییرناپذیر MT5 برای روز کامل قبلی بروکر است؛ Mongo Trade و Paper در محاسبه دخالت ندارند؛
- Net Trading P&L شامل Profit، Commission، Swap و Fee ثبت‌شده است. Balance/Credit cash flow جدا و صریح نمایش داده می‌شود و داخل Net Trading P&L نیست؛
- گزارش تعداد معامله/برد/باخت/سربه‌سر، Win rate، PF، حجم، بهترین/بدترین نتیجه و attribution مسیرهای `managed_unified_candidate`, `managed_application`, `manual_or_external`, `diagnostic_smoke` و `unattributed` را جدا می‌کند. Average R بدون شاهد immutable ریسک اولیه `N/A` می‌ماند؛
- Balance، Equity و Floating P&L فقط با برچسب «اسنپ‌شات فعلی، نه مانده پایان آن روز» نمایش داده می‌شوند و Curve تاریخی Balance بازسازی نمی‌شود؛
- اگر Curve واقعی Deal وجود داشته باشد PNG کوچک تجمعی در حافظه ساخته می‌شود؛ روز معتبر بدون Curve به‌صورت متن ارسال می‌شود و دادهٔ ساختگی تولید نمی‌شود؛
- marker تحویل با account hash و broker-day ذخیره می‌شود. فعال‌سازی نخست فقط آخرین روز کامل را می‌فرستد؛ پس از قطعی، در هر Poll حداکثر یک روز و فقط برای همان حساب به‌ترتیب catch-up می‌شود؛
- Acknowledge فقط بعد از پذیرش Telegram ثبت می‌شود و دوباره‌نویسی marker تحویل ممنوع است. استقرار فعلی یک Replica ربات را فرض می‌کند و به‌علت فاصلهٔ اجتناب‌ناپذیر send-before-ack، پس از Crash تضمین تحویل at-least-once است و تکرار نادر ممکن است.

[بازگشت به فهرست](#toc)

<a id="configuration"></a>
## تنظیمات و امنیت

این سند نام گروه‌های تنظیمات را توضیح می‌دهد و هیچ مقدار واقعی Secret، login، password، token یا account را نمایش نمی‌دهد. Credentialها باید فقط در secret store یا فایل محلی خارج از version control باشند. Log، تلگرام، Screenshot و Commit محل امن Secret نیستند.

### گروه‌های پیکربندی

- برنامه و URL: محیط اجرا، پورت‌ها، URL سرویس‌ها، CORS و timezone؛
- دسترسی راه دور: `DASHBOARD_HTTPS_ENABLED`, `DASHBOARD_PUBLIC_IPV4`, `DASHBOARD_PUBLIC_DOMAIN`, `DASHBOARD_BASIC_AUTH_USER`, `DASHBOARD_BASIC_AUTH_HASH` و `DASHBOARD_REMOTE_READ_ONLY`؛
- Mongo/Redis: URI، database و cache/lock؛
- MT5: terminal path، login، password، server، mode، magic، timeout و symbol mapping؛
- اجرا و ریسک: Live/Demo flags، risk per trade، RR، spread، DD، count، loss streak و freshness؛
- بازار: symbolها، timeframeها، backfill، batch، retention و disk guard؛
- مدل: artifact paths، feature/label version، algorithm، data cap، folds، seeds، epochs و timeout؛
- Unified/Neural/TCN/PatchTST/Causal-SSM/RL/Foundation/Specialist: فعال‌سازی پژوهش، budget و resource guard؛
- Expert portfolio: گیت‌های evidence، router bounded و conformal فقط از کد قرارداد خوانده می‌شوند و با دکمهٔ ساده قابل دورزدن نیستند؛
- خبر/تقویم: providerها، API keyها، RSS/scrape، schedule، language model و bridge secret؛
- تلگرام: bot token، admin allowlist، notification settings و کانال تصویری broker-confirmed با Sourceهای مجاز؛
- منابع: CPU threads، heap، low-memory و serial heavy research.

### Runtime settings فعلی

Registry کد ۴۷ تنظیم نوع‌دار در پنج گروه `learning`, `unified_demo`, `risk`, `fast_demo`, `rl_demo` دارد. مرجع دقیق type، min/max/step، target و جهت ریسک، `apps/api/src/settings/runtime-settings.registry.ts` است.

تنظیمات فعال Unified/یادگیری:

- `unifiedMarketTrainingAutoRun`, `unifiedMarketTrainingIntervalSeconds`؛
- `unifiedRouterMinActiveSamples`, `unifiedRouterFixedShare`, `unifiedRouterMinimumWeight`؛
- `unifiedFactorCalibratorEnabled`, `unifiedFactorCalibratorMinSamples`, `unifiedFactorCalibratorMinDays`, `unifiedFactorCalibratorMaxShift`؛
- `unifiedCandidateDemoExecutionEnabled`؛ کلید قدیمی `unifiedCandidateDemoAllowRejectedExploration` فقط برای مهاجرت خوانده می‌شود و همیشه بی‌اثر است؛ مدل ردشده فقط Shadow می‌ماند؛
- `unifiedCandidateDemoMinSignalConfidence`, `unifiedCandidateDemoMinTradeConfidence`, `unifiedCandidateDemoMinEdgeR`؛
- `unifiedCandidateDemoMaxTradesPerDay`, `unifiedCandidateDemoMaxOpenPositions`, `unifiedCandidateDemoMaxConsecutiveLosses`, `unifiedCandidateDemoLossStreakCooldownMinutes`, `unifiedCandidateDemoMaxDailyDrawdown`, `unifiedCandidateDemoMaxTotalDrawdown`؛
- `UNIFIED_LEARNING_CANARY_*`: مسیر مستقل high-throughput فقط روی حساب Demo واقعی؛ min confidence/edge، cooldown بازورود، خوشهٔ زیان، حداکثر ۴۸ معاملهٔ minimum-lot، افت روزانه/کل، Magic جدا و زمان‌بندی تحلیل برد/باخت هر نماد. این کلیدها هیچ مدل ردشده‌ای را به عملکرد تأییدشده یا Live تبدیل نمی‌کنند؛
- `UNIFIED_LEARNING_CANARY_DEMO_DRAWDOWN_BYPASS_ENABLED` به‌صورت پیش‌فرض `false` است. وقتی صریحاً فعال شود، فقط گیت‌های افت روزانه و کل را برای `unified_learning_canary` با وضعیت `rejected_learning_canary`، تنظیم `TRADING_MODE=demo`، خاموش‌بودن Live و شاهد بروکر `actualIsDemo=true` کنار می‌گذارد. سقف معامله/پوزیشن، باخت متوالی، confidence، خبر، تازگی داده، spread، SL/TP و همهٔ محدودیت‌های Candidate/Standard/Live پابرجا می‌مانند؛
- `UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_GUARD_ENABLED` نیز پیش‌فرض `false` دارد. فعال‌سازی آن فقط اجرای XAUUSD در `off_session` را در همان lane آموزشی متوقف می‌کند و تصمیم و journal را برای تحلیل حفظ می‌کند؛ سایر نمادها، sessionها و مسیرهای Candidate/Approved/Live تغییری نمی‌کنند.
- `demoUnrestrictedExecutionEnabled`, `accountRiskPerTrade`, `maxDailyDrawdown`, `maxTotalDrawdown`, `maxTradesPerDay`, `maxOpenPositions`, `maxConsecutiveLosses`, `minTradeConfidence`.

کلیدهای `fastScalpDemo*`, `rlDemo*`, `modelTraining*`, `fastScalpTraining*` و intervalهای legacy برای سازگاری/مهاجرت در Registry باقی مانده‌اند؛ وجودشان به معنی مسیر اجرایی مستقل نیست. UI باید آن‌ها را پنهان یا صریحاً Legacy نشان دهد. حذفشان فقط پس از مهاجرت داده، حذف consumer و تست contract مجاز است.

کلیدهای مهم پژوهش تازه:

- `FAST_OPPORTUNITY_CENSUS_*`: فعال‌سازی، page limit، تعداد page هر cycle، poll، refresh و timeout سرشماری تاریخی؛
- `UNIFIED_MARKET_HISTORY_WINDOWS`, `UNIFIED_MARKET_HISTORY_BARS`, `UNIFIED_MARKET_RECENT_WINDOW_SHARE`: تعداد/عمق پنجره‌های Replay و سهم bounded بازار تازه؛
- `MARKET_DATA_BACKFILL_MAX_PAGES_PER_CYCLE=4` و `MARKET_DATA_BACKFILL_POLL_SECONDS=600`: تکمیل تاریخ بروکر را در sliceهای کوچکِ resumable سریع‌تر می‌کند؛ هر slice همچنان در همان صف سنگین سریال، با cursor اتمیک، unique upsert، disk guard و بدون اختیار معامله اجرا می‌شود؛
- `UNIFIED_FIT_RECENCY_HALF_LIFE_DAYS`, `UNIFIED_FIT_RECENCY_MIN_MULTIPLIER`, `UNIFIED_FIT_RECENCY_MAX_MULTIPLIER`: وزن فقط-Fit تازگی با کف، سقف و نیمه‌عمر؛
- `MARKET_DATA_GAP_REPAIR_*`: ممیزی/ترمیم روزانهٔ bounded روی فهرست کندل بستهٔ واقعی broker، عمق هر stream، فاصله، timeout و مسیر snapshot؛
- `MARKET_DATA_BACKFILL_AUTO_RUN`, `MARKET_DATA_BACKFILL_MAX_PAGES_PER_CYCLE`, `MARKET_DATA_BACKFILL_POLL_SECONDS` و سایر `MARKET_DATA_BACKFILL_*`: فعال‌سازی Backfill عمیق v2، بودجهٔ هر slice، فاصلهٔ اجرا، هدف هر تایم‌فریم، cursor اتمیک و Disk Guard؛
- `FOUNDATION_MODEL_PROVIDER`, `FOUNDATION_MODEL_INCLUDE_KRONOS_SHADOW`, `FOUNDATION_KRONOS_MODEL_ID`: ترتیب jobهای Foundation؛
- `KRONOS_REPOSITORY_PATH`, `KRONOS_TOKENIZER_ID`, `KRONOS_SAMPLE_PATHS`, `KRONOS_TEMPERATURE`, `KRONOS_TOP_P`: کد رسمی محلی و sampling کنترل‌شدهٔ Kronos؛
- `FOUNDATION_MODEL_LOCAL_FILES_ONLY=true`: ممنوعیت دانلود یا تغییر checkpoint در Runtime؛
- `FOUNDATION_MODEL_JOBS`: قرارداد JSON اختیاری برای حداکثر چهار job سری؛ هر job می‌تواند `intervalSeconds` صحیح بین ۹۰۰ و ۶۰۴٬۸۰۰ و `revision` چهل‌رقمی hex داشته باشد. این فاصله فقط live inference را محدود می‌کند و historical evaluation همیشه همهٔ jobهای تنظیم‌شده را با همان revision مستقل می‌سنجد.
- `FOUNDATION_HISTORICAL_EVAL_*`: اجرای روزانهٔ Rolling-Origin، context/horizon، عمق تاریخ، stride، تعداد مبدأ هر نماد، سقف نقاط ذخیره‌شده و مسیر Snapshot تشخیصی Foundation؛ این کلیدها اختیار اجرای معامله ایجاد نمی‌کنند؛
- `UNIFIED_CAUSAL_SSM_*` و `MODEL_SSM_*`: زمان‌بندی، دیتاست، timeout و معماری SSM علّی CPU؛
- `OFFLINE_RL_SHADOW_ENABLED` و `OFFLINE_RL_*`: حداقل transition/action/day، epoch، batch، learning rate، CQL alpha و reward scale؛
- `RL_TRAINING_INTERVAL_SECONDS=1800`: بازبینی نیم‌ساعتهٔ PPO/CQL؛ checkpoint و fingerprint مانع Fit تکراری روی دادهٔ بدون تغییر می‌شوند؛
- `UNIFIED_EXPERT_BLEND_ENABLED=true`, `UNIFIED_EXPERT_BLEND_MAX_WEIGHT=0.15`: فعال‌سازی رأی محدود متخصص‌ها در حساب Demo و سقف مشترک اثر Expert/RL؛ Registry و Worker اجازهٔ مقدار بالاتر از ۱۵٪ نمی‌دهند؛
- `UNIFIED_NEURAL_SHADOW_INFERENCE_INTERVAL_SECONDS=60`: رأی TabM/TCN/PatchTST/SSM را با چرخهٔ ۶۰ثانیه‌ای Coordinator هم‌ساعت می‌کند؛ exact timestamp mismatch همچنان وزن را صفر می‌کند و این تنظیم هیچ اختیار سفارش مستقلی نمی‌سازد؛
- `UNIFIED_CURRENT_DECISION_CACHE_SECONDS=120`: ردیف دقیق جاری Unified را بین Coordinator، شبکه‌های عصبی، Specialistها و Offline-CQL حداقل دو چرخه به‌صورت single-flight مشترک می‌کند؛ freshness خود ردیف همچنان جداگانه حداکثر ۱۸۰ ثانیه است؛
- `UNIFIED_MARKET_DATASET_TIMEOUT_SECONDS=600`: سقف مشترک دریافت دیتاست‌های بزرگ Unified/Sequence؛ timeout یا transport قابل‌بازیابی چرخه را Deferred و Headهای بعدی همان Attempt را متوقف می‌کند؛
- `SPECIALIST_CURRENT_CONTRACT_WAIT_MS=2500`: Specialist برای قرارداد جاری بیش از ۲٫۵ ثانیه Coordinator را منتظر نمی‌گذارد و در miss فقط Shadow را defer می‌کند؛
- `OFFLINE_RL_CURRENT_SHADOW_ENABLED=true`، `OFFLINE_RL_CURRENT_STATE_WAIT_MS=500` و `OFFLINE_RL_CURRENT_CYCLE_BUDGET_MS=2500`: inference جاری CQL را فقط برای Artifact checksumدار و قرارداد دقیق M1/5m فعال می‌کند؛ انتظار state هر نماد حداکثر نیم‌ثانیه و بودجهٔ کل مسیر advisory حداکثر ۲٫۵ ثانیه است؛ authority مستقیم همیشه صفر است؛
- `MODEL_FEEDBACK_INTERVAL_SECONDS=60`, `MODEL_FEEDBACK_BATCH_SIZE=50`, `MODEL_FEEDBACK_TIMEOUT_SECONDS=180`: برچسب‌گذاری تدریجی و کم‌فشار predictionهای بالغ؛ retry هر رکورد مستقل و backoffدار است و Aggregation کامل داخل mutation اجرا نمی‌شود؛
- `NEURAL_RESEARCH_STARTUP_DELAY_SECONDS=300`: پس از ری‌استارت ابتدا due-checkهای Exit، Unified و RL را وارد صف می‌کند و سپس نخستین Fit عصبی را می‌فرستد؛ Fit شروع‌شده برای حفظ artifact به‌زور preempt نمی‌شود؛
- `SPECIALIST_SHADOW_*`, `SPECIALIST_M1_HISTORY_LIMIT`, `SPECIALIST_M1_HISTORY_BARS`, `SPECIALIST_M1_HISTORY_WINDOWS`: زمان‌بندی سری، نمادها، اندازهٔ هر پنجره، عمق و تعداد پنجره‌های replay مستقل، freshness و مسیر اختیاری Level-2 واقعی؛
- `SPECIALIST_CURRENT_INFERENCE_HISTORY_LIMIT`, `SPECIALIST_CURRENT_INFERENCE_TIMEOUT_SECONDS`: context محدود و timeout اجرای یک‌دقیقه‌ای Artifactهای checksumدار متخصص پیش از Coordinator؛
- `FOUNDATION_MODEL_CLI_TIMEOUT_SECONDS=900`: بودجهٔ bounded برای cold-start و inference سری Foundation؛ رسیدن به سقف، Providerهای باقی‌مانده را شروع نمی‌کند و به‌صورت `waiting/deferred_resource_budget` با وزن صفر ثبت می‌شود، نه خطای اجرایی جعلی؛
- مسیر current Specialist برای inference عددی تک‌ردیفی فقط یک thread بومی می‌گیرد و scikit-learn را صرفاً هنگام Fit پژوهشی بار می‌کند. عبور این advisory بدون اختیار اجرا از بودجهٔ زمان، `SPECIALIST_CURRENT_INFERENCE_DEFERRED_RESOURCE_TIMEOUT` و وضعیت waiting/deferred ثبت می‌شود؛ وزن آن صفر می‌ماند و Coordinator پایه ادامه می‌دهد، اما خطای قرارداد/Artifact/transport همچنان fail-closed و error است؛
- `SPECIALIST_GNN_ENABLED`, `SPECIALIST_GNN_CONTEXT_LENGTH`: فعال‌سازی متخصص گراف و طول context هم‌زمان؛
- `SPECIALIST_VISION_ENABLED`, `SPECIALIST_VISION_SAMPLE_STRIDE=1`, `SPECIALIST_VISION_EPOCHS`, `SPECIALIST_VISION_SUPERVISION_LIMIT`, `SPECIALIST_VISION_OPINION_EVENT_LIMIT=4096`: فعال‌سازی Tiny-ViT کندلی نمادبه‌نماد، نگه‌داشتن همهٔ نمونه‌های exact برای اینکه purge/embargo و Locked-OOS کم‌داده نشوند، بودجهٔ آموزش CPU، حداکثر برچسب بالغ first-passage و سقف bounded ساعت‌های رخداد شارپ برای association پژوهشی با predictionهای واقعاً ثبت‌شده؛
- `SPECIALIST_TRAINING_CLI_TIMEOUT_SECONDS=1800`: بودجهٔ bounded برای Fitهای CPU متخصص‌ها؛ به‌ویژه Tiny‑ViT چندepochی روی replay عمیق، بدون کوتاه‌کردن صوری داده یا آزادکردن lane قبل از settle؛
- `SPECIALIST_DIFFUSION_*`: context، تعداد diffusion step و scenario. خالی‌بودن `SPECIALIST_TRUE_L2_SNAPSHOT_PATH` یعنی TLOB/LiT عمداً Block است، نه اینکه candle جای depth استفاده شود.

مسیر Kronos در `.env` Secret نیست، ولی login، password، token و API key هرگز نباید وارد README یا خروجی وضعیت شوند. تغییر model ID بدون tokenizer سازگار fail closed می‌شود.

Actionهای Control Plane: `standard_training` که زیر قفل معماری به Unified هدایت می‌شود، `news_language_training`, `fast_scalp_training`, `rl_training`, `feedback_label`, `demo_session_reset`. هر Action status، owner/claim، نتیجه و audit دارد.

### مرزهای اعتماد

- حساب و نوع آن از broker دوباره خوانده می‌شود؛ متن تنظیمات کافی نیست.
- ورودی Telegram allowlist و اقدام حساس confirmation می‌خواهد.
- API داخلی، bridge و intent اجرایی باید auth، expiry، nonce و idempotency داشته باشند.
- Secretها redact و logهای ورودی sanitize می‌شوند.
- CORS محدود و endpointهای mutation rate-limited/authorized باشند.
- حالت ناشناخته یا دادهٔ ناقص به `HOLD/NO-TRADE` ختم می‌شود.

[بازگشت به فهرست](#toc)

<a id="storage"></a>
## فضای دیسک و Retention

داده‌ای که lineage و یادگیری را می‌سازد خودکار پاک نمی‌شود: candle/tick/spread، خبر و رویداد، manifest، تصمیم، سفارش، معامله، experience، outcome، مدل و معیارهای آزمون باید طبق سیاست backup/retention رسمی حفظ شوند.

سیاست فعلی فایل‌های قابل‌بازتولید:

- log غیرفعال پس از ۲۴ ساعت gzip می‌شود؛
- archive log پس از ۱۴ روز قابل حذف است؛
- Artifact مدل حداقل ۷ روز و حداقل ۸ نسخه در هر model/status نگه داشته می‌شود؛
- Champion/approved/production، artifact درحال‌استفاده، artifact جدید ۳۰روزه و نسخهٔ لازم برای پوزیشن باز محافظت می‌شوند؛
- binary/checksum قدیمی در صورت قابل‌بازتولیدبودن قابل حذف است، ولی metadata، metrics و lineage می‌مانند؛
- cache مدل‌های Hugging Face خودکار حذف نمی‌شود؛
- quarantine ابتدا report-only است.

فرمان‌ها:

```bat
cleanup-storage.cmd
cleanup-storage.cmd apply
```

```bash
pnpm storage:report
pnpm storage:cleanup
pnpm test:storage-retention
```

Job نگه‌داری همراه `start-all.cmd` حداکثر هر ۲۴ ساعت و با سقف تعداد فایل اجرا می‌شود. وضعیت آخرین اجرا در `storage/runtime/storage-maintenance.last.json` ثبت می‌شود. Disk guard پیش از backfill/train باید کف فضای آزاد را کنترل کند. پاک‌کردن raw data برای آزادکردن سریع فضا می‌تواند امکان بازتولید مدل و ممیزی تصمیم را از بین ببرد.

[بازگشت به فهرست](#toc)

<a id="apis"></a>
## APIها و Endpointها

تمام Endpointهای Nest زیر prefix `/v1` هستند. Swagger مرجع schema زنده است.

### System و Agent

- `GET /health`, `GET /system/status`, `GET /agents/status`
- `POST /agents/heartbeat`

### خبر، تقویم و AI

- `POST /news/ingest`, `POST /economic-events/ingest`
- `POST /ai/news/analyze`, `POST /ai/news/backfill`

### Research و Dataset

- `POST /research/market/broker-symbols`, `/candles`, `/ticks`, `/features/rebuild`
- `GET /research/market/ticks/cursor`
- `POST /research/news/reactions/label`, `/economic-events/reactions/label`
- `GET /research/economic-events/profiles`, `/status`
- `GET /research/datasets/news-reaction`, `/technical-direction`, `/technical-inference`, `/unified-market`, `/unified-sequence`, `/fast-opportunity-census`

### Model Registry و Feedback

- `GET /models/status`, `/fast-scalp/status`, `/unified-market/status`, `/analytics`, `/progress`, `/recent`, `/latest`, `/latest-bundle`, `/candidate-shadow`
- `GET /models/experts/portfolio` برای capability، readiness، وزن‌های Router و Conformal؛ `GET /models/experts/router` برای نمای فیلترشده؛ همین payload و Audit اثر واقعی داخل Unified analytics نیز وجود دارد.
- `GET /models/predictions/coordinator-opinions` داخلی و احراز‌شده است و فقط رأی همان clock/contract را برای Worker برمی‌گرداند؛ endpoint عمومی سفارش نیست.
- `GET /models/unified-rl/latest`, `/shadow-feedback`, `/models/feedback`
- `POST /models/predictions`, `/unified-decisions`, `/approve`, `/feedback/label`

### Signal، Risk، Execution و Experience

- `POST /signals/generate`, `/risk/check`, `/risk/authorize`
- `GET /execution/status`; `POST /execution/record`, `/mark`, `/close`
- `GET /paper/status`, `/paper/exit-learning-dataset`; `POST /paper/open`, `/paper/mark`
- `POST /experiences/demo`; `GET /experiences/demo/training`, `/status`

### Settings و Report

- `GET /settings/runtime`, `/audit`, `/actions`, `/actions/pending`
- `POST /settings/intents`, `/confirm`, `/cancel`, `/actions/claim`, `/actions/complete`, `/workers-applied`
- `GET /reports/overview`, `/paper`, `/demo-performance`, `/decisions`, `/decision-learning`, `/signals`, `/news`, `/news-clusters`, `/risk`, `/economic-events`, `/language-learning`
- داخلی: `GET /reports/private-daily-pnl/pending` و `POST /reports/private-daily-pnl/:reportId/delivered` با `x-internal-secret`
- Endpointهای alert/notification نیز در Reports module ثبت شده‌اند.

### سرویس‌های Python

| سرویس | Endpointهای مهم |
|---|---|
| Feature 5001 | `GET /health`, `POST /features/calculate` |
| Trading 5002 | `GET /health`, `/runtime-settings`, `/account`, `/account/daily-pnl`, `/symbols`, `/candles`, `/tick`, `/ticks-history`, `/spread`, `/positions`, `/position-outcome`, `/risk-snapshot`; `POST /order/plan`, `/order/check`, `/order/send`, `/execution/reconcile`, `/execution/smoke`, `/position/close`, `/position/protect`, `/research/demo-session/reset` |
| Inference 5003 | `GET /health`; `POST /predict/technical`, `/news-reaction`, `/macro`, `/regime`, `/entry`, `/exit`, `/risk`, `/position-size` |
| Backtest 5004 | `GET /health`, `POST /run`, `/compare`, `GET /{id}` |
| RL 5005 | `GET /health`, `POST /train`, `/predict`; `/execute` همیشه 403 |
| Training 5006 | `GET /health`, `/news-language/status`; `POST /news-language/train`, `/news-language/predict`, `/train` |

[بازگشت به فهرست](#toc)

<a id="files"></a>
## نقشهٔ فایل‌ها و ماژول‌ها

این بخش مالکیت را توضیح می‌دهد؛ فایل‌های تولیدی `.next`, `dist`, `storage`, محیط Python و dependencyها جزو سورس پروژه نیستند.

### ریشه

| مسیر | مسئولیت |
|---|---|
| `package.json`, `pnpm-workspace.yaml`, `pnpm-lock.yaml` | workspace، نسخه و فرمان‌های build/test/job |
| `start-all.cmd`, `stop-all.cmd` | ورودی سادهٔ عملیات Windows |
| `scripts/start-all.ps1`, `scripts/stop-all.ps1` | مدیریت PID/port/health/heartbeat |
| `config/Caddyfile`, `tools/caddy/caddy.exe` | لبهٔ HTTPS، احراز هویت مشاهده‌گر و reverse proxy فقط‌خواندنی |
| `scripts/storage-retention-policy.ts`, `scripts/storage-maintenance.ts` | گزارش و اعمال Retention |
| `scripts/run-shadow-cycle.ts`, `scripts/model-sweep.ts` | چرخهٔ پژوهشی و مقایسهٔ مدل |
| `scripts/backfill-historical-exit-episodes.ts`, `scripts/relabel-exit-observations.ts` | ساخت/اصلاح dataset خروج |
| `docker-compose.yml`, `infra/` | وابستگی‌ها و زیرساخت محلی |
| `README.md` | تنها سند پروژه |

### API

`apps/api/src/main.ts` bootstrap، prefix و Swagger را می‌سازد؛ `app.module.ts` ماژول‌ها را وصل می‌کند. حوزه‌ها:

- `database/`: schema و repositoryهای ۳۲ مدل؛
- `health/`, `agents/`, `redis/`, `realtime/`: سلامت و هماهنگی؛
- `news/`, `economic-events/`, `ai-analysis/`: ingestion و تحلیل خبر؛
- `research/`: PIT dataset، feature assembly، calendar/news reaction، cross-market، causal sequence، سرشماری تاریخی fast-opportunity، single-flight و readiness؛
- `models/`: Registry، Unified decision، prediction، feedback، first-passage، expert portfolio/router/conformal و score/progress؛
- `signals/`, `risk/`: ساخت signal و authorization؛
- `execution/`, `paper/`, `demo-experience/`: lifecycle سفارش/پوزیشن و تجربهٔ آموزشی؛
- `settings/`: Registry نوع‌دار، revision، intent و audit؛
- `reports/`: عملکرد، تصمیم، scorecard، raw feature learning، خبر و عملیات.

`platform.modules.ts` هنوز چند ماژول placeholder مانند Auth، Symbols، MarketData، Macro، Features، Orders، Positions، Trades، Backtests، RL، Telegram و Logs را نگه می‌دارد؛ placeholder را نباید قابلیت کامل‌شده معرفی کرد.

### Worker

`apps/workers/src/main.ts` Scheduler و Jobها را ثبت می‌کند. فایل‌های اصلی شامل:

- data: `market-sync`, `mt5-market-data`, news collector، economic calendar و labelerها؛
- training: `unified-market-training`, `impulse-precursor-learning`, `unified-neural-challenger`, `unified-sequence-challenger`, `unified-patchtst-challenger`, `unified-causal-ssm-challenger`, `news-language-training`, PPO/Offline-CQL و `exit-policy-learning`؛
- inference: Unified baseline، TabM/TCN/PatchTST/Causal-SSM Shadow، foundation، specialist و technical/news؛
- adaptation: `adaptive-horizon-router`, `adaptive-factor-calibrator`, online regime و numeric event؛
- execution/feedback: candidate coordinator، demo position learning، model feedback، protection و reconciliation؛
- operations: resource guard، low-memory schedule، single-flight/spooling، سرشماری resumable fast-opportunity، heartbeat، notification و safe demo reset.

Agent catalog فعلی ۳۷ تعریف ثابت دارد؛ از جمله Coordinator، inference جاری متخصص‌ها و کارت‌های جداگانهٔ Diffusion، Cross-Asset GNN، Candlestick Vision و TLOB/LiT. Agentهای dynamic نیز می‌توانند ثبت شوند، پس تعداد Runtime ممکن است از این عدد بیشتر شود. Agentهای Legacy برای مشاهدهٔ مهاجرت ممکن است Heartbeat داشته باشند؛ مجوز واقعی از `executionAllowed` و توضیح lane خوانده می‌شود.

### Dashboard و Telegram

`apps/dashboard/app` routeها و API proxyها، `components` نمودار/جدول/Control Center و `lib` contractهای presentation را نگه می‌دارند. `apps/telegram-bot/src/main.ts` bootstrap؛ `menu.ts` منوی ثابت؛ `api-client.ts` اتصال API؛ `settings-control.ts` تأیید دومرحله‌ای؛ فایل‌های chart/report تصویر و متن را می‌سازند.

### سرویس‌های Python

- `services/feature-engine`: indicator و Feature محاسباتی؛
- `services/trading-engine`: adapter MT5، execution guard، risk snapshot، reconciliation و position protection؛
- `services/model-training`: trainerهای LightGBM/TabM/news/TCN/PatchTST/Causal-SSM، walk-forward و resource guard؛
- `services/model-inference`: artifact loading، schema validation و predictorها؛
- `services/backtest-engine`: engine و compare؛
- `services/rl-lab`: environment، PPO، replay، Terminal CQL، OPE، walk-forward/stress و resource control؛
- `services/foundation-model`: adapterهای Chronos/TimesFM/Kronos، causal covariate contract و OHLCV sampled-path audit؛ Worker فایل‌های `foundation-historical-evaluation.ts` و `run-foundation-historical-evaluation.ts` را برای ارزیابی Rolling-Origin و Snapshot تشخیصی اجرا می‌کند.
- `services/specialist-models`: سناریوساز Diffusion، مدل Cross-Asset SGC/GNN و Tiny-ViT کندلی واقعی با Patch Projection/Q/K/V/FFN آموزش‌پذیر، شاخهٔ residual خام OHLCV، برچسب دقیق next-open first-passage پس از هزینه و gate افزایشی Locked-OOS؛ الگوهای Doji/Hammer/Engulfing فقط توضیح‌اند. TLOB/L2 فقط readiness است و هیچ‌کدام authority اجرا ندارند.

### Packageهای مشترک

`packages/shared-types` نوع‌ها و contractها، `packages/schemas` validation، `packages/risk-rules` کنترل قطعی ریسک، `packages/utils` ابزار مشترک و `packages/prompts` قالب تحلیل خبر را نگه می‌دارند. هیچ سرویس نباید نسخهٔ محلی متفاوتی از contract اصلی بسازد.

### ماتریس وابستگی

| تولیدکننده | قرارداد/خروجی | مصرف‌کننده |
|---|---|---|
| MT5/collector | candle, tick, spread, broker metadata | Research، Feature، Risk، Dashboard |
| News/Calendar | raw + observation + reaction | Unified state، blackout، report |
| Research API | manifest + 242 state/sequence | Training، inference، RL |
| Training | artifact + metrics + lineage | Registry، inference، dashboard |
| Inference/Coordinator | UnifiedDecision + Signal | Risk، execution، reports |
| Trading Engine | Order/Position/broker outcome | reconciliation، feedback، equity charts |
| Feedback | scorecard/path/reward | router، calibrator، RL، exit learner |
| Specialist Shadow | Diffusion/GNN/Vision prediction + lineage + locked-OOS evidence | ModelPrediction maturity labeler، Expert Router، Conformal و Dashboard؛ بدون سفارش مستقل |
| Expert portfolio | evidence window + bounded advisory weight + conformal coverage | Dashboard، Telegram و Coordinator دمو؛ بدون authority اجرایی مستقل |
| Historical census | aggregateهای PIT حرکت سریع | neural/fast-profit dashboard و طراحی Label؛ ردیف خام وارد سفارش نمی‌شود |
| Settings | revisioned configuration | API، Worker، Trading Engine، Telegram/UI |

[بازگشت به فهرست](#toc)

<a id="testing"></a>
## تست و عیب‌یابی

### فرمان‌های پایه

```bash
corepack pnpm install
corepack pnpm lint
corepack pnpm test
corepack pnpm build
```

فرمان `pnpm test` تست API، Dashboard، Telegram، Worker و سپس Python را اجرا می‌کند. Jobهای مستقل:

```bash
pnpm backfill:market-data
pnpm repair:market-data
pnpm train:sequence
pnpm train:patchtst
pnpm train:ssm
pnpm census:fast-opportunity
corepack pnpm --filter @forex-ai/workers shadow:foundation
pnpm shadow:specialists
pnpm migrate:pit:check
pnpm migrate:news-pit:check
pnpm migrate:broker-time:check
pnpm exit-policy:relabel:check
pnpm exit-policy:backfill:check
pnpm exit-policy:train:research
pnpm test:storage-retention
```

فرمان‌های `*:apply` mutation واقعی هستند؛ ابتدا نسخهٔ `*:check` را اجرا و گزارش/backup را بررسی کنید.

### ترتیب تشخیص «چرا معامله نمی‌کند؟»

1. `start-all.cmd status`: آیا API، Worker، Trading، MT5 و Mongo سالم‌اند؟
2. `/v1/system/status` و `/v1/agents/status`: heartbeat و revision تنظیمات تازه‌اند؟
3. Trading `/account`: account واقعاً Demo و terminal متصل است؟
4. market-data: آخرین candle بسته‌شده، broker offset و tick/spread تازه‌اند؟
5. `/v1/models/unified-market/status`: Bundle، Head و artifact قابل‌بارگذاری‌اند؟
6. آخرین `/v1/reports/decisions`: Buy/Sell یا No-trade و confidence/Edge چیست؟
7. `/v1/reports/risk` و `/v1/execution/status`: کد Block دقیق چیست؟
8. calendar/news: blackout، conflict یا `missing` واقعی وجود دارد؟
9. position/symbol: پوزیشن هم‌نماد، volume step، stop level یا idempotency مانع است؟
10. broker history: شمارندهٔ واقعی trades/loss/DD با رکورد داخلی reconcile است؟

### خطاهای شناخته‌شده

| خطا/نشانه | معنی | اقدام درست |
|---|---|---|
| `SIGNAL_CANDLE_STALE` | سیگنال روی کندل قدیمی است | data sync، زمان broker و cadence Worker را رفع کنید |
| `API unavailable` | Dashboard/Telegram به API نمی‌رسد | health، port/PID، log و proxy URL را بررسی کنید |
| `BUNDLE_NOT_PROMOTED_UNTIL_ALL_HEADS_PASS` | حداقل یک Head گیت را رد کرده | معیار هر Head را تحلیل کنید؛ گیت را برای سبزشدن پایین نیاورید |
| `TRAINING_RESOURCE_GUARD` | RAM/CPU آزاد کافی نیست | Fitهای سنگین را سری، budget را متناسب و job را retry کنید |
| `operation aborted due to timeout` | دیتاست یا Fit از deadline گذشته | single-flight، مرحلهٔ کند، timeout و size را جدا بررسی کنید |
| `UNIFIED_SPLIT_MISSING_LABEL_CLASS` | یک split کلاس لازم ندارد | label distribution، split، horizon و minimum samples را اصلاح کنید |
| `ATTRIBUTE_ERROR` در TabM قدیمی | خطای فنی Python/artifact، نه رد کیفیت | traceback و قرارداد artifact را بررسی کنید |
| `UNIFIED_NEURAL_RESPONSE_ARTIFACT_PATH_INVALID` | Worker مسیر Artifact پاسخ Trainer را بیرون از root موردانتظار یا با نام نسخهٔ ناسازگار دیده است | پس از اصلاح Windows root، مسیر relative نسبت به ریشهٔ پروژه resolve می‌شود؛ resolved root/path، نام `<modelVersion>.joblib` و SHA-256 ثبت‌شده را بررسی کنید |
| `FOUNDATION_CAPABILITY_BLOCKED:*:KRONOS_*` | job اختیاری Kronos کد رسمی، checkpoint محلی یا قرارداد معتبر را پیدا نکرده است | `KRONOS_REPOSITORY_PATH`، commit رسمی، cache tokenizer/model و `LOCAL_FILES_ONLY` را بررسی کنید؛ Chronos باید مستقل ادامه دهد |
| Census روی `partial` مانده | همهٔ pageهای `asOf` ثابت هنوز مرور نشده‌اند یا API قطع شده است | Worker از cursor checkpoint ادامه می‌دهد؛ Snapshot را کامل جا نزنید و در صورت نیاز `census:fast-opportunity` را اجرا کنید |
| `EPERM ... rename ... fast-opportunity-census.snapshot.json` | در Windows یک reader/antivirus لحظه‌ای مقصد atomic replace را قفل کرده است | writer با backoff فقط همان rename را retry می‌کند و snapshot معتبر قبلی را حذف نمی‌کند؛ cursor حفظ و Census از checkpoint ادامه داده می‌شود |
| تست Python با `409 TRAINING_RESOURCE_BUSY` | سرویس واقعی در حال Fit است و قفل مشترک production را نگه داشته است | تست‌های پروژه برای هر suite مسیر قفل موقت و جدا دارند و هرگز قفل Fit زنده را حذف نمی‌کنند؛ ابتدا از `scripts/test-python.ps1` استفاده کنید. فقط lock فایل قدیمیِ بدون owner زنده و قدیمی‌تر از مهلت compatibility بازیابی می‌شود |
| نمودار ثابت | ممکن است event تازه نباشد یا source stale باشد | timestamp/sample/source badge را ببینید؛ داده جعل نکنید |
| `Cannot GET /` روی API | پورت API به‌جای Dashboard باز شده یا route قدیمی است | Dashboard را روی 3000 باز کنید؛ API روی 4000 است |

در Windows، Artifact root مدل‌های عصبی باید به یک مسیر absolute و سازگار resolve شود. اصلاح فعلی TabM root را از cwd اتفاقی جدا کرده است؛ بنابراین Worker، Training service و Inference یک ریشهٔ مشترک می‌بینند. اگر artifact پیدا نشد، path resolved و model-version metadata را بررسی کنید و فایل را دستی بین پوشه‌ها کپی نکنید.

### تست پذیرش قبل از Live

- PIT/revision leakage test؛
- deterministic dataset hash و feature order؛
- purged walk-forward، multiseed، locked holdout و stress؛
- simulator parity با broker metadata و هزینه؛
- order idempotency/replay، stale intent و duplicate send؛
- disconnect/reconnect و broker reconciliation؛
- Stop/TP/trailing monotonicity و gap handling؛
- emergency stop/flatten و restart recovery؛
- auth/allowlist/secret redaction؛
- dashboard/Telegram source-of-truth و no-fake-data؛
- resource/OOM/disk guard؛
- backup/restore و artifact compatibility.

[بازگشت به فهرست](#toc)

<a id="roadmap"></a>
## محدودیت‌های فعلی، هدف و نقشهٔ راه

### انجام‌شده در کد فعلی

- قرارداد point-in-time v2، timestampهای جدا و Revision append-only؛
- state مشترک v7 با ۲۴۲ Feature، هویت صریح نماد/کلاس دارایی و Headهای ۵/۱۵/۳۰ دقیقه؛
- Label cost-aware و fast-profit v5 با زمان first-passage نیم-R/1R/1.5R/2R؛ نیم-R فقط telemetry ارزیابی است و به‌تنهایی مجوز معامله نمی‌دهد؛
- Census تاریخی resumable برای همهٔ فرصت‌های بالغ M1 و Headهای neural چندوظیفه‌ای fast-profit؛
- walk-forward، multiseed، locked holdout، stress و Model Registry؛
- Coordinator واحد، Risk Guard، Demo execution و broker reconciliation؛
- feedback مسیر معامله، Router/Calibrator محدود و RL critic؛
- TabM/TCN/PatchTST/Causal-SSM/Chronos/Kronos به‌عنوان Challenger پژوهشی؛
- Expert capability registry، Bounded Demo-Advisory MoE Router v2، Attribution واقعی و Adaptive Conformal monitor؛
- Terminal Offline-CQL با transitionهای واقعی Demo، OPE قفل‌شده و Artifact امن Shadow؛
- Diffusion، Cross-Asset GNN و Candlestick Tiny‑ViT با پنجره‌های گذشته/حال، split علّی، baseline و gate افزایشی Locked OOS در Scheduler سری؛ artifact عددی checksum‌دار و inference پایدار یک‌دقیقه‌ای با `modelVersion` ثابت و قرارداد دقیق پنج‌دقیقه؛ TLOB/L2 readiness بدون دادهٔ جعلی؛
- مدل خبر چندزبانه، تقویم عددی و MQL5 bridge؛
- Dashboard/Telegram با no-data صریح، settings revision و audit؛
- Retention و resource guard.

### ناقص یا هدف آینده

- یک simulator مشترک و کاملاً همسان برای supervised/RL با commission، spread پویا، swap، latency، rejection، partial fill، margin و gap؛
- evidence مستقل و کافی از سوددهی؛ Bundleهای ردشده Edge اثبات‌شده نیستند؛
- signed ExecutionGuard EA کامل با HMAC، nonce، expiry، heartbeat محلی و kill switch آزموده؛
- RBAC/service identity/rate limit کامل روی همهٔ mutationها؛
- Feature store تحلیلی Timescale/Parquet در کنار Mongo lineage؛
- شواهد بیشتر و مستقل برای Offline-CQL/OPE پیش از هر دخالت بیشتر RL؛ IQL هنوز پیاده نشده است؛
- persist اختیاری snapshot تاریخچهٔ Router برای نگه‌داری بلندمدت؛ تاریخچهٔ علّی کوتاه‌مدت اکنون از feedback بازسازی می‌شود. Calibration قوی‌تر و آزمون مستقل اثر Conformal به‌عنوان veto همچنان آینده است؛
- Mamba رسمی تا فراهم‌شدن Linux/CUDA؛ TLOB/LiT تا Level-2 واقعی؛ IQL/GRPO تا transition/counterfactual معتبر؛ و هرگونه دخالت اجرایی GNN/Vision تا شواهد prequential مستقل و پایدار. Diffusion، GNN، Vision و Terminal CQL اکنون Shadow واقعی‌اند، نه authority سفارش؛
- بزرگ‌کردن Tiny‑ViT یا مدل گراف SGC فقط اگر نسخهٔ کوچک در چند رژیم ارزش افزودهٔ OOS و سپس prequential اثبات کند؛
- exit challenger که مستقل OOS قبول شده باشد؛
- دورهٔ Shadow/Demo طولانی با reconciliation و بدون mismatch.

### فازهای مهاجرت

0. Freeze baseline و ثبت snapshot/hash/معیار؛
1. تکمیل contractهای زمان، symbol، feature، label و cost؛
2. simulator مشترک و baselineهای ساده؛
3. regime، uncertainty، cross-market و specialistهای چندافقی؛
4. RL پژوهشی با replay، OPE، walk-forward و reward ضدGiveback؛
5. Risk Engine مستقل و اجرای امضاشده؛
6. عملیات، Dashboard، Telegram و observability؛
7. Shadow → Paper → Demo کنترل‌شده و فقط سپس بررسی Live.

قانون مهاجرت: legacy را یک‌باره حذف نکنید. ابتدا consumerها را به قرارداد جدید منتقل، خروجی دو مسیر را Shadow مقایسه، داده و artifact لازم را migrate، تست regression را سبز و سپس کد مرده را حذف کنید. فایل‌های Fast/Standard/RL legacy تا وقتی داده یا compatibility آن‌ها لازم است منبع اجرای مستقل نیستند ولی ممکن است برای migration باقی بمانند.

تعریف Done سوددهی نیست؛ Done فنی یعنی build/test، contract، lineage، risk و عملیات قابل‌بازتولیدند. ادعای سوددهی فقط با شواهد خارج از نمونه و اجرای واقعی مستقل پس از هزینه ممکن است و باز هم تضمین آینده نیست.

[بازگشت به فهرست](#toc)

<a id="risks"></a>
## ریسک‌های پروژه

| ریسک | کنترل لازم |
|---|---|
| نشت آینده، Revision و broker-time drift | availableTime، append-only، purge/embargo و quarantine |
| Overfit، test reuse و seed خوش‌شانس | locked holdout، multiseed، محدودیت دفعات نگاه و Champion comparison |
| هزینهٔ غیرواقعی | spread/commission/slippage/swap/latency و stress |
| نمونهٔ تکراری/هم‌پوشان | uniqueness و inverse concurrency |
| missing-as-zero | mask صریح، null/N/A و exclusion reason |
| Feature/artifact/schema mismatch | version/hash/order check و fail closed |
| stale market/news/model | TTL/freshness و HOLD |
| duplicate/replay/tampered order | idempotency، nonce، expiry، signature و audit |
| disconnect و state drift با broker | reconciliation دوره‌ای و broker-as-truth |
| symbol/tick/volume metadata اشتباه | خواندن metadata از MT5 و check دوباره قبل send |
| DD/risk counter drift یا Demo bypass | منبع broker، reset غیرمخرب و hard controls |
| gap، partial fill و rejection | simulator/engine state machine و محافظ broker-side |
| reward hacking و simulator mismatch RL | signed reward، OPE، stress و no-direct-execute |
| یک معاملهٔ noisy که وزن را خراب کند | shrinkage، winsorization، min samples/days و bounded shift |
| رژیم بازار و concept drift | rolling evidence، router با prior و rollback |
| Hallucination مدل زبان | structured extraction، citation/span، confidence و قالب فارسی |
| خبر تکراری یا منبع متعارض | clustering، source count و conflict feature |
| تقویم MT5 ناقص/Revision | checkpoint، actualAvailableAt و مقایسهٔ منابع |
| scraping نامعتبر | مجوز، Terms/robots، rate limit و cache |
| افشای Secret | secret store، redaction، rotation و عدم ثبت در Git/chat |
| Auth/CORS/Telegram abuse | allowlist، RBAC، confirmation، rate limit و origin محدود |
| نمودار جعلی یا mismatch پنل | source badge، N/A، timestamp و تست presentation |
| OOM/CPU/disk exhaustion | resource guard، serial jobs، data cap و retention |
| artifact deletion درحال استفاده | reference protection و minimum versions |
| big-bang migration | فازبندی، Shadow diff و rollback |
| ادعای سود تضمینی | گزارش صادقانه OOS/Demo و جداسازی snapshot تاریخی |
| emergency flatten نامطمئن | broker-side stop، kill switch و drill |
| مهاجرت DB ناقص | check/apply، backup، idempotent migration و restore test |

قاعدهٔ پذیرش: هیچ ریسک Critical بدون کنترل آزموده «پذیرفته‌شده» نیست. Demo بودن حساب ریسک فنی و کیفیت مدل را حذف نمی‌کند. Unknown به HOLD می‌رود، hard control از پنل خاموش نمی‌شود و هر تغییر حساس audit دارد.

[بازگشت به فهرست](#toc)

<a id="history"></a>
## Snapshotهای تاریخی

اعداد این بخش فقط شواهد نقطه‌ای از گذشته‌اند و وضعیت فعلی Runtime نیستند. برای وضعیت امروز Dashboard/API و broker history را ببینید.

| تاریخ | Snapshot | برداشت درست |
|---|---|---|
| ۲۰ ژوئیهٔ ۲۰۲۶ | یک ensemble قدیمی روی حدود ۲۹٬۶۹۴ نمونه، Validation مثبت ولی Test/Stress بسیار ضعیف‌تر؛ PPO و Fast منفی | baseline تاریخی، نه معماری فعلی و نه اثبات سود |
| ۲۳ ژوئیهٔ ۲۰۲۶ | ممیزی شکاف PIT، simulator، Risk و اجرای امن | آغاز بازطراحی؛ بسیاری از موارد آن امروز انجام شده یا در Roadmap مانده‌اند |
| ۲۶ ژوئیهٔ ۲۰۲۶ | نخستین TabM: برخی افق‌ها مثبت جزئی و برخی منفی؛ همه رد | Epoch کامل معادل قبولی نبود |
| ۲۷ ژوئیهٔ ۲۰۲۶ | ممیزی حساب/پیپر با زیان و نمونهٔ کم | دلیل جلوگیری از ادعای سوددهی |
| ۱ اوت ۲۰۲۶ | MT5 Demo قدیمی: ۲٬۰۸۷ معامله، PnL حدود ‎−۳۹۱٫۲۹ و PF حدود ۰٫۲۹۳؛ زیرمجموعه Unified نیز منفی | مسیرهای legacy/اکتشاف سوددهی را ثابت نکردند |
| ۷ اوت ۲۰۲۶ | Bundle `unified-20260807183439227-5ce57c85`: هر سه Head بدون timeout Fit شدند ولی Validation/Holdout منفی و رد شدند | pipeline واقعی کار کرد؛ Edge قبول نشد |
| ۷ اوت ۲۰۲۶ | Stage-A روی ۱۲٬۰۵۵ نمونه ROC-AUC حدود ۰٫۷۹ ولی AP lift/مثبت Holdout ناکافی | تشخیص رتبه‌ای امیدوارکننده اما غیرقابل ارتقا |
| ۷ اوت ۲۰۲۶ | PPO GBPUSD با Validation/Stress منفی رد شد | RL واقعاً آموزش دید ولی وزن اجرا نگرفت |
| ۷ اوت ۲۰۲۶ | یک Buy واقعی XAUUSD Demo حدود ۰٫۰۱ lot با RR خام حدود ۲٫۲۵ در Stop و زیان حدود ‎−۳٫۳۳ بسته شد | ارسال واقعی ثابت شد، سوددهی نه؛ outcome وارد feedback شد |
| ۸ اوت ۲۰۲۶ | Snapshot واقعی MT5 Demo: Balance حدود `667.40`، Equity حدود `667.69`، Drawdown حدود `9.01%`، ۲٬۲۶۷ معاملهٔ بسته‌شده و PnL ثبت‌شده حدود `−428.68` | این فقط تصویر همان لحظه است؛ نمودار باید snapshot broker را با timestamp نشان دهد، نه سری ساختگی یا مقدار زندهٔ hard-codeشده |
| ۸ اوت ۲۰۲۶ | Census کامل M1 با `asOf=2026-08-08T21:41:36.855Z`: تعداد ۴۵۵٬۹۰۷ ردیف پذیرفته از ۴۶۰٬۱۳۱ candidate، پوشش پنج نماد از ۱۴ آوریل تا ۷ اوت؛ fast 1R در پنج کندل حدود ۱۰٫۵۱٪، 2R حدود ۱٫۶۸٪ و Audit شش‌دلاری XAUUSD حدود ۱۶٫۷۲٪ از ۱۱۲٬۲۲۳ ردیف واجد شرایط | آمار توصیفی تاریخی برای طراحی/آزمون fast-profit است؛ به‌تنهایی precision مدل یا سود قابل معامله نیست |
| ۹ اوت ۲۰۲۶ UTC | TCN روی ۵/۱۵/۳۰ دقیقه اجرا شد: Head پنج‌دقیقه به‌علت نبود هر سه کلاس در Train اولیه خطای `WALK_FORWARD_TRAINING_SPLIT_MISSING_LABEL_CLASS` داد؛ ۱۵دقیقه Validation/Locked OOS منفی بود؛ ۳۰دقیقه Locked OOS حدود `+1.14%` و Stress حدود `+1.05%` داشت اما Validation حدود `−0.28%` و فقط ۱۸ معاملهٔ Holdout داشت، بنابراین Bundle رد شد | این شواهد نشان می‌دهد یک Holdout مثبت با Validation منفی و نمونهٔ فعال کم قابل ارتقا نیست. Planner بعد از این Snapshot با causal label-complete warm-up اصلاح شد؛ گیت کیفیت شل نشد |
| ۹ اوت ۲۰۲۶ UTC، بازآزمون کنترل‌شدهٔ TCN پنج‌دقیقه | همان Bundle با Planner اصلاح‌شده فقط برای Head پنج‌دقیقه Resume شد: ۱۰٬۴۱۷ ردیف به ۶٬۱۸۸ sequence علّی تبدیل شد؛ سه Fold × پنج Seed، Locked holdout و Stress کامل اجرا شدند و دیگر خطای missing-label-class رخ نداد. Validation OOS حدود `−0.42%` با ۴۷ معامله، Locked holdout حدود `−1.52%` با ۱۷۷ معامله و Hit حدود `47.46%`، و Stress حدود `−2.34%` بود. Head با هفت دلیل کیفیت رد شد | اصلاح فنی اثبات شد، اما Edge سودآور اثبات نشد؛ نسخهٔ `unified_market_5m-20260809T060337279647Z-fd17b68d` فقط Research/Shadow می‌ماند و وزن اجرایی نمی‌گیرد |
| ۹ اوت ۲۰۲۶ UTC | Snapshot واقعی Specialist با ۵ Diffusion، ۵ GNN و ۵ Vision روی سه تا چهار پنجرهٔ مستقل گذشته/حال تولید شد. Diffusion برای هر نماد حدود ۴٬۶۴۹ تا ۶٬۴۳۴ نمونه دید ولی برتری افزایشی پایدار نسبت به bootstrap ثابت نشد. GNN و Vision نیز گیت paired Locked OOS را رد کردند؛ نمونهٔ XAU Vision اختلاف OOS مثبت بسیار کوچک داشت اما کران پایین bootstrap منفی و بازده Candidate حدود `−4.81%` بود | اجرای کد و نمودار OOS واقعی است، اما هیچ Edge قابل‌اعتماد یا مجوز سفارش تولید نشد. `predictionsRecorded=0` در تعطیلی آخرهفته نتیجهٔ درست freshness و quality gate است، نه خاموش‌بودن مسیر |
| ۹ اوت ۲۰۲۶ UTC | Router v2 با ۱۰۵٬۷۰۴ Outcome بالغ در پنجرهٔ ۳۱روزه، ۷۵ scope و ۶۵۴ نقطهٔ تاریخچهٔ علّی بالا آمد؛ ۵۹ خلاصهٔ Conformal شواهد کافی داشتند، اما scope وزندار صفر بود | Pipeline وزن‌دهی و نمودارها واقعی‌اند؛ چون هنوز Challenger هم‌قرارداد با شواهد مثبت کافی وجود ندارد، وزن خارجی درست و صادقانه صفر است. صفر بودن وزن در این Snapshot خرابی یا مجوز شل‌کردن گیت نیست |
| ۹ اوت ۲۰۲۶ UTC | نسخهٔ `expert-router-neural-slices-v2` با Coordinator واحد، سقف مشترک ۱۵٪ برای Expert+RL، fingerprint دیتاست/RL/Specialist، آموزش یک-Head-در-هر-نوبت TCN/PatchTST/SSM، صف سری priority/age-aware و دسترسی HTTPS احراز هویت‌شده Deploy شد | استقرار معماری و قابلیت ممیزی ثابت شد؛ بازار تعطیل بود و این رویداد هیچ ادعای سود یا معاملهٔ تازه ایجاد نمی‌کند |
| ۱۱ اوت ۲۰۲۶ UTC | timeout حمل دیتاست، 422 آموزش زبان، retry بازخورد، drift Slice، Router سنگین، قرارداد جاری Specialist و inference لحظه‌ای Offline-CQL اصلاح شد؛ Portfolio/Router durable SWR و وضعیت سه‌محوره اضافه شد | چرخهٔ سفارش دیگر منتظر اسکن ۱۲۰هزار Prediction نمی‌ماند؛ مدل‌های قابل‌اجرا Shadow opinion واقعی می‌سازند، اما وزن تا شاهد بالغ مثبت صفر می‌ماند و هیچ گیت کیفیتی دور زده نشد |
| ۹ اوت ۲۰۲۶ UTC | Retention آموزش زبان خبر teacher-stratified شد و تست‌های علّیِ teacher قدیمی، self-label، خبر آینده، زمان Analysis و محتوای تکراری اضافه شد | مدل ساعتی دیگر به‌علت پرشدن سقف با هزاران برچسب ضعیف، شواهد مستقل قدیمی را گم نمی‌کند؛ بااین‌حال قبولی کیفیت مستقل همچنان شرط ساخت Artifact تازه است |
| ۹ اوت ۲۰۲۶، `asOf≈14:52Z`، حساب MT5 Demo | نسخهٔ `expert-router-specialists-backfill-v4` پس از `pnpm test`, lint و build کامل Deploy شد: بازسازی Feature صفحه‌ای/Resume-safe، قرارداد مشترک `technical-features-v4-bounded-240`، ایندکس یکتای TechnicalFeature با صفر duplicate، inference یک‌دقیقه‌ای Artifactهای Specialist، نمودار Fit فعال و دسترسی مستقیم `https://185.250.249.75` فعال شدند. پس از Restart تعداد ۳۸ Agent همگی online، خطا/stale صفر، منابع نمودار ۹/۹ و Root مستقیم 401 احراز هویت‌شده بود | این Snapshot سلامت فنی و امنیت دسترسی را ثابت می‌کند، نه سوددهی. بازار آخرهفته بسته و Router خارجی همچنان به‌درستی بدون scope وزندار بود تا Challenger هم‌قرارداد شواهد مثبت بالغ جمع کند |

Snapshot تازه باید `asOf`, account mode، source، sample count و scope داشته باشد. اعداد بالا نباید به‌عنوان مقدار زنده در UI hard-code شوند.

[بازگشت به فهرست](#toc)

<a id="references"></a>
## منابع پژوهشی

این منابع انگیزهٔ طراحی و روش آزمون‌اند، نه نسخهٔ آمادهٔ سودده یا مجوز کپی مستقیم کد:

- [Advances in Financial Machine Learning / Triple-barrier-related practice](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253) برای برچسب و ارزیابی هزینه‌آگاه؛
- [DeepLOB](https://arxiv.org/abs/1808.03668) و [LOBFrame](https://github.com/FinancialComputingUCL/LOBFrame) برای ساختار بازار؛ دادهٔ فعلی ما LOB کامل نیست؛
- [Microsoft Qlib high-frequency](https://github.com/microsoft/qlib/blob/main/docs/component/highfreq.rst) برای pipeline پژوهشی؛
- [Temporal Fusion Transformer](https://research.google/pubs/temporal-fusion-transformers-for-interpretable-multi-horizon-time-series-forecasting/) برای چندافقی و تفسیرپذیری؛
- [TabM](https://github.com/yandex-research/tabm)، [PatchTST](https://arxiv.org/abs/2211.14730) و [TimesNet](https://arxiv.org/abs/2210.02186) برای مدل‌های جدولی/توالی؛
- [Chronos](https://github.com/amazon-science/chronos-forecasting) و [TimesFM](https://github.com/google-research/timesfm) برای Foundation forecasting؛
- [Kronos](https://github.com/shiyu-coder/Kronos) برای tokenizer و Transformer مخصوص OHLCV؛ خود مستند رسمی نیز backtest نمونه را production-ready نمی‌داند؛
- [Moirai-MoE در ICML 2025](https://proceedings.mlr.press/v267/liu25an.html) برای specialization توکنی sparse؛ checkpoint غیرتجاری یا dependency ناسازگار نباید بی‌بررسی وارد اجرا شود؛
- [Mamba رسمی](https://github.com/state-spaces/mamba) و [S-Mamba](https://arxiv.org/abs/2403.11144) برای State Space sequence research؛
- [TLOB](https://arxiv.org/abs/2502.15757) برای Transformer دفتر سفارش؛ این روش بدون Level-2 واقعی قابل بازسازی از کندل نیست؛
- [FinRL](https://github.com/AI4Finance-Foundation/FinRL) و [Offline RL tutorial](https://arxiv.org/abs/2005.01643) برای طراحی آزمایش RL؛
- [PPO](https://arxiv.org/abs/1707.06347)، [CQL](https://proceedings.neurips.cc/paper/2020/hash/0d2b2061826a5df3221116a5085a6052-Abstract.html)، [IQL](https://mlanthology.org/iclr/2022/kostrikov2022iclr-offline/) و [DeepSeekMath/GRPO](https://arxiv.org/abs/2402.03300) برای policy optimization؛ هیچ‌کدام بدون transition/OPE معتبر وعدهٔ سود نیستند؛
- [Conformalized Quantile Regression](https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html) برای عدم‌قطعیت؛
- [Adaptive Conformal Predictions](https://proceedings.mlr.press/v230/hallberg-szabadvary24a.html) برای مانیتورکردن پوشش در توزیع متغیر؛
- [Diffusion-TS](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d64740dd69bcc90ba225a182984b81ba-Abstract-Conference.html) برای سناریوسازی احتمالاتی؛
- [Concept drift survey](https://www.jmlr.org/papers/v20/18-232.html) برای تغییر رژیم؛
- [MQL5 Economic Calendar](https://www.mql5.com/en/docs/calendar) و [CalendarValueLast](https://www.mql5.com/en/docs/calendar/calendarvaluelast) برای پل تقویم؛
- [FRED realtime/vintage](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html) و [Trading Economics schema](https://docs.tradingeconomics.com/economic_calendar/schema/) برای دادهٔ macro؛
- [NY Fed: Stop-loss orders and price cascades](https://www.newyorkfed.org/research/staff_reports/sr150.html) و [Order Flow Imbalance](https://arxiv.org/abs/1011.6402) برای فرضیه‌های نقدشوندگی؛ این منابع هویت یا نیت بازیگر را آشکار نمی‌کنند؛
- [Google TimesFM model](https://huggingface.co/google/timesfm-2.5-200m-pytorch) و [PyPI timesfm](https://pypi.org/project/timesfm/) برای Provider اختیاری رسمی.

### قانون نگه‌داری سند

از این پس هر PR/تغییر که Feature، Label، مدل، Action/Reward، گیت، Endpoint، Runtime setting، نمودار، فرمان، فایل مهم یا وضعیت Roadmap را عوض می‌کند باید همین `README.md` را در همان تغییر به‌روز کند. عدد Runtime باید تاریخ و منبع داشته باشد؛ هدف آینده باید با برچسب «هدف» نوشته شود؛ نتیجهٔ قدیمی باید در Snapshot تاریخی بماند؛ و هیچ Secret یا Credential وارد سند نشود.

[بازگشت به فهرست](#toc)
