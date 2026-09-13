'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import type {
  ActionPreview,
  ControlActionName,
  ControlErrorResponse,
  ControlMutationResponse,
  ControlReadResponse,
  RuntimeSettingGroup,
  RuntimeSettingView,
  SettingIntentPreview,
  SettingsDashboardData
} from '../lib/control-contract';
import { headLevelProgress, recordedRuntimeSeconds } from '../lib/agent-progress';

type Drafts = Record<string, string>;
type Confirmation =
  | { kind: 'setting'; preview: SettingIntentPreview }
  | { kind: 'action'; preview: ActionPreview; reason: string }
  | null;

const groupOrder: RuntimeSettingGroup[] = ['risk', 'unified_demo', 'fast_demo', 'rl_demo', 'learning'];
const groupLabels: Record<RuntimeSettingGroup, { title: string; description: string }> = {
  risk: { title: 'ریسک عمومی', description: 'محدودیت‌های مشترک Standard، Paper و مسیرهای عمومی' },
  unified_demo: { title: 'Unified Candidate Demo', description: 'کنترل‌های مؤثر Lane معاملاتی فعال؛ فقط حساب واقعی Demo و با Live خاموش' },
  fast_demo: { title: 'Fast Scalp Demo', description: 'اکتشاف محدود کاندیدها؛ فقط حساب واقعی Demo' },
  rl_demo: { title: 'RL Demo', description: 'اجرای سیاست و محدودیت‌های اختصاصی محیط دمو' },
  learning: { title: 'یادگیری و زمان‌بندی', description: 'چرخه‌های بازآموزی؛ مستقل از مجوز عبور سفارش' }
};
const actionLabels: Record<ControlActionName, { title: string; description: string }> = {
  standard_training: { title: 'آموزش مدل یکپارچه', description: 'آموزش هماهنگ headهای ۵، ۱۵ و ۳۰ دقیقه با state مشترک' },
  news_language_training: { title: 'آموزش زبان خبر', description: 'آموزش و آزمون زمانی مدل چندزبانه با معلم مستقل؛ پژوهشی و بدون مجوز سفارش' },
  fast_scalp_training: { title: 'آموزش Fast قدیمی (تحقیق)', description: 'فقط benchmark دستی؛ در تصمیم و paper استفاده نمی‌شود' },
  rl_training: { title: 'آموزش RL (تحقیق)', description: 'ارزیابی دستی PPO؛ مجوز ورود یا سفارش ندارد' },
  feedback_label: { title: 'برچسب‌گذاری بازخورد', description: 'تکمیل outcome پیش‌بینی‌های بالغ‌شده' },
  demo_session_reset: { title: 'بازنشانی امن نشست Demo', description: 'با حساب واقعیِ Demo و بدون پوزیشن باز، یک epoch حسابرسی‌شده می‌سازد و فقط سهمیهٔ مؤثر معامله و باخت متوالی Unified را از صفر می‌شمارد؛ تاریخچه، Drawdown و گیت‌های سخت حفظ می‌شوند' }
};
const statusFa: Record<string, string> = {
  applied: 'اعمال‌شده', pending: 'در صف', running: 'در حال اجرا', completed: 'تکمیل‌شده', failed: 'ناموفق',
  healthy: 'سالم', waiting: 'در انتظار', blocked: 'ردشده/مسدود', error: 'خطا', disabled: 'غیرفعال',
  rejected: 'ردشده', approved: 'تأییدشده', deployed: 'فعال', evaluated: 'ارزیابی‌شده', trained: 'آموزش‌دیده'
};
const errorFa: Record<string, string> = {
  DASHBOARD_PIN_INVALID: 'PIN کنترل صحیح نیست.',
  DASHBOARD_CONTROL_READ_ONLY: 'کنترل داشبورد در حالت فقط‌خواندنی است.',
  CSRF_VALIDATION_FAILED: 'نشست امنیتی منقضی شده؛ صفحه را تازه‌سازی کن.',
  ORIGIN_NOT_ALLOWED: 'مبدأ این درخواست مجاز نیست.',
  SETTING_VALUE_UNCHANGED: 'مقدار جدید با مقدار فعلی یکسان است.',
  SETTING_BELOW_MINIMUM: 'مقدار از حداقل امن کمتر است.',
  SETTING_ABOVE_MAXIMUM: 'مقدار از حداکثر امن بیشتر است.',
  SETTING_INTENT_EXPIRED: 'مهلت تأیید تمام شده؛ دوباره پیش‌نمایش بگیر.',
  SETTINGS_CHANGED_REVIEW_AGAIN: 'تنظیمات هم‌زمان تغییر کرده‌اند؛ دوباره بررسی کن.',
  DEMO_SETTING_REQUIRES_DEMO_MODE_AND_LIVE_DISABLED: 'این تنظیم فقط در Demo و با Live خاموش قابل تغییر است.',
  CONTROL_API_UNAVAILABLE: 'API کنترل در دسترس نیست.',
  CONTROL_REQUEST_FAILED: 'درخواست کنترل انجام نشد.'
};

const number = (value: unknown, digits = 2): string => typeof value === 'number' && Number.isFinite(value)
  ? new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value)
  : '—';
const percent = (value: unknown, digits = 2): string => typeof value === 'number' && Number.isFinite(value)
  ? `${number(value * 100, digits)}٪`
  : '—';
const timestamp = (value: unknown): string => {
  if (typeof value !== 'string') return '—';
  const date = new Date(value);
  return Number.isFinite(date.getTime()) ? date.toLocaleString('fa-IR') : '—';
};
const duration = (seconds: number | null): string => {
  if (seconds === null) return 'N/A';
  const hours = Math.floor(seconds / 3_600);
  const minutes = Math.floor(seconds % 3_600 / 60);
  return hours > 0 ? `${number(hours, 0)} ساعت و ${number(minutes, 0)} دقیقه` : `${number(minutes, 0)} دقیقه`;
};
const sourceFa = (source: RuntimeSettingView['source']): string => source === 'runtime' ? 'Runtime / پنل' : 'Environment / .env';

function settingValue(setting: RuntimeSettingView, value = setting.value): string {
  if (setting.kind === 'boolean') return value === true ? 'فعال' : 'غیرفعال';
  if (setting.unit === 'percent') return percent(value, 3);
  if (setting.unit === 'seconds') {
    const seconds = Number(value);
    if (seconds >= 86_400 && seconds % 86_400 === 0) return `${number(seconds / 86_400, 0)} روز`;
    if (seconds >= 3_600 && seconds % 3_600 === 0) return `${number(seconds / 3_600, 0)} ساعت`;
    return `${number(seconds, 0)} ثانیه`;
  }
  if (setting.unit === 'minutes') return `${number(Number(value), 0)} دقیقه`;
  if (setting.unit === 'r_multiple') return `${number(Number(value), 3)}R`;
  return number(value, setting.kind === 'integer' ? 0 : 4);
}

function draftValue(setting: RuntimeSettingView): string {
  if (setting.kind === 'boolean') return String(setting.value);
  return String(setting.unit === 'percent' ? Number(setting.value) * 100 : setting.value);
}

function proposedValue(setting: RuntimeSettingView, draft: string): boolean | number | null {
  if (setting.kind === 'boolean') return draft === 'true' ? true : draft === 'false' ? false : null;
  const parsed = Number(draft);
  if (!Number.isFinite(parsed)) return null;
  const value = setting.unit === 'percent' ? parsed / 100 : parsed;
  return setting.kind === 'integer' && !Number.isInteger(value) ? null : value;
}

function StatusPill({ status }: { status: string | undefined }): React.ReactElement {
  const value = status ?? 'unknown';
  return <span className={`settings-status settings-status-${value}`}>{statusFa[value] ?? value}</span>;
}

function Gauge({ label, value, limit, detail }: { label: string; value?: number; limit?: number; detail: string }): React.ReactElement {
  const ratio = typeof value === 'number' && typeof limit === 'number' && limit > 0 ? value / limit : 0;
  return <div className={`risk-gauge ${ratio >= 1 ? 'is-blocked' : ratio >= .8 ? 'is-warning' : ''}`}>
    <div className="risk-gauge-head"><span>{label}</span><b>{percent(value)} / {percent(limit)}</b></div>
    <div className="risk-gauge-track"><span style={{ width: `${Math.max(0, Math.min(100, ratio * 100))}%` }} /></div>
    <small>{detail}</small>
  </div>;
}

export function SettingsControlCenter(): React.ReactElement {
  const [data, setData] = useState<SettingsDashboardData | null>(null);
  const [csrfToken, setCsrfToken] = useState('');
  const [pin, setPin] = useState('');
  const [reason, setReason] = useState('تنظیم از مرکز کنترل داشبورد');
  const [drafts, setDrafts] = useState<Drafts>({});
  const [confirmation, setConfirmation] = useState<Confirmation>(null);
  const [loading, setLoading] = useState(true);
  const [working, setWorking] = useState(false);
  const [notice, setNotice] = useState<{ kind: 'ok' | 'error'; text: string } | null>(null);

  const refresh = useCallback(async (silent = false): Promise<void> => {
    if (!silent) setLoading(true);
    try {
      const response = await fetch('/api/control/settings', { cache: 'no-store', credentials: 'same-origin' });
      const payload = await response.json() as ControlReadResponse | ControlErrorResponse;
      if (!response.ok || !payload.ok) throw new Error(payload.ok ? 'CONTROL_READ_FAILED' : payload.error);
      setData(payload.data);
      setCsrfToken(payload.csrfToken);
      setDrafts((current) => {
        const next = { ...current };
        for (const setting of payload.data.runtime?.settings ?? []) {
          if (!(setting.key in next)) next[setting.key] = draftValue(setting);
        }
        return next;
      });
    } catch (error) {
      setNotice({ kind: 'error', text: errorFa[error instanceof Error ? error.message : ''] ?? 'دریافت مرکز تنظیمات ناموفق بود.' });
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => void refresh(true), 30_000);
    return () => clearInterval(timer);
  }, [refresh]);

  const mutate = useCallback(async (body: Record<string, unknown>): Promise<unknown> => {
    if (!csrfToken) throw new Error('CSRF_VALIDATION_FAILED');
    const response = await fetch('/api/control/settings', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'content-type': 'application/json', 'x-csrf-token': csrfToken },
      body: JSON.stringify({ ...body, pin })
    });
    const payload = await response.json() as ControlMutationResponse | ControlErrorResponse;
    if (!response.ok || !payload.ok) throw new Error(payload.ok ? 'CONTROL_REQUEST_FAILED' : payload.error);
    return payload.result;
  }, [csrfToken, pin]);

  const previewSetting = async (setting: RuntimeSettingView): Promise<void> => {
    const proposed = proposedValue(setting, drafts[setting.key] ?? draftValue(setting));
    if (proposed === null) {
      setNotice({ kind: 'error', text: 'مقدار واردشده معتبر نیست.' });
      return;
    }
    setWorking(true); setNotice(null);
    try {
      const result = await mutate({ operation: 'preview_setting', key: setting.key, proposedValue: proposed, reason }) as SettingIntentPreview;
      setConfirmation({ kind: 'setting', preview: result });
    } catch (error) {
      const code = error instanceof Error ? error.message : '';
      setNotice({ kind: 'error', text: errorFa[code] ?? code });
      if (code === 'CSRF_VALIDATION_FAILED') void refresh(true);
    } finally { setWorking(false); }
  };

  const confirmSetting = async (): Promise<void> => {
    if (confirmation?.kind !== 'setting') return;
    setWorking(true); setNotice(null);
    try {
      await mutate({ operation: 'confirm_setting', intentId: confirmation.preview.intentId });
      setNotice({ kind: 'ok', text: 'تنظیم ثبت شد و همگام‌سازی سرویس‌ها آغاز شد.' });
      setConfirmation(null); setDrafts({});
      await refresh(true);
    } catch (error) {
      const code = error instanceof Error ? error.message : '';
      setNotice({ kind: 'error', text: errorFa[code] ?? code });
    } finally { setWorking(false); }
  };

  const cancelSetting = async (): Promise<void> => {
    if (confirmation?.kind !== 'setting') return;
    setWorking(true);
    try { await mutate({ operation: 'cancel_setting', intentId: confirmation.preview.intentId }); }
    catch { /* The local preview can still be safely dismissed. */ }
    finally { setWorking(false); setConfirmation(null); }
  };

  const previewAction = async (action: ControlActionName): Promise<void> => {
    setWorking(true); setNotice(null);
    try {
      const result = await mutate({ operation: 'preview_action', action }) as ActionPreview;
      setConfirmation({ kind: 'action', preview: result, reason });
    } catch (error) {
      const code = error instanceof Error ? error.message : '';
      setNotice({ kind: 'error', text: errorFa[code] ?? code });
    } finally { setWorking(false); }
  };

  const confirmAction = async (): Promise<void> => {
    if (confirmation?.kind !== 'action') return;
    setWorking(true); setNotice(null);
    try {
      await mutate({ operation: 'confirm_action', action: confirmation.preview.action, previewToken: confirmation.preview.token, reason: confirmation.reason });
      setNotice({ kind: 'ok', text: 'درخواست اجرا با موفقیت در صف کم‌حافظه ثبت شد.' });
      setConfirmation(null);
      await refresh(true);
    } catch (error) {
      const code = error instanceof Error ? error.message : '';
      setNotice({ kind: 'error', text: errorFa[code] ?? code });
    } finally { setWorking(false); }
  };

  const settingsByGroup = useMemo(() => Object.fromEntries(groupOrder.map((group) => [
    group,
    data?.runtime?.settings.filter((setting) => setting.group === group) ?? []
  ])) as Record<RuntimeSettingGroup, RuntimeSettingView[]>, [data]);
  const current = (key: string): number | undefined => {
    const value = data?.runtime?.settings.find((setting) => setting.key === key)?.value;
    return typeof value === 'number' ? value : undefined;
  };
  const currentBoolean = (key: string): boolean =>
    data?.runtime?.settings.find((setting) => setting.key === key)?.value === true;
  const unlocked = Boolean(data?.controlEnabled && pin);
  const demoLocked = (setting: RuntimeSettingView): boolean => setting.demoOnly
    && (data?.runtime?.configuredMode !== 'demo' || data?.runtime?.liveTradingEnabled === true);
  const unifiedDemoReliability =
    data?.learning.demoExperience?.reliability?.byStrategy?.unified_candidate;

  if (loading && !data) return <section className="settings-loading card">در حال دریافت مرکز تنظیمات امن…</section>;

  return <div className="settings-center">
    <section className={`settings-security card ${data?.controlEnabled ? 'is-enabled' : 'is-readonly'}`}>
      <div>
        <p className="eyebrow">SECURE CONTROL GATE</p>
        <h2>{data?.controlEnabled ? 'کنترل تغییرات فعال است' : 'حالت فقط‌خواندنی'}</h2>
        <p>{data?.controlNotice}</p>
      </div>
      <div className="settings-unlock">
        <label htmlFor="dashboard-control-pin">PIN کنترل</label>
        <input id="dashboard-control-pin" type="password" value={pin} onChange={(event) => setPin(event.target.value)} autoComplete="off" placeholder="فقط هنگام تغییر وارد کن" disabled={!data?.controlEnabled} />
        <small>PIN فقط با درخواست مستقیم به مسیر server-only ارسال می‌شود و ذخیره نمی‌شود.</small>
      </div>
      <div className="settings-reason">
        <label htmlFor="dashboard-change-reason">دلیل ثبت در Audit</label>
        <input id="dashboard-change-reason" value={reason} maxLength={300} onChange={(event) => setReason(event.target.value)} disabled={!data?.controlEnabled} />
      </div>
    </section>

    {notice ? <div className={`settings-notice ${notice.kind}`}>{notice.text}</div> : null}
    {data?.warnings.length ? <div className="settings-notice warning">بعضی داده‌ها موقتاً در دسترس نیستند: {data.warnings.join(' | ')}</div> : null}

    <section className="settings-kpis">
      <article><small>Revision مرکزی</small><b>{number(data?.runtime?.revision, 0)}</b><span>{timestamp(data?.runtime?.generatedAt)}</span></article>
      <article><small>API</small><b><StatusPill status={data?.runtime?.application.api.status} /></b><span>rev {number(data?.runtime?.application.api.revision, 0)}</span></article>
      <article><small>Trading Engine</small><b><StatusPill status={data?.runtime?.application.tradingEngine.status} /></b><span>rev {number(data?.runtime?.application.tradingEngine.revision, 0)}</span></article>
      <article><small>Workers</small><b><StatusPill status={data?.runtime?.application.workers?.status ?? 'pending'} /></b><span>rev {number(data?.runtime?.application.workers?.revision, 0)}</span></article>
      <article><small>حالت حساب</small><b>{data?.runtime?.configuredMode ?? '—'}</b><span>Live: {data?.runtime?.liveTradingEnabled ? 'فعال' : 'خاموش'}</span></article>
    </section>

    <section className="card settings-risk-usage">
      <div className="settings-section-title"><div><p className="eyebrow">LIVE RISK USAGE</p><h2>مصرف فعلی محدودیت‌ها</h2></div><span>{timestamp(data?.riskUsage?.timestamp)}</span></div>
      {currentBoolean('demoUnrestrictedExecutionEnabled') ? <div className="settings-notice warning">Demo Lab نامحدود فعال است؛ DD، تعداد معامله/پوزیشن، باخت متوالی، confidence و blackout خبر مانع سفارش Demo نمی‌شوند و فقط پایش می‌شوند.</div> : null}
      {data?.riskUsage?.available ? <>
        <div className="risk-gauge-grid">
          <Gauge label="افت روزانه / عمومی" value={data.riskUsage.dailyDrawdown} limit={current('maxDailyDrawdown')} detail="Standard، Paper و مسیر عمومی." />
          <Gauge label="افت روزانه / Fast Demo" value={data.riskUsage.dailyDrawdown} limit={current('fastScalpDemoMaxDailyDrawdown')} detail="فقط rejected_exploration در Demo؛ رسیدن مساوی سقف نیز مسدود می‌کند." />
          <Gauge label="افت روزانه / RL Demo" value={data.riskUsage.dailyDrawdown} limit={current('rlDemoMaxDailyDrawdown')} detail="حد مستقل اجرای سیاست RL روی حساب دمو." />
          <Gauge label="افت کل / عمومی" value={data.riskUsage.totalDrawdown} limit={current('maxTotalDrawdown')} detail="افت شناور نسبت به Balance فعلی." />
          <Gauge label="افت کل / Fast Demo" value={data.riskUsage.totalDrawdown} limit={current('fastScalpDemoMaxTotalDrawdown')} detail="حد مستقل آزمایش Fast Scalp روی Demo." />
          <Gauge label="افت کل / RL Demo" value={data.riskUsage.totalDrawdown} limit={current('rlDemoMaxTotalDrawdown')} detail="حد مستقل سیاست RL روی Demo." />
        </div>
        <div className="settings-risk-facts">
          <span>Balance <b>{number(data.riskUsage.balance)}</b></span><span>Equity <b>{number(data.riskUsage.equity)}</b></span>
          <span>معاملات امروز <b>{number(data.riskUsage.tradesToday, 0)}</b></span><span>باخت متوالی <b>{number(data.riskUsage.consecutiveLosses, 0)}</b></span>
          <span>پوزیشن باز <b>{number(data.riskUsage.openPositions, 0)}</b></span><span>PnL امروز <b>{number(data.riskUsage.realizedPnlToday)}</b></span>
        </div>
      </> : <p className="empty">Snapshot ریسک MT5 فعلاً در دسترس نیست؛ هیچ تغییری بر اساس داده ناقص انجام نده.</p>}
    </section>

    {groupOrder.map((group) => <section className="settings-group" key={group}>
      <div className="settings-section-title"><div><p className="eyebrow">{group.toUpperCase()}</p><h2>{groupLabels[group].title}</h2><p className="muted">{groupLabels[group].description}</p></div></div>
      <div className="settings-grid">
        {settingsByGroup[group].map((setting) => {
          const locked = demoLocked(setting);
          const min = setting.min === undefined ? '—' : settingValue(setting, setting.min);
          const max = setting.max === undefined ? '—' : settingValue(setting, setting.max);
          return <article className="setting-card" key={setting.key}>
            <div className="setting-card-head"><div><h3>{setting.labelFa}</h3><code>{setting.env}</code></div><span className={`setting-source source-${setting.source}`}>{sourceFa(setting.source)}</span></div>
            <p>{setting.descriptionFa}</p>
            <div className="setting-current"><span>مقدار مؤثر</span><strong>{settingValue(setting)}</strong><small>پیش‌فرض محیط: {settingValue(setting, setting.envValue)}</small></div>
            <div className="setting-bounds"><span>حداقل: {min}</span><span>حداکثر: {max}</span><span>گام: {setting.step === undefined ? '—' : settingValue(setting, setting.step)}</span></div>
            <div className="setting-targets">اعمال روی: {setting.targets.join(' + ')} {setting.demoOnly ? <b>• فقط Demo</b> : null}</div>
            <div className="setting-editor">
              {setting.kind === 'boolean'
                ? <select value={drafts[setting.key] ?? draftValue(setting)} onChange={(event) => setDrafts((value) => ({ ...value, [setting.key]: event.target.value }))} disabled={!data?.controlEnabled || locked}>
                  <option value="true">فعال</option><option value="false">غیرفعال</option>
                </select>
                : <div className="setting-number-input"><input type="number" min={setting.min === undefined ? undefined : setting.unit === 'percent' ? setting.min * 100 : setting.min} max={setting.max === undefined ? undefined : setting.unit === 'percent' ? setting.max * 100 : setting.max} step={setting.step === undefined ? 'any' : setting.unit === 'percent' ? setting.step * 100 : setting.step} value={drafts[setting.key] ?? draftValue(setting)} onChange={(event) => setDrafts((value) => ({ ...value, [setting.key]: event.target.value }))} disabled={!data?.controlEnabled || locked} /><span>{setting.unit === 'percent' ? '٪' : setting.unit === 'seconds' ? 'ثانیه' : setting.unit === 'minutes' ? 'دقیقه' : setting.unit === 'r_multiple' ? 'R' : ''}</span></div>}
              <button type="button" onClick={() => void previewSetting(setting)} disabled={!unlocked || working || locked}>پیش‌نمایش تغییر</button>
            </div>
            {locked ? <small className="setting-lock">در Live یا حالت غیر Demo قفل است.</small> : null}
          </article>;
        })}
      </div>
    </section>)}

    <section className="card settings-training-actions">
      <div className="settings-section-title"><div><p className="eyebrow">ONE-SHOT CONTROL</p><h2>اجرای کنترل‌شده آموزش</h2><p className="muted">این دکمه‌ها کیفیت مدل را دور نمی‌زنند؛ فقط یک کار idempotent را وارد صف کم‌حافظه می‌کنند.</p></div></div>
      <div className="training-action-grid">
        {(Object.keys(actionLabels) as ControlActionName[]).map((action) => <article key={action}><h3>{actionLabels[action].title}</h3><p>{actionLabels[action].description}</p><button type="button" onClick={() => void previewAction(action)} disabled={!unlocked || working}>بررسی و اجرا</button></article>)}
      </div>
    </section>

    <section className="settings-group">
      <div className="settings-section-title"><div><p className="eyebrow">LEARNING TELEMETRY</p><h2>وضعیت واقعی یادگیری</h2><p className="muted">Blocked در این بخش معمولاً یعنی مدل آموزش دیده اما از quality gate عبور نکرده است.</p></div></div>
      <div className="learning-grid">
        {data?.learning.agents.map((agent) => {
          const headProgress = headLevelProgress(agent);
          const runtime = agent.status === 'running' ? recordedRuntimeSeconds(agent.startedAt, Date.now()) : null;
          return <article className="learning-card" key={agent.id}>
            <div><h3>{agent.label}</h3><StatusPill status={agent.status} /></div><p>{agent.detail}</p><small>{agent.phase} • heartbeat {timestamp(agent.lastHeartbeatAt)}</small>
            {headProgress ? <div className="agent-head-progress" data-progress-level="completed-heads">
              <div><b>Headهای کامل‌شده {number(headProgress.completedHeads, 0)}/{number(headProgress.totalHeads, 0)}</b><span>مدت اجرا: {duration(runtime)}</span></div>
              <div className="learning-progress" role="progressbar" aria-label="نسبت Headهای کاملاً پایان‌یافته" aria-valuemin={0} aria-valuemax={headProgress.totalHeads} aria-valuenow={headProgress.completedHeads}><span style={{ width: `${headProgress.completionPercent}%` }} /></div>
              <small>Head-level است؛ پیشرفت epoch داخل Head فعلی: N/A.</small>
            </div> : agent.progress !== null && agent.progress !== undefined ? <div className="learning-progress" role="progressbar" aria-label="پیشرفت گزارش‌شده توسط Worker" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.max(0, Math.min(100, agent.progress))}><span style={{ width: `${Math.max(0, Math.min(100, agent.progress))}%` }} /></div> : null}
            <div className="learning-metrics">{Object.entries(agent.metrics ?? {}).slice(0, 5).map(([key, value]) => <span key={key}>{key}: <b>{String(value)}</b></span>)}</div>
          </article>;
        })}
      </div>
      <div className="model-summary-grid">
        <article><small>آخرین مدل عمومی</small><b>{data?.learning.latestModel?.algorithm ?? '—'}</b><StatusPill status={data?.learning.latestModel?.status} /><code>{data?.learning.latestModel?.modelVersion ?? '—'}</code></article>
        <article><small>کاندید Fast Demo</small><b>{data?.learning.fastScalp?.selectedDemoCandidate?.algorithm ?? '—'}</b><StatusPill status={data?.learning.fastScalp?.selectedDemoCandidate?.status} /><code>{data?.learning.fastScalp?.selectedDemoCandidate?.modelVersion ?? '—'}</code></article>
        <article><small>آخرین سیاست RL</small><b>{data?.learning.latestRlPolicy?.algorithm ?? '—'}</b><StatusPill status={data?.learning.latestRlPolicy?.status} /><code>{data?.learning.latestRlPolicy?.policyVersion ?? '—'}</code></article>
        <article><small>Experience دمو</small><b>{number(data?.learning.demoExperience?.trainingReady, 0)} آماده آموزش</b><span>کل {number(data?.learning.demoExperience?.total, 0)} • در انتظار {number(data?.learning.demoExperience?.pending, 0)} • حذف‌شده {number(data?.learning.demoExperience?.excluded, 0)}</span><code>Offline replay + quality gate</code></article>
        <article><small>قابلیت اتکای Unified در MT5 Demo</small><b>{number(unifiedDemoReliability?.closedTrades, 0)} بسته‌شده • برد {percent(unifiedDemoReliability?.winRate)}</b><span>PF {number(unifiedDemoReliability?.profitFactor)} • PnL {number(unifiedDemoReliability?.totalPnl)} • افت پولی {number(unifiedDemoReliability?.maximumDrawdownMoney)}</span><code>{String(unifiedDemoReliability?.evidenceStatus ?? 'insufficient')} • شواهد Demo تضمین سود نیست</code></article>
      </div>
    </section>

    <div className="settings-two-column">
      <section className="card settings-history"><div className="settings-section-title"><h2>درخواست‌های اخیر</h2><button type="button" className="ghost-button" onClick={() => void refresh()} disabled={loading}>نوسازی</button></div>
        {data?.actions.length ? <div className="settings-list">{data.actions.map((action, index) => <article key={action.id ?? `${action.action}-${index}`}><div><b>{actionLabels[action.action ?? 'feedback_label']?.title ?? action.action}</b><StatusPill status={action.status} /></div><span>{timestamp(action.requestedAt)} {action.detail ? `• ${action.detail}` : ''}</span></article>)}</div> : <p className="empty">درخواستی ثبت نشده است.</p>}
      </section>
      <section className="card settings-history"><div className="settings-section-title"><h2>Audit تغییرات</h2><span>آخرین ۳۰ مورد</span></div>
        {data?.audit.length ? <div className="settings-list">{data.audit.map((item) => <article key={item.id}><div><b>{item.key}</b><span>rev {number(item.revision, 0)}</span></div><span>{settingAuditValue(item.previousValue)} ← {settingAuditValue(item.newValue)} • {timestamp(item.timestamp)}</span><small>{item.actor} / {item.channel}{item.riskIncreasing ? ' • افزایش‌دهنده ریسک' : ''}</small></article>)}</div> : <p className="empty">هنوز تغییر Runtime ثبت نشده است.</p>}
      </section>
    </div>

    {confirmation?.kind === 'setting' ? <div className="settings-modal-backdrop" role="presentation"><section className="settings-modal" role="dialog" aria-modal="true" aria-labelledby="setting-confirm-title">
      <p className="eyebrow">FINAL CONFIRMATION</p><h2 id="setting-confirm-title">تأیید تغییر {confirmation.preview.setting.labelFa}</h2>
      <div className="confirmation-values"><div><small>فعلی</small><b>{String(confirmation.preview.currentValue)}</b></div><span>←</span><div><small>پیشنهادی</small><b>{String(confirmation.preview.proposedValue)}</b></div></div>
      {confirmation.preview.riskIncreasing ? <div className="settings-notice warning">این تغییر ظرفیت ریسک یا فعالیت را افزایش می‌دهد. فقط پس از بررسی Snapshot تأیید کن.</div> : <div className="settings-notice ok">این تغییر افزایش‌دهنده ریسک تشخیص داده نشده است.</div>}
      <p>Revision مورد بررسی: {confirmation.preview.expectedRevision} • انقضا: {timestamp(confirmation.preview.expiresAt)}</p>
      <div className="modal-actions"><button type="button" className="danger-button" onClick={() => void confirmSetting()} disabled={working}>تأیید و اعمال</button><button type="button" className="ghost-button" onClick={() => void cancelSetting()} disabled={working}>لغو</button></div>
    </section></div> : null}

    {confirmation?.kind === 'action' ? <div className="settings-modal-backdrop" role="presentation"><section className="settings-modal" role="dialog" aria-modal="true" aria-labelledby="action-confirm-title">
      <p className="eyebrow">TRAIN NOW CONFIRMATION</p><h2 id="action-confirm-title">{actionLabels[confirmation.preview.action].title}</h2><p>{actionLabels[confirmation.preview.action].description}</p>
      <div className="settings-notice warning">این کار ممکن است CPU و RAM زیادی مصرف کند. Orchestrator آن را در صف کم‌حافظه اجرا می‌کند و quality gate همچنان فعال می‌ماند.</div>
      <p>اعتبار تأیید تا {timestamp(confirmation.preview.expiresAt)}</p>
      <div className="modal-actions"><button type="button" className="danger-button" onClick={() => void confirmAction()} disabled={working}>بله، در صف اجرا شود</button><button type="button" className="ghost-button" onClick={() => setConfirmation(null)} disabled={working}>لغو</button></div>
    </section></div> : null}
  </div>;
}

function settingAuditValue(value: unknown): string {
  if (typeof value === 'boolean') return value ? 'فعال' : 'غیرفعال';
  if (typeof value === 'number') return number(value, 5);
  return '—';
}
