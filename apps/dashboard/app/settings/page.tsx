import { Navigation } from '../../components/navigation';
import { SettingsControlCenter } from '../../components/settings-control-center';

export const dynamic = 'force-dynamic';

export default function SettingsPage(): React.ReactElement {
  return <main className="shell">
    <Navigation />
    <section className="page-head settings-page-head">
      <p className="eyebrow">RUNTIME SETTINGS & LEARNING CONTROL</p>
      <h1>مرکز تنظیمات و کنترل یادگیری</h1>
      <p className="muted">مقادیر مؤثر، مصرف ریسک، وضعیت مدل‌ها و تاریخچه تغییرات در یک صفحه؛ هیچ Credential یا Secret در مرورگر نمایش داده نمی‌شود.</p>
    </section>
    <SettingsControlCenter />
  </main>;
}
