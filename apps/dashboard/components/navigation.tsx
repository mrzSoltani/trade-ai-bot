import Link from 'next/link';

const pages = [
  ['overview', 'نمای کلی'],
  ['agents', 'اتاق کنترل زنده'],
  ['models', 'مدل‌های پژوهشی'],
  ['training-runs', 'آموزش و آزمون'],
  ['rl-lab', 'RL پژوهشی'],
  ['signals', 'سیگنال‌ها'],
  ['risk-monitor', 'ریسک'],
  ['positions', 'معاملات'],
  ['news-feed', 'اخبار'],
  ['economic-events', 'رویدادها'],
  ['market-data', 'داده بازار'],
  ['settings', 'تنظیمات و کنترل']
] as const;

export function Navigation(): React.ReactElement {
  return (
    <header className="topbar">
      <Link className="brand" href="/">Forex AI Trader</Link>
      <nav className="nav">
        {pages.map(([slug, label]) => (
          <Link href={slug === 'overview' ? '/' : `/${slug}`} key={slug}>{label}</Link>
        ))}
      </nav>
    </header>
  );
}

export const sectionLabels: Record<string, string> = Object.fromEntries(pages);
