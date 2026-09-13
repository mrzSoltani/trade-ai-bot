import type { Metadata } from 'next';
import './styles.css';
export const metadata: Metadata = { title: 'Forex AI Trader', description: 'داشبورد پایش مدل‌ها و معاملات' };
export default function Layout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="fa" dir="rtl"><body>{children}</body></html>;
}
