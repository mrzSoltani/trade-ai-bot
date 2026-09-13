import { LiveTradeViewer } from '../../components/live-trade-viewer';
import { getTradeViewerLive } from '../../lib/api';

export const dynamic = 'force-dynamic';

export default async function ViewerPage(): Promise<React.ReactElement> {
  return <LiveTradeViewer initial={await getTradeViewerLive()} />;
}
