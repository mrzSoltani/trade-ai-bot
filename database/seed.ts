import { MongoClient } from 'mongodb';
const uri = process.env.MONGO_URI ?? 'mongodb://localhost:27017';
const databaseName = process.env.MONGO_DB_NAME ?? 'forex_ai_trader';
async function seed(): Promise<void> {
  const client = new MongoClient(uri); await client.connect(); const db = client.db(databaseName);
  await db.collection('system_logs').updateOne({ service: 'seed', message: 'Initial safe research configuration created' }, { $setOnInsert: { level: 'info', service: 'seed', message: 'Initial safe research configuration created', context: { autoTradeEnabled: false, liveTradingSupported: false }, timestamp: new Date(), createdAt: new Date() } }, { upsert: true });
  await client.close(); console.log('Safe seed completed. No market, order, or trade data was created.');
}
seed().catch((error: unknown) => { console.error(error); process.exitCode = 1; });

