import { Queue, Worker, type JobsOptions } from 'bullmq';
import { collectNews } from './news-collector';
const connection = { host: process.env.REDIS_HOST ?? 'localhost', port: Number(process.env.REDIS_PORT ?? 6379) };
export const queueNames = ['market-data-sync', 'news-collect', 'ai-news-analysis', 'feature-calculate', 'signal-generate', 'risk-check', 'telegram-alert', 'model-training', 'backtest-run', 'rl-train'] as const;
export type QueueName = typeof queueNames[number];
const safeOptions: JobsOptions = { attempts: 3, backoff: { type: 'exponential', delay: 1000 }, removeOnComplete: 500, removeOnFail: 1000 };
export const queues = Object.fromEntries(queueNames.map((name) => [name, new Queue(name, { connection, defaultJobOptions: safeOptions })])) as Record<QueueName, Queue>;
export function startWorker(name: QueueName): Worker {
  const worker = new Worker(name, async (job) => {
    console.info(JSON.stringify({ service: 'worker', event: 'job_started', queue: name, jobId: job.id }));
    if (name === 'news-collect') return { processed: true, collectors: await collectNews() };
    return { processed: true, processor: 'skeleton' };
  }, { connection });
  worker.on('completed', (job) => console.info(JSON.stringify({ service: 'worker', event: 'job_completed', queue: name, jobId: job.id })));
  worker.on('failed', (job, error) => console.error(JSON.stringify({ service: 'worker', event: 'job_failed', queue: name, jobId: job?.id, error: error.message })));
  return worker;
}
