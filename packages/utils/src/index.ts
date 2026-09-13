import { createHash, randomUUID } from 'node:crypto';
export { loadProjectEnvironment } from './env';
export const contentHash = (text: string): string => createHash('sha256').update(text.trim().toLowerCase()).digest('hex');
export const createId = (prefix: string): string => `${prefix}_${randomUUID()}`;
