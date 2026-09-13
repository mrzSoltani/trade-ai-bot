export interface ApiEnvelope<T> { success: boolean; data: T | null; error: string | null; }

export class ApiClient {
  constructor(private readonly baseUrl: string, private readonly internalSecret: string | undefined) {}
  private url(path: string): string { return `${this.baseUrl.replace(/\/$/, '')}/v1${path}`; }
  private async request<T>(method: 'GET' | 'POST', path: string, internal = false, payload?: unknown): Promise<T> {
    const headers: Record<string, string> = { accept: 'application/json' };
    if (internal) {
      if (!this.internalSecret) throw new Error('API_INTERNAL_SECRET_MISSING');
      headers['x-internal-secret'] = this.internalSecret;
    }
    if (payload !== undefined) headers['content-type'] = 'application/json';
    const response = await fetch(this.url(path), {
      method,
      headers,
      body: payload === undefined ? undefined : JSON.stringify(payload),
      signal: AbortSignal.timeout(12_000)
    });
    const body = await response.json().catch(() => null) as ApiEnvelope<T> | null;
    if (!response.ok || !body?.success || body.data === null) throw new Error(body?.error ?? `API_${response.status}`);
    return body.data;
  }
  get<T>(path: string): Promise<T> { return this.request<T>('GET', path); }
  getInternal<T>(path: string): Promise<T> { return this.request<T>('GET', path, true); }
  postInternal<T>(path: string, payload?: unknown): Promise<T> { return this.request<T>('POST', path, true, payload); }
}
