type AnyRecord = Record<string, unknown>;

export type PageResult = {
  value: AnyRecord;
  page: number;
  pages: number;
  total: number;
};

export function paginatePayload(
  value: unknown,
  collectionKey: string,
  requestedPage: number,
  pageSize: number
): PageResult {
  const record = value && typeof value === 'object' ? value as AnyRecord : {};
  const items = Array.isArray(record[collectionKey]) ? record[collectionKey] as unknown[] : [];
  const safeSize = Math.max(1, Math.min(20, Math.trunc(pageSize) || 1));
  const pages = Math.max(1, Math.ceil(items.length / safeSize));
  const page = Math.max(0, Math.min(pages - 1, Math.trunc(requestedPage) || 0));
  return {
    value: { ...record, [collectionKey]: items.slice(page * safeSize, (page + 1) * safeSize) },
    page,
    pages,
    total: items.length
  };
}
