import { token } from './auth';
import type { Uploaded } from './types';

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

/** A gateway answered instead of the API: the app is switched off (or restarting). */
export const isOffline = (error: unknown) =>
  error instanceof ApiError && [502, 503, 504].includes(error.status);

export async function api<T = void>(method: string, path: string, body?: unknown): Promise<T> {
  let answer: Response;
  try {
    answer = await fetch(`/api${path}`, {
      method,
      headers: {
        Authorization: `Bearer ${await token()}`,
        ...(body === undefined ? {} : { 'Content-Type': 'application/json' }),
      },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    });
  } catch {
    throw new ApiError('No connection to the server. Check your network and try again.', 0);
  }
  const text = await answer.text();
  let data: unknown;
  try {
    data = text ? JSON.parse(text) : undefined;
  } catch {
    data = undefined;
  }
  if (!answer.ok) {
    const detail = (data as { detail?: unknown } | undefined)?.detail;
    const fallback =
      answer.status === 404
        ? 'This page does not exist, or you have no access to it.'
        : 'The server has a problem. Try again in a minute.';
    throw new ApiError(typeof detail === 'string' && detail !== 'not found' ? detail : fallback, answer.status);
  }
  return data as T;
}

/** Straight to S3 with a link that lasts five minutes; the API never sees the file. */
export async function upload(
  base: string,
  file: File,
  purpose: 'story' | 'knowledge',
  replaces?: string,
): Promise<Uploaded> {
  const made = await api<{
    id: string;
    max_bytes: number;
    post: { url: string; fields: Record<string, string> };
  }>('POST', `${base}/uploads`, { purpose, name: file.name, replaces: replaces ?? null });
  if (file.size > made.max_bytes)
    throw new ApiError(`${file.name} is larger than ${made.max_bytes / 1_000_000} MB.`, 422);
  const form = new FormData();
  for (const [key, value] of Object.entries(made.post.fields)) form.append(key, value);
  form.append('file', file);
  const sent = await fetch(made.post.url, { method: 'POST', body: form }).catch(() => null);
  if (!sent?.ok) throw new ApiError(`${file.name} could not be uploaded. Try again.`, 0);
  await api('POST', `${base}/uploads/${made.id}/done`, { replaces: replaces ?? null });
  return { id: made.id, name: file.name };
}

/** Server-sent events over fetch: EventSource can't send the sign-in token. */
export async function follow(
  path: string,
  onEvent: (kind: string, data: unknown) => void,
  signal: AbortSignal,
): Promise<void> {
  const answer = await fetch(`/api${path}`, {
    headers: { Authorization: `Bearer ${await token()}` },
    signal,
  });
  if (!answer.ok || !answer.body) throw new ApiError('lost', answer.status);
  const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    rest += value;
    const blocks = rest.split('\n\n');
    rest = blocks.pop() ?? '';
    for (const block of blocks) {
      const lines = block.split('\n');
      const kind = lines.find((l) => l.startsWith('event: '))?.slice(7);
      const data = lines.find((l) => l.startsWith('data: '))?.slice(6);
      if (kind && data) onEvent(kind, JSON.parse(data));
    }
  }
}
