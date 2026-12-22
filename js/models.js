// Promise wrapper around the model worker.
let worker;
let next = 0;
let onLoading = () => {};
const pending = new Map();

function start() {
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = ({ data }) => {
    if (data.loading) return onLoading(data.loading);
    const job = pending.get(data.id);
    if (!job) return;
    if (data.of) return job.onProgress?.(data.done, data.of);
    pending.delete(data.id);
    if (data.error) job.reject(new Error(data.error)); else job.resolve(data.result);
  };
  worker.onerror = () => {
    for (const job of pending.values()) job.reject(new Error('The ranking models could not start. Check your connection and try again.'));
    pending.clear();
    worker = undefined;
  };
}

function call(task, args, onProgress) {
  if (!worker) start();
  const id = ++next;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, task, args });
  });
}

/** Drop queued work, for when the reader stops a run midway. */
export function stopModels() {
  if (!pending.size) return;
  worker?.terminate();
  worker = undefined;
  for (const job of pending.values()) job.reject(new DOMException('Stopped', 'AbortError'));
  pending.clear();
}

export const loadModels = (progress) => { onLoading = progress; return call('load'); };
export const embed = (texts, onProgress) => call('embed', { texts }, onProgress);
export const rerank = (pairs, onProgress) => (pairs.length ? call('rerank', { pairs }, onProgress) : Promise.resolve([]));
