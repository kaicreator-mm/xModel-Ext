/**
 * R6 07C resource monitoring controller helpers.
 *
 * Pure reducer + epoch-guarded, abortable poller (L2: route/project switch runs
 * dispose and cancels subscriptions; offline/errors preserve the last synced
 * snapshot and last-synced timestamp, never fabricate freshness).
 */

import {isOfflineFetchError} from "./resourceClient.ts";

export interface FetchViewState<T> {
  data: T | null;
  loading: boolean;
  error: string | null;
  lastSyncedAt: number | null;
  online: boolean;
  epoch: number;
  generation: number;
}

export function initialFetchState<T>(epoch = 0): FetchViewState<T> {
  return {data: null, loading: false, error: null, lastSyncedAt: null, online: true, epoch, generation: 0};
}

/**
 * View-level offline classification for the mounted panels. The poller stores
 * `online` (a 4xx/5xx-free response or a 4xx proves the server is reachable); the
 * views take `offline`. Only `online === false` (network failure) is offline.
 */
export function offlineFromFetchState(state: {online: boolean}): boolean {
  return state.online === false;
}

export type FetchAction<T> =
  | {type: "reset"; epoch: number}
  | {type: "start"; epoch: number}
  | {type: "ok"; epoch: number; data: T; at: number}
  | {type: "fail"; epoch: number; message: string; offline?: boolean};

export function reduceFetchState<T>(state: FetchViewState<T>, action: FetchAction<T>): FetchViewState<T> {
  switch (action.type) {
    case "reset":
      return initialFetchState<T>(action.epoch);
    case "start":
      if (action.epoch !== state.epoch) return state;
      return {...state, loading: true};
    case "ok":
      if (action.epoch !== state.epoch) return state; // late response from old project/job ignored
      return {...state, data: action.data, loading: false, error: null, lastSyncedAt: action.at, online: true, generation: state.generation + 1};
    case "fail":
      if (action.epoch !== state.epoch) return state;
      return {
        ...state,
        loading: false,
        error: action.message,
        // offline=true -> offline; offline=false (e.g. HTTP 4xx response received,
        // proving server reachable) -> online=true (even recovering from prior offline).
        online: action.offline === undefined ? state.online : !action.offline,
        // data and lastSyncedAt intentionally preserved.
      };
    default:
      return state;
  }
}

export interface FetchFreshnessView {
  hasData: boolean;
  stale: boolean;
  ageSeconds: number | null;
  label: string;
  color: string;
}

export function describeFetchFreshness<T>(state: FetchViewState<T>, nowSeconds: number, staleAfterSeconds = 30): FetchFreshnessView {
  if (!state.data || state.lastSyncedAt === null) {
    return {hasData: false, stale: true, ageSeconds: null, label: "尚无已同步数据", color: "default"};
  }
  const age = nowSeconds - state.lastSyncedAt;
  if (!state.online) {
    return {
      hasData: true, stale: true, ageSeconds: age,
      label: `离线（连接中断）：显示最后已同步数据（距今 ${Math.max(0, age).toFixed(0)} 秒）`, color: "orange",
    };
  }
  if (state.error) {
    return {
      hasData: true, stale: true, ageSeconds: age,
      label: `请求未通过（HTTP 4xx / 服务拒绝，非离线）：显示最后已同步数据（距今 ${Math.max(0, age).toFixed(0)} 秒）`, color: "orange",
    };
  }
  if (age > staleAfterSeconds || age < -5) {
    return {hasData: true, stale: true, ageSeconds: age, label: `数据超过 ${staleAfterSeconds}s 未刷新（age=${age.toFixed(1)}s）`, color: "orange"};
  }
  return {hasData: true, stale: false, ageSeconds: age, label: `实时同步正常（${Math.max(0, age).toFixed(0)}s 前同步）`, color: "green"};
}

export interface PollerOptions<T> {
  fetcher: (signal: AbortSignal) => Promise<T>;
  onState: (state: FetchViewState<T>) => void;
  intervalMs?: number;
  clock?: () => number; // epoch seconds
  formatError?: (e: unknown) => string;
  isOffline?: (e: unknown) => boolean;
  autoStart?: boolean;
}

export class ResourcePoller<T> {
  private state: FetchViewState<T>;
  private epoch = 1;
  private generation = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private ctl: AbortController | null = null;
  private disposed = false;
  private readonly opts: PollerOptions<T>;

  constructor(opts: PollerOptions<T>) {
    this.opts = opts;
    this.state = initialFetchState<T>(this.epoch);
  }

  getState(): FetchViewState<T> {
    return this.state;
  }

  private emit(): void {
    if (!this.disposed) this.opts.onState(this.state);
  }

  private dispatch(action: FetchAction<T>): void {
    this.state = reduceFetchState(this.state, action);
    this.emit();
  }

  private started = false;

  async refreshNow(): Promise<void> {
    if (this.disposed) return;
    this.generation += 1;
    const gen = this.generation;
    if (this.ctl) this.ctl.abort();
    const ctl = new AbortController();
    this.ctl = ctl;
    this.dispatch({type: "start", epoch: this.epoch});
    try {
      const data = await this.opts.fetcher(ctl.signal);
      if (this.disposed || gen !== this.generation || ctl.signal.aborted) return;
      const at = this.opts.clock ? this.opts.clock() : Date.now() / 1000;
      this.dispatch({type: "ok", epoch: this.epoch, data, at});
    } catch (e) {
      if (this.disposed || gen !== this.generation) return;
      if (ctl.signal.aborted) return;
      const msg = this.opts.formatError ? this.opts.formatError(e) : (e instanceof Error ? e.message : String(e));
      const offline = this.opts.isOffline ? this.opts.isOffline(e) : isOfflineFetchError(e);
      this.dispatch({type: "fail", epoch: this.epoch, message: msg, offline});
    }
  }

  private scheduleNext(gen: number): void {
    if (this.disposed || !this.started || gen !== this.generation || this.timer !== null) return;
    const iv = Math.max(250, this.opts.intervalMs ?? 5000);
    this.timer = setTimeout(() => {
      this.timer = null;
      if (this.disposed || !this.started || gen !== this.generation) return;
      void this.refreshNow().finally(() => {
        if (!this.disposed && this.started) this.scheduleNext(this.generation);
      });
    }, iv);
  }

  start(): void {
    if (this.disposed || this.started) return;
    this.started = true;
    const gen = this.generation;
    void this.refreshNow().finally(() => this.scheduleNext(gen));
  }

  restart(): void {
    this.stopTimers();
    this.epoch += 1;
    this.dispatch({type: "reset", epoch: this.epoch});
    this.start();
  }

  private stopTimers(): void {
    this.started = false;
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    if (this.ctl) {
      this.ctl.abort();
      this.ctl = null;
    }
    this.generation += 1;
  }

  dispose(): void {
    this.disposed = true;
    this.epoch += 1;
    this.generation += 1;
    this.stopTimers();
  }
}
