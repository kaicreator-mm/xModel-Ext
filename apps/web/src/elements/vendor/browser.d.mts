export type DeMessage = {id: string; role: "user" | "assistant" | "system"; text: string};
export type DeTask = {id: string; label: string; status: "pending" | "running" | "done" | "failed"; dependsOn: string[]};
export type DeRow = {id: string; [key: string]: string | boolean | number};
export type DeHandle<T> = {update(value: T): boolean | void; destroy(): void};
export function mountChat(host: HTMLElement, options: {title?: string; messages?: DeMessage[]; onSend?: (text: string, context: {signal: AbortSignal}) => Promise<DeMessage[]>}): DeHandle<DeMessage[]>;
export function mountList(host: HTMLElement, options: {title?: string; columns: string[]; rows: DeRow[]; size?: number; labels?: Record<string, string>; onOpen?: (id: string) => void}): DeHandle<DeRow[]>;
export function mountDag(host: HTMLElement, options: {title?: string; tasks: DeTask[]; onSelect?: (id: string) => void}): DeHandle<DeTask[]>;
