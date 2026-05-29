/**
 * Typed client for the mlx-porting-lab Studio API.
 *
 * Notes that matter:
 *  - Collection routes use TRAILING SLASHES so FastAPI does not 307-redirect.
 *  - On a non-2xx response we throw with the raw body text so callers can surface it.
 *  - The PortManifest type mirrors the backend pydantic schema exactly.
 */

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/* ----------------------------- Types ----------------------------- */

export type AdapterEffort =
  | 'very_low'
  | 'reference_only'
  | 'high'
  | 'not_implemented';

export interface AdapterInfo {
  name: string;
  display_name: string;
  description: string;
  effort: AdapterEffort;
  recommended_for: string;
}

export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed';

export interface Job {
  id: string;
  status: JobStatus;
  created_at: string;
  manifest_model_id?: string;
  adapter?: string;
  finished_at?: string;
  output_dir?: string;
  report_path?: string;
  logs?: string[];
}

export interface Template {
  name: string;
  adapter: string;
  file: string;
}

export interface SourceConfig {
  hf_repo?: string | null;
  local?: boolean;
  config_file?: string;
  weights_file?: string;
  tokenizer_file?: string | null;
  mimi_file?: string | null;
  voices_file?: string | null;
}

export interface TargetConfig {
  output_dir: string;
  dtype: string;
  quantization?: string | null;
}

export interface ToleranceConfig {
  max_abs_error: number;
  cosine_similarity: number;
}

export interface ParityConfig {
  enabled: boolean;
  tolerance: ToleranceConfig;
}

export interface SmokeConfig {
  enabled: boolean;
  optional: boolean;
}

export interface ValidationConfig {
  strict_load: boolean;
  parity: ParityConfig;
  smoke: SmokeConfig;
}

export interface PortManifest {
  model_id: string;
  adapter: string;
  source: SourceConfig;
  target: TargetConfig;
  validation: ValidationConfig;
}

export type Command =
  | 'convert-and-validate'
  | 'convert'
  | 'validate'
  | 'inspect';

export interface HealthResponse {
  status: string;
  service: string;
}

export interface ValidateResponse {
  valid: boolean;
  model_id?: string;
  adapter?: string;
  error?: string;
}

export interface CreateJobResponse {
  job_id: string;
  status: string;
}

export interface JobLogsResponse {
  job_id: string;
  logs: string[];
}

export interface GenerationRequest {
  model_path: string;
  prompt: string;
  width: number;
  height: number;
  num_steps: number;
}

export interface GenerationResponse {
  job_id?: string;
  status: string;
  message: string;
  prompt?: string;
  implemented?: boolean;
}

/* --------------------------- Internals --------------------------- */

async function request<T>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    throw new Error(await res.text());
  }
  return res.json() as Promise<T>;
}

/* ---------------------------- Functions -------------------------- */

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>('/api/health', { signal });
}

export function getAdapters(): Promise<AdapterInfo[]> {
  return request<AdapterInfo[]>('/api/adapters/');
}

export function getTemplates(): Promise<Template[]> {
  return request<Template[]>('/api/manifests/templates');
}

export function validateManifest(
  content: PortManifest
): Promise<ValidateResponse> {
  return request<ValidateResponse>('/api/manifests/validate', {
    method: 'POST',
    body: JSON.stringify({ content }),
  });
}

export function createJob(body: {
  manifest: PortManifest;
  command: Command;
}): Promise<CreateJobResponse> {
  return request<CreateJobResponse>('/api/jobs/', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export function listJobs(): Promise<Job[]> {
  return request<Job[]>('/api/jobs/');
}

export function getJob(id: string): Promise<Job> {
  return request<Job>(`/api/jobs/${id}`);
}

export function getJobLogs(id: string): Promise<JobLogsResponse> {
  return request<JobLogsResponse>(`/api/jobs/${id}/logs`);
}

export function generateHiDream(
  req: GenerationRequest
): Promise<GenerationResponse> {
  return request<GenerationResponse>('/api/generation/hidream', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

/* --------------------------- WebSocket --------------------------- */

export interface JobLogHandlers {
  onLine: (line: string) => void;
  onOpen?: () => void;
  onClose?: () => void;
  onError?: (err: Event) => void;
}

export function connectToJobLogs(
  jobId: string,
  { onLine, onOpen, onClose, onError }: JobLogHandlers
): WebSocket {
  const wsBase = API_BASE.startsWith('https')
    ? API_BASE.replace(/^https/, 'wss')
    : API_BASE.replace(/^http/, 'ws');
  const ws = new WebSocket(`${wsBase}/api/jobs/ws/${jobId}`);

  let keepAlive: ReturnType<typeof setInterval> | null = null;

  ws.onopen = () => {
    keepAlive = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send('ping');
      }
    }, 15000);
    onOpen?.();
  };

  ws.onmessage = (event) => {
    onLine(typeof event.data === 'string' ? event.data : String(event.data));
  };

  ws.onerror = (err) => {
    onError?.(err);
  };

  ws.onclose = () => {
    if (keepAlive) {
      clearInterval(keepAlive);
      keepAlive = null;
    }
    onClose?.();
  };

  return ws;
}
