import { DEFAULT_EMOTIONS, FALLBACK_MCP_CONFIG } from '../constants'
import type {
  AgentToolFormat,
  CreateJobPayload,
  EmotionSpec,
  JobStatusResponse,
  JobSummary,
  LayoutMode,
  PeakMoment,
  RenderResponse,
} from '../types'

const API_BASE = '/api/v1'

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const errData = await res.json()
      detail = errData?.detail || errData?.message || detail
    } catch {
      const text = await res.text().catch(() => '')
      if (text) detail = text
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export async function fetchHealth(): Promise<{ status: string; [key: string]: unknown }> {
  const res = await fetch(`${API_BASE}/health`)
  return parseJsonOrThrow(res)
}

export async function fetchDefaultEmotions(): Promise<EmotionSpec[]> {
  try {
    const res = await fetch(`${API_BASE}/emotions/default`)
    const data = await parseJsonOrThrow<EmotionSpec[] | { emotions: EmotionSpec[] }>(res)
    if (Array.isArray(data)) return data
    if (Array.isArray(data?.emotions)) return data.emotions
    return DEFAULT_EMOTIONS
  } catch {
    return DEFAULT_EMOTIONS
  }
}

export async function listJobs(): Promise<JobSummary[]> {
  const res = await fetch(`${API_BASE}/jobs`)
  const data = await parseJsonOrThrow<JobSummary[] | { jobs: JobSummary[] }>(res)
  if (Array.isArray(data)) return data
  if (Array.isArray(data?.jobs)) return data.jobs
  return []
}

export async function getJobStatus(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}`)
  return parseJsonOrThrow<JobStatusResponse>(res)
}

export async function createJobFromPath(
  payload: CreateJobPayload
): Promise<{ job_id: string; status: string }> {
  const res = await fetch(`${API_BASE}/jobs`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return parseJsonOrThrow(res)
}

export async function createJobFromUpload(
  file: File,
  options: Omit<CreateJobPayload, 'source_path'>
): Promise<{ job_id: string; status: string }> {
  const form = new FormData()
  form.append('file', file)
  form.append('backend', options.backend)
  form.append('sample_fps', String(options.sample_fps))
  if (options.start_sec != null && !Number.isNaN(options.start_sec)) {
    form.append('start_sec', String(options.start_sec))
  }
  if (options.end_sec != null && !Number.isNaN(options.end_sec)) {
    form.append('end_sec', String(options.end_sec))
  }
  if (options.model) form.append('model', options.model)
  if (options.api_base) form.append('api_base', options.api_base)
  if (options.api_key) form.append('api_key', options.api_key)
  form.append('enable_asr', String(Boolean(options.enable_asr)))

  const res = await fetch(`${API_BASE}/jobs/upload`, {
    method: 'POST',
    body: form,
  })
  return parseJsonOrThrow(res)
}

export function subscribeJobEvents(
  jobId: string,
  onEvent: (event: { status: string; progress: number; stage?: string; message?: string }) => void,
  onError?: (err: Event) => void
): () => void {
  const es = new EventSource(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/events`)
  es.onmessage = (ev) => {
    try {
      const parsed = JSON.parse(ev.data)
      onEvent(parsed)
      if (parsed.status === 'completed' || parsed.status === 'failed') {
        es.close()
      }
    } catch {
      // Ignore malformed heartbeat
    }
  }
  es.onerror = (err) => {
    onError?.(err)
  }
  return () => es.close()
}

export async function fetchJobPeaks(
  jobId: string,
  emotion?: string,
  topK = 8
): Promise<PeakMoment[]> {
  const params = new URLSearchParams()
  if (emotion) params.set('emotion', emotion)
  params.set('top_k', String(topK))
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/peaks?${params.toString()}`)
  const data = await parseJsonOrThrow<PeakMoment[] | { peaks: PeakMoment[] }>(res)
  if (Array.isArray(data)) return data
  if (Array.isArray(data?.peaks)) return data.peaks
  return []
}

export function getFrameThumbnailUrl(jobId: string, timeSec: number, annotated = true): string {
  const params = new URLSearchParams({
    time_sec: String(Number(timeSec.toFixed(2))),
    annotated: String(annotated),
  })
  return `${API_BASE}/jobs/${encodeURIComponent(jobId)}/frame?${params.toString()}`
}

export function getSourceVideoUrl(jobId: string): string {
  return `${API_BASE}/jobs/${encodeURIComponent(jobId)}/video`
}

export function getRenderedVideoUrl(jobId: string): string {
  return `${API_BASE}/jobs/${encodeURIComponent(jobId)}/rendered-video`
}

export async function renderVerticalVideo(
  jobId: string,
  options?: {
    layout_mode?: LayoutMode
    width?: number | null
    height?: number | null
    fps?: number
    include_audio?: boolean
  }
): Promise<RenderResponse> {
  const payload: Record<string, unknown> = {
    layout_mode: options?.layout_mode ?? 'auto',
    fps: options?.fps ?? 24,
    include_audio: options?.include_audio ?? true,
  }
  if (options?.width != null) payload.width = options.width
  if (options?.height != null) payload.height = options.height

  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/render`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return parseJsonOrThrow<RenderResponse>(res)
}

export async function fetchAgentTools(format: AgentToolFormat): Promise<unknown> {
  const res = await fetch(`${API_BASE}/agent/tools?format=${encodeURIComponent(format)}`)
  return parseJsonOrThrow<unknown>(res)
}

export async function callAgentTool(
  name: string,
  args: Record<string, unknown>
): Promise<unknown> {
  const res = await fetch(`${API_BASE}/agent/call`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, arguments: args }),
  })
  return parseJsonOrThrow<unknown>(res)
}

export async function fetchMcpConfig(): Promise<unknown> {
  try {
    const res = await fetch(`${API_BASE}/agent/mcp-config`)
    return await parseJsonOrThrow<unknown>(res)
  } catch {
    return FALLBACK_MCP_CONFIG
  }
}

export interface AgentClientInfo {
  id: string
  name: string
  config_path: string
  config_exists: boolean
  client_detected: boolean
  installed: boolean
  supports_skill: boolean
  skill_path: string | null
  skill_installed: boolean
  current_entry: Record<string, unknown> | null
  parse_error: string | null
}

export interface AgentClientsResponse {
  clients: AgentClientInfo[]
  active_command: { command: string; args: string[] }
}

export interface AgentInstallResponse {
  client: string
  name: string
  installed: boolean
  config_path: string
  backup_path: string | null
  skill_installed: boolean
  skill_path: string | null
}

export interface McpHttpStatus {
  running: boolean
  url: string | null
  host: string
  port: number | null
  transport: string
  error?: string
}

export interface QuickPromptResponse {
  prompt: string
  api_base_url: string
  mcp_http_url: string | null
}

export async function fetchAgentClients(): Promise<AgentClientsResponse> {
  const res = await fetch(`${API_BASE}/agent/clients`)
  return parseJsonOrThrow<AgentClientsResponse>(res)
}

export async function installAgentClient(
  client: string,
  installSkill: boolean
): Promise<AgentInstallResponse> {
  const res = await fetch(`${API_BASE}/agent/install`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ client, install_skill: installSkill }),
  })
  return parseJsonOrThrow<AgentInstallResponse>(res)
}

export async function uninstallAgentClient(client: string): Promise<{
  client: string
  name: string
  installed: boolean
  removed: boolean
  config_path: string
  backup_path: string | null
}> {
  const res = await fetch(`${API_BASE}/agent/uninstall`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ client }),
  })
  return parseJsonOrThrow(res)
}

export async function fetchMcpHttpStatus(): Promise<McpHttpStatus> {
  const res = await fetch(`${API_BASE}/agent/mcp-http/status`)
  return parseJsonOrThrow<McpHttpStatus>(res)
}

export async function startMcpHttp(port = 8001): Promise<McpHttpStatus> {
  const res = await fetch(`${API_BASE}/agent/mcp-http/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ port }),
  })
  return parseJsonOrThrow<McpHttpStatus>(res)
}

export async function stopMcpHttp(): Promise<McpHttpStatus> {
  const res = await fetch(`${API_BASE}/agent/mcp-http/stop`, {
    method: 'POST',
  })
  return parseJsonOrThrow<McpHttpStatus>(res)
}

export async function fetchQuickPrompt(): Promise<QuickPromptResponse> {
  const res = await fetch(`${API_BASE}/agent/quick-prompt`)
  return parseJsonOrThrow<QuickPromptResponse>(res)
}
