export type BackendType = 'local' | 'openai_compat' | 'anthropic' | 'gemini'

export type LayoutMode =
  | 'auto'
  | 'landscape_bottom'
  | 'portrait_side'
  | 'portrait_bottom'
  | 'vertical_3panel'

export type ResolvedLayoutMode = Exclude<LayoutMode, 'auto'>

export type InspectorTab = 'analyze' | 'peaks' | 'agent'

export type AgentToolFormat = 'openai' | 'anthropic' | 'gemini' | 'openapi'

export interface EmotionSpec {
  name: string
  color: string
  description?: string
}

export interface FaceBox {
  x: number
  y: number
  w: number
  h: number
  cx: number
  cy: number
  radius: number
  confidence: number
}

export interface TopEmotionItem {
  name: string
  color: string
  score: number
}

export interface EmotionFrame {
  time_sec: number
  frame_index: number
  face: FaceBox | null
  emotions: Record<string, number>
  dominant_emotion: string
  dominant_score: number
  top4: TopEmotionItem[]
  note?: string
}

export interface TranscriptSegment {
  start: number
  end: number
  text: string
}

export interface AnalysisSummary {
  dominant_emotion?: string
  average_emotions?: Record<string, number>
  peak_moments?: PeakMoment[]
  total_frames?: number
  detected_faces?: number
  [key: string]: unknown
}

export interface AnalysisResult {
  job_id: string
  source_path: string
  duration_sec: number
  fps: number
  width: number
  height: number
  backend: string
  emotions: EmotionSpec[]
  frames: EmotionFrame[]
  transcript: TranscriptSegment[]
  summary: AnalysisSummary
  created_at: string
}

export interface JobSummary {
  job_id: string
  status: string
  progress: number
  stage?: string
  message?: string
  created_at?: string
  source_path?: string
  output_video_path?: string | null
  backend?: string
  duration_sec?: number
}

export interface JobStatusResponse extends JobSummary {
  result?: AnalysisResult | null
  error?: string | null
}

export interface PeakMoment {
  time_sec: number
  frame_index?: number
  emotion?: string
  dominant_emotion?: string
  score: number
  note?: string
  face?: FaceBox | null
  top4?: TopEmotionItem[]
}

export interface RenderResponse {
  output_path: string
  download_url: string
}

export interface CreateJobPayload {
  source_path: string
  backend: BackendType
  sample_fps: number
  start_sec?: number | null
  end_sec?: number | null
  model?: string | null
  api_base?: string | null
  api_key?: string | null
  enable_asr?: boolean
}
