import React, { useRef, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Download,
  FileVideo,
  Film,
  FolderOpen,
  Loader2,
  Play,
  Sparkles,
  UploadCloud,
} from 'lucide-react'
import {
  BACKEND_OPTIONS,
  DEFAULT_DEMO_SOURCE_PATH,
  LAYOUT_OPTIONS,
} from '../constants'
import type { BackendType, CreateJobPayload, LayoutMode } from '../types'

interface AnalyzeExportTabProps {
  activeJobId: string
  isDemoMode: boolean
  jobStatus: string
  jobProgress: number
  jobStage: string
  jobMessage: string
  jobError: string | null
  isSubmitting: boolean
  layoutMode: LayoutMode
  onLayoutModeChange: (mode: LayoutMode) => void
  onSubmitPathJob: (payload: CreateJobPayload) => void
  onSubmitUploadJob: (file: File, options: Omit<CreateJobPayload, 'source_path'>) => void
  isRendering: boolean
  renderedVideoUrl: string | null
  onRenderVideo: (options: { layout_mode: LayoutMode; fps: number; include_audio: boolean }) => void
  onPreviewRendered: () => void
}

export const AnalyzeExportTab: React.FC<AnalyzeExportTabProps> = ({
  activeJobId,
  isDemoMode,
  jobStatus,
  jobProgress,
  jobStage,
  jobMessage,
  jobError,
  isSubmitting,
  layoutMode,
  onLayoutModeChange,
  onSubmitPathJob,
  onSubmitUploadJob,
  isRendering,
  renderedVideoUrl,
  onRenderVideo,
  onPreviewRendered,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const [inputMode, setInputMode] = useState<'upload' | 'path'>('path')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const [sourcePath, setSourcePath] = useState(DEFAULT_DEMO_SOURCE_PATH)

  const [backend, setBackend] = useState<BackendType>('local')
  const [model, setModel] = useState('')
  const [apiBase, setApiBase] = useState('')
  const [apiKey, setApiKey] = useState('')
  const [sampleFps, setSampleFps] = useState<string>('2')
  const [startSec, setStartSec] = useState<string>('0')
  const [endSec, setEndSec] = useState<string>('12')
  const [enableAsr, setEnableAsr] = useState<boolean>(false)

  const [renderFps, setRenderFps] = useState<number>(24)
  const [includeAudio, setIncludeAudio] = useState<boolean>(true)

  const handleBackendChange = (next: BackendType) => {
    setBackend(next)
    if (next === 'openai_compat' && !model) {
      setModel('qwen2.5-vl-7b-instruct')
    } else if (next === 'anthropic' && !model) {
      setModel('claude-3-7-sonnet-latest')
    } else if (next === 'gemini' && !model) {
      setModel('gemini-2.5-flash')
    }
  }

  const buildOptions = (): Omit<CreateJobPayload, 'source_path'> => ({
    backend,
    sample_fps: Math.max(0.2, Math.min(15, Number(sampleFps) || 2)),
    start_sec: startSec.trim() !== '' ? Number(startSec) : null,
    end_sec: endSec.trim() !== '' ? Number(endSec) : null,
    model: backend === 'local' ? null : model.trim() || null,
    api_base: backend === 'openai_compat' ? apiBase.trim() || null : null,
    api_key: backend === 'local' ? null : apiKey.trim() || null,
    enable_asr: enableAsr,
  })

  const handleStartAnalysis = (e: React.FormEvent) => {
    e.preventDefault()
    const opts = buildOptions()
    if (inputMode === 'upload') {
      if (!selectedFile) return
      onSubmitUploadJob(selectedFile, opts)
    } else {
      if (!sourcePath.trim()) return
      onSubmitPathJob({
        source_path: sourcePath.trim(),
        ...opts,
      })
    }
  }

  const isRunning = jobStatus === 'pending' || jobStatus === 'running' || jobStatus === 'processing'
  const pct = Math.max(0, Math.min(100, Math.round((jobProgress || 0) * 100)))
  const canRender = !isDemoMode && Boolean(activeJobId) && jobStatus === 'completed'

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Video Input Form */}
      <form
        onSubmit={handleStartAnalysis}
        style={{ display: 'flex', flexDirection: 'column', gap: 12 }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <span style={{ fontSize: 13, fontWeight: 600, color: '#F1F3F5' }}>
            1. 视频源输入
          </span>
          <div className="segmented">
            <button
              type="button"
              className={`segmented-item ${inputMode === 'path' ? 'active' : ''}`}
              onClick={() => setInputMode('path')}
            >
              <FolderOpen size={12} />
              <span>本地路径</span>
            </button>
            <button
              type="button"
              className={`segmented-item ${inputMode === 'upload' ? 'active' : ''}`}
              onClick={() => setInputMode('upload')}
            >
              <UploadCloud size={12} />
              <span>拖拽上传</span>
            </button>
          </div>
        </div>

        {inputMode === 'upload' ? (
          <div
            onDragOver={(e) => {
              e.preventDefault()
              setIsDragging(true)
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault()
              setIsDragging(false)
              const f = e.dataTransfer.files?.[0]
              if (f) setSelectedFile(f)
            }}
            onClick={() => fileInputRef.current?.click()}
            style={{
              border: `1.5px dashed ${isDragging ? '#E8C55A' : 'rgba(255,255,255,0.18)'}`,
              background: isDragging ? 'rgba(232,197,90,0.08)' : '#101217',
              borderRadius: 11,
              padding: '18px 14px',
              textAlign: 'center',
              cursor: 'pointer',
              transition: 'all 0.15s ease',
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="video/*,.mp4,.mov,.mkv,.webm"
              style={{ display: 'none' }}
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) setSelectedFile(f)
              }}
            />
            <UploadCloud size={24} color="#E8C55A" style={{ marginBottom: 6 }} />
            {selectedFile ? (
              <div style={{ fontSize: 12.5, color: '#F1F3F5', fontWeight: 500 }}>
                <FileVideo size={13} style={{ verticalAlign: -2, marginRight: 5 }} />
                {selectedFile.name} ({(selectedFile.size / 1024 / 1024).toFixed(1)} MB)
              </div>
            ) : (
              <div style={{ fontSize: 12, color: '#9aa3b2' }}>
                将 MP4 / MOV / MKV 视频拖拽至此处，或点击选择文件
              </div>
            )}
          </div>
        ) : (
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
              <label className="field-label" style={{ marginBottom: 0 }}>
                本地视频文件绝对路径
              </label>
              <button
                type="button"
                style={{
                  background: 'none',
                  border: 'none',
                  color: '#E8C55A',
                  fontSize: 11,
                  cursor: 'pointer',
                  padding: 0,
                }}
                onClick={() => setSourcePath(DEFAULT_DEMO_SOURCE_PATH)}
              >
                填入测试样本路径
              </button>
            </div>
            <input
              type="text"
              className="input-field"
              value={sourcePath}
              onChange={(e) => setSourcePath(e.target.value)}
              placeholder="C:\path\to\video.mp4"
            />
          </div>
        )}

        {/* Backend & VLM Config */}
        <div>
          <label className="field-label">2. 推理引擎 (Backend)</label>
          <select
            className="select-field"
            value={backend}
            onChange={(e) => handleBackendChange(e.target.value as BackendType)}
          >
            {BACKEND_OPTIONS.map((b) => (
              <option key={b.value} value={b.value}>
                {b.label}
              </option>
            ))}
          </select>
          <div style={{ fontSize: 11, color: '#6c7585', marginTop: 4 }}>
            {BACKEND_OPTIONS.find((b) => b.value === backend)?.hint}
          </div>
        </div>

        {backend !== 'local' && (
          <div
            style={{
              background: '#101217',
              border: '1px solid rgba(255,255,255,0.08)',
              borderRadius: 10,
              padding: 10,
              display: 'flex',
              flexDirection: 'column',
              gap: 9,
            }}
          >
            <div>
              <label className="field-label">模型名称 (Model)</label>
              <input
                type="text"
                className="input-field"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder="gpt-4o / qwen2.5-vl-7b-instruct / claude-3-7-sonnet"
              />
            </div>
            {backend === 'openai_compat' && (
              <div>
                <label className="field-label">API Base URL (可选)</label>
                <input
                  type="text"
                  className="input-field"
                  value={apiBase}
                  onChange={(e) => setApiBase(e.target.value)}
                  placeholder="https://dashscope.aliyuncs.com/compatible-mode/v1"
                />
              </div>
            )}
            <div>
              <label className="field-label">API Key</label>
              <input
                type="password"
                className="input-field"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="sk-..."
              />
            </div>
          </div>
        )}

        {/* Sampling & Trim Controls */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 8 }}>
          <div>
            <label className="field-label">采样 FPS</label>
            <input
              type="number"
              className="input-field"
              step="0.5"
              min="0.5"
              max="10"
              value={sampleFps}
              onChange={(e) => setSampleFps(e.target.value)}
            />
          </div>
          <div>
            <label className="field-label">起始秒 (s)</label>
            <input
              type="number"
              className="input-field"
              min="0"
              step="0.5"
              value={startSec}
              onChange={(e) => setStartSec(e.target.value)}
              placeholder="0"
            />
          </div>
          <div>
            <label className="field-label">结束秒 (s)</label>
            <input
              type="number"
              className="input-field"
              min="0"
              step="0.5"
              value={endSec}
              onChange={(e) => setEndSec(e.target.value)}
              placeholder="全片留空"
            />
          </div>
        </div>

        <label
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            fontSize: 12,
            color: '#9aa3b2',
            cursor: 'pointer',
          }}
        >
          <input
            type="checkbox"
            checked={enableAsr}
            onChange={(e) => setEnableAsr(e.target.checked)}
            style={{ accentColor: '#E8C55A' }}
          />
          <span>启用语音转录 (ASR) 辅助多模态情绪判断</span>
        </label>

        <button
          type="submit"
          className="btn btn-gold"
          disabled={
            isSubmitting ||
            isRunning ||
            (inputMode === 'upload' ? !selectedFile : !sourcePath.trim())
          }
          style={{ width: '100%', padding: '10px 14px' }}
        >
          {isSubmitting || isRunning ? (
            <>
              <Loader2 size={15} className="spin" />
              <span>正在分析 ({pct}%)...</span>
            </>
          ) : (
            <>
              <Cpu size={15} />
              <span>开始微表情与情绪分析</span>
            </>
          )}
        </button>
      </form>

      {/* Live SSE Progress Bar */}
      {!isDemoMode && (jobStatus || jobError) && (
        <div
          style={{
            background: '#101217',
            border: `1px solid ${
              jobError || jobStatus === 'failed'
                ? 'rgba(242,87,87,0.45)'
                : jobStatus === 'completed'
                ? 'rgba(120,216,149,0.4)'
                : 'rgba(232,197,90,0.35)'
            }`,
            borderRadius: 10,
            padding: 11,
            display: 'flex',
            flexDirection: 'column',
            gap: 7,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 12 }}>
            <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600 }}>
              {jobStatus === 'completed' ? (
                <CheckCircle2 size={14} color="#78D895" />
              ) : jobStatus === 'failed' || jobError ? (
                <AlertCircle size={14} color="#F25757" />
              ) : (
                <Sparkles size={14} color="#E8C55A" />
              )}
              <span>{jobStage || jobStatus || '处理中'}</span>
            </span>
            <span className="tabular-nums" style={{ color: '#E8C55A', fontWeight: 700 }}>
              {pct}%
            </span>
          </div>

          <div
            style={{
              height: 6,
              borderRadius: 999,
              background: 'rgba(255,255,255,0.08)',
              overflow: 'hidden',
            }}
          >
            <div
              style={{
                width: `${pct}%`,
                height: '100%',
                background:
                  jobStatus === 'failed'
                    ? '#F25757'
                    : jobStatus === 'completed'
                    ? '#78D895'
                    : 'linear-gradient(90deg, #E8C55A, #4CC7AA)',
                transition: 'width 0.25s ease',
              }}
            />
          </div>

          {(jobError || jobMessage) && (
            <div
              style={{
                fontSize: 11.5,
                color: jobError ? '#F25757' : '#9aa3b2',
                lineHeight: 1.4,
                wordBreak: 'break-word',
              }}
            >
              {jobError || jobMessage}
            </div>
          )}
        </div>
      )}

      {/* Video Render & Export Card */}
      <div
        style={{
          borderTop: '1px solid rgba(255,255,255,0.08)',
          paddingTop: 12,
          display: 'flex',
          flexDirection: 'column',
          gap: 10,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <span style={{ fontSize: 13, fontWeight: 600 }}>3. 导出分析成片 (MP4)</span>
          <span style={{ fontSize: 11, color: '#9aa3b2' }}>H.264 + AAC</span>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1.5fr 1fr', gap: 8 }}>
          <div>
            <label className="field-label">导出排版模式</label>
            <select
              className="select-field"
              value={layoutMode}
              onChange={(e) => onLayoutModeChange(e.target.value as LayoutMode)}
            >
              {LAYOUT_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="field-label">导出帧率</label>
            <select
              className="select-field"
              value={renderFps}
              onChange={(e) => setRenderFps(Number(e.target.value))}
            >
              <option value={15}>15 fps (快速)</option>
              <option value={24}>24 fps (推荐)</option>
              <option value={30}>30 fps (流畅)</option>
            </select>
          </div>
        </div>

        <label
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            fontSize: 12,
            color: '#9aa3b2',
            cursor: 'pointer',
          }}
        >
          <input
            type="checkbox"
            checked={includeAudio}
            onChange={(e) => setIncludeAudio(e.target.checked)}
            style={{ accentColor: '#E8C55A' }}
          />
          <span>保留原视频音轨 (AAC 混流)</span>
        </label>

        <button
          type="button"
          className="btn btn-ghost-gold"
          disabled={!canRender || isRendering}
          onClick={() =>
            onRenderVideo({
              layout_mode: layoutMode,
              fps: renderFps,
              include_audio: includeAudio,
            })
          }
          style={{ width: '100%', padding: '9px 12px' }}
          title={isDemoMode ? '请先提交并完成一个真实视频分析任务' : undefined}
        >
          <Film size={15} />
          <span>
            {isRendering
              ? '正在渲染合成 MP4...'
              : isDemoMode
              ? '需先运行真实任务方可导出 MP4'
              : '生成自适应/三联分析视频 (MP4)'}
          </span>
        </button>

        {renderedVideoUrl && !isDemoMode && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            <button
              type="button"
              className="btn btn-gold"
              onClick={onPreviewRendered}
              style={{ fontSize: 12 }}
            >
              <Play size={13} />
              <span>舞台预览成片</span>
            </button>
            <a
              href={renderedVideoUrl}
              download
              className="btn"
              style={{ textDecoration: 'none', fontSize: 12 }}
            >
              <Download size={13} />
              <span>下载 MP4</span>
            </a>
          </div>
        )}
      </div>
    </div>
  )
}
