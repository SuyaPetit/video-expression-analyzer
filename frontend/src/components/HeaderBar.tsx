import React from 'react'
import {
  Activity,
  ChevronDown,
  Film,
  LayoutTemplate,
  MonitorPlay,
  RefreshCw,
  Sparkles,
} from 'lucide-react'
import { LAYOUT_OPTIONS } from '../constants'
import type { JobSummary, LayoutMode, ResolvedLayoutMode } from '../types'

interface HeaderBarProps {
  layoutMode: LayoutMode
  resolvedLayout: ResolvedLayoutMode
  onLayoutModeChange: (mode: LayoutMode) => void
  previewRenderedMp4: boolean
  hasRenderedVideo: boolean
  onToggleRenderedPreview: (val: boolean) => void
  jobs: JobSummary[]
  activeJobId: string
  isDemoMode: boolean
  onSelectJob: (jobId: string) => void
  onLoadDemo: () => void
  onRefreshJobs: () => void
  backendHealthy: boolean | null
  videoDimensions: { width: number; height: number }
}

export const HeaderBar: React.FC<HeaderBarProps> = ({
  layoutMode,
  resolvedLayout,
  onLayoutModeChange,
  previewRenderedMp4,
  hasRenderedVideo,
  onToggleRenderedPreview,
  jobs,
  activeJobId,
  isDemoMode,
  onSelectJob,
  onLoadDemo,
  onRefreshJobs,
  backendHealthy,
  videoDimensions,
}) => {
  const isPortrait = videoDimensions.height > videoDimensions.width
  const resolvedLabel =
    LAYOUT_OPTIONS.find((o) => o.value === resolvedLayout)?.shortLabel ?? resolvedLayout

  return (
    <header className="studio-header">
      {/* Left: Brand & Source Orientation Pill */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, minWidth: 0 }}>
        <div
          style={{
            width: 34,
            height: 34,
            borderRadius: 10,
            background: 'linear-gradient(135deg, rgba(232,197,90,0.22), rgba(76,199,170,0.12))',
            border: '1px solid rgba(232,197,90,0.5)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            flexShrink: 0,
          }}
        >
          <Sparkles size={17} color="#E8C55A" />
        </div>
        <div style={{ minWidth: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <span style={{ fontWeight: 700, fontSize: 15, letterSpacing: '0.01em' }}>
              Video Expression Analyzer
            </span>
            <span
              style={{
                fontSize: 11,
                fontWeight: 600,
                padding: '2px 7px',
                borderRadius: 999,
                background: 'rgba(232,197,90,0.14)',
                color: '#E8C55A',
                border: '1px solid rgba(232,197,90,0.3)',
              }}
            >
              VEA Studio
            </span>
          </div>
          <div style={{ fontSize: 11, color: '#9aa3b2', display: 'flex', alignItems: 'center', gap: 8 }}>
            <span>多模态微表情跟踪 · 10 维实时情绪流</span>
            <span style={{ color: '#6c7585' }}>|</span>
            <span className="tabular-nums" style={{ color: isPortrait ? '#53BEE8' : '#4CC7AA' }}>
              {videoDimensions.width}×{videoDimensions.height} ({isPortrait ? '竖屏' : '横屏'}) →{' '}
              {resolvedLabel}
            </span>
          </div>
        </div>
      </div>

      {/* Center: Layout Mode Selector */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <div className="segmented" title="根据视频宽高比自动适配或手动切换视图布局">
          {LAYOUT_OPTIONS.map((opt) => {
            const active = layoutMode === opt.value
            return (
              <button
                key={opt.value}
                type="button"
                className={`segmented-item ${active && !previewRenderedMp4 ? 'active' : ''}`}
                onClick={() => {
                  onToggleRenderedPreview(false)
                  onLayoutModeChange(opt.value)
                }}
                title={`${opt.label} — ${opt.description}`}
              >
                <LayoutTemplate size={13} />
                <span>{opt.shortLabel}</span>
              </button>
            )
          })}
        </div>

        {hasRenderedVideo && (
          <button
            type="button"
            className={`btn ${previewRenderedMp4 ? 'btn-gold' : 'btn-ghost-gold'}`}
            style={{ padding: '6px 11px', fontSize: 12 }}
            onClick={() => onToggleRenderedPreview(!previewRenderedMp4)}
            title="预览服务端已导出的 MP4 成片"
          >
            <Film size={14} />
            <span>{previewRenderedMp4 ? '返回实时工作台' : '预览导出 MP4'}</span>
          </button>
        )}
      </div>

      {/* Right: Job History Selector + Health */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
        <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
          <MonitorPlay
            size={14}
            color="#E8C55A"
            style={{ position: 'absolute', left: 10, pointerEvents: 'none' }}
          />
          <select
            className="select-field"
            style={{
              width: 210,
              paddingLeft: 30,
              paddingRight: 28,
              fontSize: 12,
              appearance: 'none',
              cursor: 'pointer',
            }}
            value={isDemoMode ? '__demo__' : activeJobId}
            onChange={(e) => {
              if (e.target.value === '__demo__') onLoadDemo()
              else onSelectJob(e.target.value)
            }}
            aria-label="选择分析任务"
          >
            <option value="__demo__">DEMO · BV1ADm2zrEPC 演示</option>
            {jobs.map((j) => {
              const fileName = j.source_path
                ? j.source_path.split(/[\\/]/).pop() || j.job_id
                : j.job_id
              const statusTag =
                j.status === 'completed'
                  ? '✓'
                  : j.status === 'failed'
                  ? '✗'
                  : `${Math.round((j.progress || 0) * 100)}%`
              return (
                <option key={j.job_id} value={j.job_id}>
                  [{statusTag}] {fileName.slice(0, 20)} ({j.job_id.slice(0, 6)})
                </option>
              )
            })}
          </select>
          <ChevronDown
            size={13}
            color="#9aa3b2"
            style={{ position: 'absolute', right: 9, pointerEvents: 'none' }}
          />
        </div>

        <button
          type="button"
          className="btn"
          style={{ padding: '7px 9px' }}
          onClick={onRefreshJobs}
          title="刷新任务列表与服务状态"
        >
          <RefreshCw size={14} />
        </button>

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            padding: '5px 10px',
            borderRadius: 999,
            background: '#16171C',
            border: '1px solid rgba(255,255,255,0.08)',
            fontSize: 11,
            color:
              backendHealthy === true
                ? '#78D895'
                : backendHealthy === false
                ? '#F25757'
                : '#9aa3b2',
          }}
          title={
            backendHealthy === true
              ? 'FastAPI 后端已连接 (127.0.0.1:8000)'
              : '未检测到本地后端服务，当前处于离线演示模式'
          }
        >
          <Activity size={12} className={backendHealthy ? 'pulse-dot' : undefined} />
          <span>{backendHealthy === true ? 'API 在线' : backendHealthy === false ? '离线演示' : '检测中'}</span>
        </div>
      </div>
    </header>
  )
}
