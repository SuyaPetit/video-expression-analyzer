import React from 'react'
import { ChevronDown, Film, RefreshCw } from 'lucide-react'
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
      {/* Left: Brand Mark + Compact Resolution Pill */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0, flexShrink: 1 }}>
        <div
          style={{
            width: 28,
            height: 28,
            borderRadius: 8,
            background: 'linear-gradient(145deg, rgba(229,193,88,0.18), rgba(76,199,170,0.08))',
            border: '1px solid rgba(229,193,88,0.42)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            flexShrink: 0,
          }}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <circle cx="12" cy="12" r="6.5" stroke="#E5C158" strokeWidth="1.8" />
            <path
              d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3"
              stroke="#E5C158"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
            <circle cx="12" cy="12" r="1.8" fill="#E5C158" />
          </svg>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0, whiteSpace: 'nowrap' }}>
          <span
            style={{
              fontWeight: 600,
              fontSize: 14,
              letterSpacing: '-0.02em',
              color: '#EEF0F4',
            }}
          >
            VEA Studio
          </span>
          <span
            className="tabular-nums"
            title={`当前解析排版: ${resolvedLabel}`}
            style={{
              fontSize: 11,
              fontFamily: 'var(--font-mono)',
              color: isPortrait ? '#53BEE8' : '#4CC7AA',
              background: 'rgba(255,255,255,0.035)',
              border: '1px solid rgba(255,255,255,0.07)',
              padding: '2px 7px',
              borderRadius: 6,
            }}
          >
            {videoDimensions.width}×{videoDimensions.height} · {isPortrait ? '竖屏' : '横屏'}
          </span>
        </div>
      </div>

      {/* Center: Single-Row Layout Switcher + Rendered Preview Toggle */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 8,
          flexWrap: 'nowrap',
          flexShrink: 0,
        }}
      >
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
                <span>{opt.shortLabel}</span>
              </button>
            )
          })}
        </div>

        {hasRenderedVideo && (
          <button
            type="button"
            className={`btn ${previewRenderedMp4 ? 'btn-primary' : 'btn-ghost-gold'}`}
            style={{ padding: '5px 10px', fontSize: 12 }}
            onClick={() => onToggleRenderedPreview(!previewRenderedMp4)}
            title="预览服务端已导出的 MP4 成片"
          >
            <Film size={13} />
            <span>{previewRenderedMp4 ? '实时舞台' : '成片预览'}</span>
          </button>
        )}
      </div>

      {/* Right: Job History Selector + Refresh + Minimal Health Dot */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
        <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
          <select
            className="select-field"
            style={{
              width: 196,
              height: 30,
              whiteSpace: 'nowrap',
              overflow: 'hidden',
              paddingLeft: 10,
              paddingRight: 26,
              paddingTop: 5,
              paddingBottom: 5,
              fontSize: 12,
              appearance: 'none',
              cursor: 'pointer',
              textOverflow: 'ellipsis',
            }}
            value={isDemoMode ? '__demo__' : activeJobId}
            onChange={(e) => {
              if (e.target.value === '__demo__') onLoadDemo()
              else onSelectJob(e.target.value)
            }}
            aria-label="选择分析任务"
          >
            <option value="__demo__">DEMO · BV1ADm2zrEPC</option>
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
                  [{statusTag}] {fileName.slice(0, 18)}
                </option>
              )
            })}
          </select>
          <ChevronDown
            size={13}
            color="#8F98A8"
            style={{ position: 'absolute', right: 8, pointerEvents: 'none' }}
          />
        </div>

        <button
          type="button"
          className="btn"
          style={{ width: 30, height: 30, padding: 0 }}
          onClick={onRefreshJobs}
          title="刷新任务列表与服务状态"
          aria-label="刷新任务列表"
        >
          <RefreshCw size={13} />
        </button>

        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
            padding: '4px 9px',
            borderRadius: 999,
            background: 'rgba(255,255,255,0.03)',
            border: '1px solid var(--border-hairline)',
            fontSize: 11.5,
            color:
              backendHealthy === true
                ? '#C8E6D2'
                : backendHealthy === false
                ? '#F3A6A6'
                : '#8F98A8',
            whiteSpace: 'nowrap',
          }}
          title={
            backendHealthy === true
              ? 'FastAPI 后端已连接'
              : '未检测到本地后端服务，当前处于离线演示模式'
          }
        >
          <span
            className={backendHealthy ? 'pulse-dot' : undefined}
            style={{
              width: 6,
              height: 6,
              borderRadius: '50%',
              background:
                backendHealthy === true
                  ? '#78D895'
                  : backendHealthy === false
                  ? '#F25757'
                  : '#8F98A8',
            }}
          />
          <span>{backendHealthy === true ? '在线' : backendHealthy === false ? '离线' : '检测中'}</span>
        </div>
      </div>
    </header>
  )
}
