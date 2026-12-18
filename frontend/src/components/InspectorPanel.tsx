import React from 'react'
import { Bot, Flame, SlidersHorizontal } from 'lucide-react'
import { AnalyzeExportTab } from './AnalyzeExportTab'
import { PeaksTab } from './PeaksTab'
import { AgentTab } from './AgentTab'
import type {
  CreateJobPayload,
  EmotionFrame,
  EmotionSpec,
  InspectorTab,
  LayoutMode,
} from '../types'

interface InspectorPanelProps {
  activeTab: InspectorTab
  onTabChange: (tab: InspectorTab) => void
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
  frames: EmotionFrame[]
  emotions: EmotionSpec[]
  onSeek: (timeSec: number) => void
}

export const InspectorPanel: React.FC<InspectorPanelProps> = (props) => {
  const { activeTab, onTabChange } = props

  const tabs: Array<{ id: InspectorTab; label: string; icon: React.ReactNode }> = [
    { id: 'analyze', label: '分析与导出', icon: <SlidersHorizontal size={14} /> },
    { id: 'peaks', label: '情绪高光', icon: <Flame size={14} /> },
    { id: 'agent', label: 'Agent 接入', icon: <Bot size={14} /> },
  ]

  return (
    <aside
      className="card-surface"
      style={{
        display: 'flex',
        flexDirection: 'column',
        overflow: 'hidden',
        maxHeight: 'calc(100vh - 90px)',
        position: 'sticky',
        top: 72,
      }}
    >
      {/* Tab Header */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(3, 1fr)',
          borderBottom: '1px solid rgba(255,255,255,0.08)',
          background: '#121419',
          padding: 4,
          gap: 4,
        }}
      >
        {tabs.map((tab) => {
          const active = activeTab === tab.id
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onTabChange(tab.id)}
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 6,
                padding: '9px 6px',
                borderRadius: 9,
                border: 'none',
                background: active ? '#1E222A' : 'transparent',
                color: active ? '#E8C55A' : '#9aa3b2',
                fontSize: 12.5,
                fontWeight: active ? 600 : 500,
                cursor: 'pointer',
                fontFamily: 'inherit',
                boxShadow: active ? 'inset 0 0 0 1px rgba(232,197,90,0.3)' : 'none',
                transition: 'all 0.15s ease',
              }}
            >
              {tab.icon}
              <span>{tab.label}</span>
            </button>
          )
        })}
      </div>

      {/* Scrollable Tab Body */}
      <div style={{ flex: 1, overflowY: 'auto', padding: 14 }}>
        {activeTab === 'analyze' && (
          <AnalyzeExportTab
            activeJobId={props.activeJobId}
            isDemoMode={props.isDemoMode}
            jobStatus={props.jobStatus}
            jobProgress={props.jobProgress}
            jobStage={props.jobStage}
            jobMessage={props.jobMessage}
            jobError={props.jobError}
            isSubmitting={props.isSubmitting}
            layoutMode={props.layoutMode}
            onLayoutModeChange={props.onLayoutModeChange}
            onSubmitPathJob={props.onSubmitPathJob}
            onSubmitUploadJob={props.onSubmitUploadJob}
            isRendering={props.isRendering}
            renderedVideoUrl={props.renderedVideoUrl}
            onRenderVideo={props.onRenderVideo}
            onPreviewRendered={props.onPreviewRendered}
          />
        )}

        {activeTab === 'peaks' && (
          <PeaksTab
            activeJobId={props.activeJobId}
            isDemoMode={props.isDemoMode}
            frames={props.frames}
            emotions={props.emotions}
            onSeek={props.onSeek}
          />
        )}

        {activeTab === 'agent' && (
          <AgentTab activeJobId={props.activeJobId} isDemoMode={props.isDemoMode} />
        )}
      </div>
    </aside>
  )
}
