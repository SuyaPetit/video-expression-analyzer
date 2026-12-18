import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  createJobFromPath,
  createJobFromUpload,
  fetchDefaultEmotions,
  fetchHealth,
  getJobStatus,
  getRenderedVideoUrl,
  getSourceVideoUrl,
  listJobs,
  renderVerticalVideo,
  subscribeJobEvents,
} from './api/client'
import { HeaderBar } from './components/HeaderBar'
import { InspectorPanel } from './components/InspectorPanel'
import { TimelineCard } from './components/TimelineCard'
import { VideoStage } from './components/VideoStage'
import { DEFAULT_EMOTIONS } from './constants'
import {
  createDemoAnalysisResult,
  resolveLayoutMode,
  sampleFrameAtTime,
} from './utils/emotionUtils'
import type {
  AnalysisResult,
  CreateJobPayload,
  EmotionSpec,
  InspectorTab,
  JobSummary,
  LayoutMode,
} from './types'

export const App: React.FC = () => {
  const demoResult = useMemo(() => createDemoAnalysisResult(), [])

  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null)
  const [defaultEmotions, setDefaultEmotions] = useState<EmotionSpec[]>(DEFAULT_EMOTIONS)
  const [jobs, setJobs] = useState<JobSummary[]>([])

  const [isDemoMode, setIsDemoMode] = useState<boolean>(true)
  const [activeJobId, setActiveJobId] = useState<string>(demoResult.job_id)
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(demoResult)

  const [jobStatus, setJobStatus] = useState<string>('completed')
  const [jobProgress, setJobProgress] = useState<number>(1)
  const [jobStage, setJobStage] = useState<string>('演示模式')
  const [jobMessage, setJobMessage] = useState<string>('')
  const [jobError, setJobError] = useState<string | null>(null)
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false)

  const [isRendering, setIsRendering] = useState<boolean>(false)
  const [renderedVideoUrl, setRenderedVideoUrl] = useState<string | null>(null)
  const [previewRenderedMp4, setPreviewRenderedMp4] = useState<boolean>(false)

  const [layoutMode, setLayoutMode] = useState<LayoutMode>('auto')
  const [activeTab, setActiveTab] = useState<InspectorTab>('analyze')

  // Playback state
  const [currentTime, setCurrentTime] = useState<number>(0)
  const [duration, setDuration] = useState<number>(demoResult.duration_sec)
  const [videoDimensions, setVideoDimensions] = useState<{ width: number; height: number }>({
    width: demoResult.width,
    height: demoResult.height,
  })
  const [isPlaying, setIsPlaying] = useState<boolean>(false)
  const [playbackRate, setPlaybackRate] = useState<number>(1)
  const [isMuted, setIsMuted] = useState<boolean>(false)
  const [seekSignal, setSeekSignal] = useState<{ time: number; seq: number } | null>(null)

  const sseCleanupRef = useRef<(() => void) | null>(null)
  const pollTimerRef = useRef<number | null>(null)

  const stopSubscriptions = useCallback(() => {
    if (sseCleanupRef.current) {
      sseCleanupRef.current()
      sseCleanupRef.current = null
    }
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current)
      pollTimerRef.current = null
    }
  }, [])

  const refreshSystemAndJobs = useCallback(async () => {
    try {
      await fetchHealth()
      setBackendHealthy(true)
      const [emos, jobList] = await Promise.all([
        fetchDefaultEmotions(),
        listJobs().catch(() => []),
      ])
      setDefaultEmotions(emos)
      setJobs(jobList)
    } catch {
      setBackendHealthy(false)
    }
  }, [])

  useEffect(() => {
    refreshSystemAndJobs()
    return () => stopSubscriptions()
  }, [refreshSystemAndJobs, stopSubscriptions])

  const applyCompletedResult = useCallback((jobId: string, result: AnalysisResult, outputPath?: string | null) => {
    setAnalysisResult(result)
    setDuration(result.duration_sec || result.frames[result.frames.length - 1]?.time_sec || 10)
    if (result.width > 0 && result.height > 0) {
      setVideoDimensions({ width: result.width, height: result.height })
    }
    setCurrentTime(0)
    setSeekSignal((prev) => ({ time: 0, seq: (prev?.seq ?? 0) + 1 }))
    setRenderedVideoUrl(outputPath ? getRenderedVideoUrl(jobId) : null)
  }, [])

  const trackJobProgress = useCallback(
    (jobId: string) => {
      stopSubscriptions()

      const fetchLatest = async () => {
        try {
          const st = await getJobStatus(jobId)
          setJobStatus(st.status)
          setJobProgress(st.progress ?? 0)
          setJobStage(st.stage ?? st.status)
          setJobMessage(st.message ?? '')
          if (st.error) setJobError(st.error)

          if (st.status === 'completed') {
            stopSubscriptions()
            if (st.result) {
              applyCompletedResult(jobId, st.result, st.output_video_path)
            }
            refreshSystemAndJobs()
          } else if (st.status === 'failed') {
            stopSubscriptions()
            setJobError(st.error || st.message || '分析任务失败')
            refreshSystemAndJobs()
          }
        } catch {
          // Ignore transient network blips while polling
        }
      }

      // 1. SSE subscription for instant progress
      sseCleanupRef.current = subscribeJobEvents(
        jobId,
        (ev) => {
          setJobStatus(ev.status)
          setJobProgress(ev.progress ?? 0)
          if (ev.stage) setJobStage(ev.stage)
          if (ev.message) setJobMessage(ev.message)
          if (ev.status === 'completed' || ev.status === 'failed') {
            fetchLatest()
          }
        },
        () => {
          // SSE fallback handled by polling below
        }
      )

      // 2. Fallback poll every 1.5s
      pollTimerRef.current = window.setInterval(fetchLatest, 1500)
      fetchLatest()
    },
    [applyCompletedResult, refreshSystemAndJobs, stopSubscriptions]
  )

  const handleLoadDemo = useCallback(() => {
    stopSubscriptions()
    setIsDemoMode(true)
    setActiveJobId(demoResult.job_id)
    setAnalysisResult(demoResult)
    setJobStatus('completed')
    setJobProgress(1)
    setJobStage('演示模式')
    setJobMessage('')
    setJobError(null)
    setRenderedVideoUrl(null)
    setPreviewRenderedMp4(false)
    setIsPlaying(false)
    setCurrentTime(0)
    setDuration(demoResult.duration_sec)
    setVideoDimensions({ width: demoResult.width, height: demoResult.height })
  }, [demoResult, stopSubscriptions])

  const handleSelectJob = useCallback(
    async (jobId: string) => {
      stopSubscriptions()
      setIsDemoMode(false)
      setActiveJobId(jobId)
      setPreviewRenderedMp4(false)
      setIsPlaying(false)
      setJobError(null)
      setRenderedVideoUrl(null)
      try {
        const st = await getJobStatus(jobId)
        setJobStatus(st.status)
        setJobProgress(st.progress ?? 0)
        setJobStage(st.stage ?? st.status)
        setJobMessage(st.message ?? '')
        if (st.status === 'completed' && st.result) {
          applyCompletedResult(jobId, st.result, st.output_video_path)
        } else if (st.status !== 'completed' && st.status !== 'failed') {
          trackJobProgress(jobId)
        } else if (st.status === 'failed') {
          setJobError(st.error || st.message || '任务执行失败')
        }
      } catch (err) {
        setJobError(err instanceof Error ? err.message : '加载任务失败')
      }
    },
    [applyCompletedResult, stopSubscriptions, trackJobProgress]
  )

  const handleSubmitPathJob = useCallback(
    async (payload: CreateJobPayload) => {
      setIsSubmitting(true)
      setJobError(null)
      setPreviewRenderedMp4(false)
      setRenderedVideoUrl(null)
      setIsPlaying(false)
      try {
        const res = await createJobFromPath(payload)
        setIsDemoMode(false)
        setActiveJobId(res.job_id)
        setJobStatus(res.status || 'pending')
        setJobProgress(0.02)
        setJobStage('任务已提交')
        setJobMessage('正在初始化分析流水线...')
        trackJobProgress(res.job_id)
        refreshSystemAndJobs()
      } catch (err) {
        setJobError(err instanceof Error ? err.message : '提交分析任务失败')
      } finally {
        setIsSubmitting(false)
      }
    },
    [refreshSystemAndJobs, trackJobProgress]
  )

  const handleSubmitUploadJob = useCallback(
    async (file: File, options: Omit<CreateJobPayload, 'source_path'>) => {
      setIsSubmitting(true)
      setJobError(null)
      setPreviewRenderedMp4(false)
      setRenderedVideoUrl(null)
      setIsPlaying(false)
      try {
        const res = await createJobFromUpload(file, options)
        setIsDemoMode(false)
        setActiveJobId(res.job_id)
        setJobStatus(res.status || 'pending')
        setJobProgress(0.02)
        setJobStage('视频上传完成')
        setJobMessage('正在初始化分析流水线...')
        trackJobProgress(res.job_id)
        refreshSystemAndJobs()
      } catch (err) {
        setJobError(err instanceof Error ? err.message : '上传并分析失败')
      } finally {
        setIsSubmitting(false)
      }
    },
    [refreshSystemAndJobs, trackJobProgress]
  )

  const handleRenderVideo = useCallback(
    async (options: { layout_mode: LayoutMode; fps: number; include_audio: boolean }) => {
      if (isDemoMode || !activeJobId) return
      setIsRendering(true)
      setJobError(null)
      try {
        const res = await renderVerticalVideo(activeJobId, {
          layout_mode: options.layout_mode,
          fps: options.fps,
          include_audio: options.include_audio,
        })
        const url = res.download_url || getRenderedVideoUrl(activeJobId)
        // Append cache buster so browser reloads freshly exported MP4
        setRenderedVideoUrl(`${url}?t=${Date.now()}`)
      } catch (err) {
        setJobError(err instanceof Error ? err.message : '渲染导出 MP4 失败')
      } finally {
        setIsRendering(false)
      }
    },
    [activeJobId, isDemoMode]
  )

  const handleSeek = useCallback(
    (timeSec: number) => {
      const clamped = Math.max(0, Math.min(duration || 1, timeSec))
      setCurrentTime(clamped)
      setSeekSignal((prev) => ({ time: clamped, seq: (prev?.seq ?? 0) + 1 }))
    },
    [duration]
  )

  const handleDurationDetected = useCallback((vidDuration: number, vw: number, vh: number) => {
    if (vidDuration > 0 && Number.isFinite(vidDuration)) {
      setDuration(vidDuration)
    }
    if (vw > 0 && vh > 0) {
      setVideoDimensions({ width: vw, height: vh })
    }
  }, [])

  const emotions = analysisResult?.emotions?.length ? analysisResult.emotions : defaultEmotions
  const frames = analysisResult?.frames ?? []
  const transcript = analysisResult?.transcript ?? []

  const currentFrame = useMemo(
    () => sampleFrameAtTime(frames, currentTime, emotions),
    [frames, currentTime, emotions]
  )

  const resolvedLayout = useMemo(
    () => resolveLayoutMode(layoutMode, videoDimensions.width, videoDimensions.height),
    [layoutMode, videoDimensions.width, videoDimensions.height]
  )

  const sourceVideoUrl = useMemo(() => {
    if (isDemoMode || !activeJobId) return null
    return getSourceVideoUrl(activeJobId)
  }, [isDemoMode, activeJobId])

  const timelineElement = (
    <TimelineCard
      frames={frames}
      emotions={emotions}
      currentTime={currentTime}
      duration={duration}
      currentFrame={currentFrame}
      onSeek={handleSeek}
      compact={resolvedLayout === 'vertical_3panel' || resolvedLayout === 'portrait_side'}
      growWithPlayhead={resolvedLayout === 'vertical_3panel'}
      heightPx={
        resolvedLayout === 'vertical_3panel'
          ? 185
          : resolvedLayout === 'portrait_side'
          ? 215
          : 200
      }
    />
  )

  return (
    <div className="studio-shell">
      <HeaderBar
        layoutMode={layoutMode}
        resolvedLayout={resolvedLayout}
        onLayoutModeChange={setLayoutMode}
        previewRenderedMp4={previewRenderedMp4}
        hasRenderedVideo={Boolean(renderedVideoUrl)}
        onToggleRenderedPreview={setPreviewRenderedMp4}
        jobs={jobs}
        activeJobId={activeJobId}
        isDemoMode={isDemoMode}
        onSelectJob={handleSelectJob}
        onLoadDemo={handleLoadDemo}
        onRefreshJobs={refreshSystemAndJobs}
        backendHealthy={backendHealthy}
        videoDimensions={videoDimensions}
      />

      <main className="studio-main">
        <div className="workspace-left">
          <VideoStage
            videoUrl={sourceVideoUrl}
            renderedVideoUrl={renderedVideoUrl}
            previewRenderedMp4={previewRenderedMp4}
            isDemoMode={isDemoMode}
            resolvedLayout={resolvedLayout}
            currentTime={currentTime}
            duration={duration}
            isPlaying={isPlaying}
            playbackRate={playbackRate}
            isMuted={isMuted}
            currentFrame={currentFrame}
            emotions={emotions}
            transcript={transcript}
            onTimeUpdate={setCurrentTime}
            onDurationDetected={handleDurationDetected}
            onPlayStateChange={setIsPlaying}
            onPlaybackRateChange={setPlaybackRate}
            onMutedChange={setIsMuted}
            onSeek={handleSeek}
            seekSignal={seekSignal}
            timelineElement={timelineElement}
          />
        </div>

        <InspectorPanel
          activeTab={activeTab}
          onTabChange={setActiveTab}
          activeJobId={activeJobId}
          isDemoMode={isDemoMode}
          jobStatus={jobStatus}
          jobProgress={jobProgress}
          jobStage={jobStage}
          jobMessage={jobMessage}
          jobError={jobError}
          isSubmitting={isSubmitting}
          layoutMode={layoutMode}
          onLayoutModeChange={setLayoutMode}
          onSubmitPathJob={handleSubmitPathJob}
          onSubmitUploadJob={handleSubmitUploadJob}
          isRendering={isRendering}
          renderedVideoUrl={renderedVideoUrl}
          onRenderVideo={handleRenderVideo}
          onPreviewRendered={() => setPreviewRenderedMp4(true)}
          frames={frames}
          emotions={emotions}
          onSeek={handleSeek}
        />
      </main>
    </div>
  )
}

export default App
