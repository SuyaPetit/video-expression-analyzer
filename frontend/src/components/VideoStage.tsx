import React, { useCallback, useEffect, useRef } from 'react'
import {
  Film,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  Volume2,
  VolumeX,
} from 'lucide-react'
import { EMOTION_COLOR_MAP } from '../constants'
import { formatTime } from '../utils/emotionUtils'
import {
  drawDemoSourceCanvas,
  drawFaceReticle,
  drawSubtleFaceBracket,
  drawZoomedFacecamPanel,
} from '../utils/reticleDraw'
import type { EmotionFrame, EmotionSpec, ResolvedLayoutMode, TranscriptSegment } from '../types'

interface VideoStageProps {
  videoUrl: string | null
  renderedVideoUrl: string | null
  previewRenderedMp4: boolean
  isDemoMode: boolean
  resolvedLayout: ResolvedLayoutMode
  currentTime: number
  duration: number
  isPlaying: boolean
  playbackRate: number
  isMuted: boolean
  currentFrame: EmotionFrame | null
  emotions: EmotionSpec[]
  transcript: TranscriptSegment[]
  onTimeUpdate: (timeSec: number) => void
  onDurationDetected: (duration: number, width: number, height: number) => void
  onPlayStateChange: (playing: boolean) => void
  onPlaybackRateChange: (rate: number) => void
  onMutedChange: (muted: boolean) => void
  onSeek: (timeSec: number) => void
  seekSignal: { time: number; seq: number } | null
  timelineElement: React.ReactNode
}

export const VideoStage: React.FC<VideoStageProps> = ({
  videoUrl,
  renderedVideoUrl,
  previewRenderedMp4,
  isDemoMode,
  resolvedLayout,
  currentTime,
  duration,
  isPlaying,
  playbackRate,
  isMuted,
  currentFrame,
  emotions,
  transcript,
  onTimeUpdate,
  onDurationDetected,
  onPlayStateChange,
  onPlaybackRateChange,
  onMutedChange,
  onSeek,
  seekSignal,
  timelineElement,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const facecamCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const stageBoxRef = useRef<HTMLDivElement | null>(null)

  const currentTimeRef = useRef(currentTime)
  currentTimeRef.current = currentTime
  const currentFrameRef = useRef(currentFrame)
  currentFrameRef.current = currentFrame
  const isPlayingRef = useRef(isPlaying)
  isPlayingRef.current = isPlaying

  const colorMap = React.useMemo(() => {
    const map: Record<string, string> = { ...EMOTION_COLOR_MAP }
    for (const e of emotions) map[e.name] = e.color
    return map
  }, [emotions])

  // Sync external seek signal to <video> element
  useEffect(() => {
    if (!seekSignal) return
    const v = videoRef.current
    if (v && videoUrl && !isDemoMode && !previewRenderedMp4) {
      if (Math.abs(v.currentTime - seekSignal.time) > 0.04) {
        v.currentTime = seekSignal.time
      }
    }
  }, [seekSignal, videoUrl, isDemoMode, previewRenderedMp4])

  // Sync play/pause, rate, mute to <video>
  useEffect(() => {
    const v = videoRef.current
    if (!v || !videoUrl || isDemoMode || previewRenderedMp4) return
    v.playbackRate = playbackRate
    v.muted = isMuted
    if (isPlaying && v.paused) {
      v.play().catch(() => onPlayStateChange(false))
    } else if (!isPlaying && !v.paused) {
      v.pause()
    }
  }, [isPlaying, playbackRate, isMuted, videoUrl, isDemoMode, previewRenderedMp4, onPlayStateChange])

  // Demo mode playback ticker (when no real video URL is loaded)
  useEffect(() => {
    if (!isDemoMode || !isPlaying || previewRenderedMp4) return
    let rafId = 0
    let lastTs = performance.now()

    const tick = (now: number) => {
      const dt = ((now - lastTs) / 1000) * playbackRate
      lastTs = now
      const nextTime = currentTimeRef.current + dt
      onTimeUpdate(nextTime >= duration ? 0 : nextTime)
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [isDemoMode, isPlaying, playbackRate, duration, previewRenderedMp4, onTimeUpdate])

  // Draw overlay reticle + zoomed facecam synchronized at 60fps during playback or on seek
  const renderCanvases = useCallback(() => {
    const frame = currentFrameRef.current
    const domEmo = frame?.dominant_emotion ?? '专注'
    const domScore = frame?.dominant_score ?? 0
    const emoColor = colorMap[domEmo] ?? '#E8C55A'

    // 1. Source stage canvas (either demo background+reticle OR transparent reticle overlay over <video>)
    const overlayCanvas = overlayCanvasRef.current
    if (overlayCanvas) {
      const rect = overlayCanvas.getBoundingClientRect()
      const targetW = Math.max(320, Math.round(rect.width))
      const targetH = Math.max(180, Math.round(rect.height))
      if (overlayCanvas.width !== targetW || overlayCanvas.height !== targetH) {
        overlayCanvas.width = targetW
        overlayCanvas.height = targetH
      }
      const ctx = overlayCanvas.getContext('2d')
      if (ctx) {
        ctx.clearRect(0, 0, targetW, targetH)
        if (isDemoMode || !videoUrl) {
          drawDemoSourceCanvas(
            ctx,
            targetW,
            targetH,
            currentTimeRef.current,
            frame?.face ?? null,
            domEmo,
            domScore,
            emoColor
          )
        } else if (
          frame?.face &&
          (resolvedLayout === 'portrait_bottom' ||
            resolvedLayout === 'portrait_side' ||
            resolvedLayout === 'landscape_bottom')
        ) {
          // Compute letterboxed video content rect inside overlayCanvas
          const v = videoRef.current
          const vw = v?.videoWidth || 16
          const vh = v?.videoHeight || 9
          const scale = Math.min(targetW / vw, targetH / vh)
          const drawW = vw * scale
          const drawH = vh * scale
          const offX = (targetW - drawW) / 2
          const offY = (targetH - drawH) / 2

          const cxPx = offX + frame.face.cx * drawW
          const cyPx = offY + frame.face.cy * drawH
          const rPx = frame.face.radius * Math.min(drawW, drawH) * 0.96
          if (resolvedLayout === 'portrait_bottom') {
            drawFaceReticle(ctx, targetW, targetH, cxPx, cyPx, rPx, domEmo, domScore, emoColor, {
              badgeScale: 0.92,
            })
          } else {
            drawSubtleFaceBracket(ctx, cxPx, cyPx, rPx)
          }
        }
      }
    }

    // 2. Zoomed Facecam canvas (for landscape_bottom, portrait_side, vertical_3panel)
    const faceCanvas = facecamCanvasRef.current
    if (faceCanvas) {
      const rect = faceCanvas.getBoundingClientRect()
      const fw = Math.max(240, Math.round(rect.width))
      const fh = Math.max(160, Math.round(rect.height))
      if (faceCanvas.width !== fw || faceCanvas.height !== fh) {
        faceCanvas.width = fw
        faceCanvas.height = fh
      }
      const fctx = faceCanvas.getContext('2d')
      if (fctx) {
        drawZoomedFacecamPanel(
          fctx,
          fw,
          fh,
          videoRef.current,
          frame?.face ?? null,
          currentTimeRef.current,
          domEmo,
          domScore,
          emoColor,
          isDemoMode || !videoUrl
        )
      }
    }
  }, [colorMap, isDemoMode, videoUrl, resolvedLayout])

  useEffect(() => {
    if (previewRenderedMp4) return
    let rafId = 0
    const loop = () => {
      const v = videoRef.current
      if (v && !isDemoMode && videoUrl && !v.paused) {
        onTimeUpdate(v.currentTime)
      }
      renderCanvases()
      if (isPlayingRef.current) {
        rafId = requestAnimationFrame(loop)
      }
    }
    renderCanvases()
    if (isPlaying) {
      rafId = requestAnimationFrame(loop)
    }
    return () => {
      if (rafId) cancelAnimationFrame(rafId)
    }
  }, [isPlaying, currentTime, currentFrame, previewRenderedMp4, isDemoMode, videoUrl, onTimeUpdate, renderCanvases])

  // Active transcript subtitle for currentTime
  const activeTranscript = React.useMemo(() => {
    if (!transcript || transcript.length === 0) return null
    return transcript.find((t) => currentTime >= t.start && currentTime <= t.end) ?? null
  }, [transcript, currentTime])

  // If previewing rendered MP4
  if (previewRenderedMp4 && renderedVideoUrl) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
        <div
          className="card-surface"
          style={{
            padding: 16,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: 12,
          }}
        >
          <div
            style={{
              width: '100%',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Film size={16} color="#E8C55A" />
              <span style={{ fontWeight: 600, fontSize: 14 }}>已导出 MP4 成片预览</span>
            </div>
            <a
              href={renderedVideoUrl}
              download
              className="btn btn-gold"
              style={{ textDecoration: 'none', padding: '6px 12px', fontSize: 12 }}
            >
              下载 MP4 文件
            </a>
          </div>
          <video
            src={renderedVideoUrl}
            controls
            autoPlay
            style={{
              maxHeight: '72vh',
              maxWidth: '100%',
              borderRadius: 12,
              background: '#08090c',
              border: '1px solid rgba(232,197,90,0.35)',
            }}
          />
        </div>
        {timelineElement}
      </div>
    )
  }

  const showZoomedFacecam = resolvedLayout !== 'portrait_bottom'
  const isVertical3Panel = resolvedLayout === 'vertical_3panel'
  const isPortraitSide = resolvedLayout === 'portrait_side'
  const isPortraitBottom = resolvedLayout === 'portrait_bottom'

  const sourceVideoPanel = (
    <div
      style={{
        position: 'relative',
        width: '100%',
        height: isVertical3Panel
          ? 200
          : isPortraitSide
          ? 520
          : isPortraitBottom
          ? 470
          : 340,
        background: '#06070A',
        borderRadius: isVertical3Panel ? 0 : 10,
        overflow: 'hidden',
        border: isVertical3Panel ? 'none' : '1px solid var(--border-hairline)',
      }}
    >
      {videoUrl && !isDemoMode && (
        <video
          ref={videoRef}
          src={videoUrl}
          playsInline
          preload="metadata"
          onLoadedMetadata={(e) => {
            const el = e.currentTarget
            onDurationDetected(el.duration || duration, el.videoWidth || 1920, el.videoHeight || 1080)
          }}
          onTimeUpdate={(e) => onTimeUpdate(e.currentTarget.currentTime)}
          onEnded={() => onPlayStateChange(false)}
          onClick={() => onPlayStateChange(!isPlaying)}
          style={{
            width: '100%',
            height: '100%',
            objectFit: 'contain',
            display: 'block',
            cursor: 'pointer',
          }}
        />
      )}

      <canvas
        ref={overlayCanvasRef}
        onClick={() => onPlayStateChange(!isPlaying)}
        style={{
          position: 'absolute',
          inset: 0,
          width: '100%',
          height: '100%',
          pointerEvents: isDemoMode || !videoUrl ? 'auto' : 'none',
          cursor: 'pointer',
        }}
      />

      {/* Subtitle / Cue Note pill */}
      {(activeTranscript?.text || currentFrame?.note) && !isVertical3Panel && (
        <div
          style={{
            position: 'absolute',
            left: 12,
            right: 12,
            bottom: 10,
            display: 'flex',
            justifyContent: 'center',
            pointerEvents: 'none',
          }}
        >
          <div
            style={{
              background: 'rgba(15, 17, 21, 0.82)',
              backdropFilter: 'blur(6px)',
              border: '1px solid rgba(255,255,255,0.1)',
              borderRadius: 8,
              padding: '5px 12px',
              fontSize: 12.5,
              color: '#f1f3f5',
              maxWidth: '92%',
              textAlign: 'center',
              whiteSpace: 'nowrap',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
            }}
          >
            {activeTranscript?.text || currentFrame?.note}
          </div>
        </div>
      )}
    </div>
  )

  const zoomedFacecamPanel = showZoomedFacecam ? (
    <div
      style={{
        position: 'relative',
        width: '100%',
        height: isVertical3Panel ? 215 : isPortraitSide ? 235 : 340,
        background: '#0B0D12',
        borderRadius: isVertical3Panel ? 0 : 10,
        overflow: 'hidden',
        border: isVertical3Panel ? 'none' : '1px solid var(--border-hairline)',
      }}
    >
      <canvas
        ref={facecamCanvasRef}
        style={{ width: '100%', height: '100%', display: 'block' }}
      />
      <div
        style={{
          position: 'absolute',
          left: 10,
          top: 10,
          fontSize: 11,
          fontWeight: 600,
          padding: '3px 8px',
          borderRadius: 6,
          background: 'rgba(15, 17, 21, 0.78)',
          border: '1px solid rgba(255,255,255,0.1)',
          color: '#cbd3df',
          pointerEvents: 'none',
        }}
      >
        人脸追踪特写
      </div>
    </div>
  ) : null

  const progressPct = duration > 0 ? Math.max(0, Math.min(100, (currentTime / duration) * 100)) : 0

  const transportBar = (
    <div
      className="card-surface"
      style={{
        padding: '7px 12px',
        display: 'flex',
        alignItems: 'center',
        gap: 10,
        flexWrap: 'nowrap',
      }}
    >
      <button
        type="button"
        className="btn"
        style={{
          width: 32,
          height: 32,
          padding: 0,
          borderRadius: 999,
          background: isPlaying ? 'rgba(229,193,88,0.14)' : '#1B1F2A',
          borderColor: isPlaying ? 'rgba(229,193,88,0.45)' : 'var(--border-strong)',
          color: '#E5C158',
          flexShrink: 0,
        }}
        onClick={() => onPlayStateChange(!isPlaying)}
        title={isPlaying ? '暂停' : '播放'}
        aria-label={isPlaying ? '暂停' : '播放'}
      >
        {isPlaying ? <Pause size={14} /> : <Play size={14} style={{ marginLeft: 1 }} />}
      </button>

      <button
        type="button"
        className="btn btn-subtle"
        style={{ width: 28, height: 28, padding: 0, flexShrink: 0 }}
        onClick={() => onSeek(0)}
        title="回到开头"
        aria-label="回到开头"
      >
        <RotateCcw size={13} />
      </button>

      <span
        className="tabular-nums"
        style={{
          fontSize: 12,
          fontFamily: 'var(--font-mono)',
          color: '#E5C158',
          fontWeight: 600,
          whiteSpace: 'nowrap',
        }}
      >
        {formatTime(currentTime, true)}
      </span>

      <input
        type="range"
        className="studio-range"
        style={{
          flex: 1,
          minWidth: 120,
          background: `linear-gradient(90deg, rgba(229,193,88,0.85) ${progressPct}%, rgba(255,255,255,0.12) ${progressPct}%)`,
        }}
        min={0}
        max={Math.max(0.1, duration)}
        step={0.05}
        value={Math.min(currentTime, duration)}
        onChange={(e) => onSeek(Number(e.target.value))}
        aria-label="播放进度条"
      />

      <span
        className="tabular-nums"
        style={{
          fontSize: 12,
          fontFamily: 'var(--font-mono)',
          color: '#8F98A8',
          whiteSpace: 'nowrap',
        }}
      >
        {formatTime(duration, true)}
      </span>

      <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexShrink: 0 }}>
        <select
          className="select-field"
          style={{ width: 62, padding: '4px 6px', fontSize: 11.5, fontFamily: 'var(--font-mono)' }}
          value={playbackRate}
          onChange={(e) => onPlaybackRateChange(Number(e.target.value))}
          aria-label="播放倍速"
        >
          <option value={0.5}>0.5x</option>
          <option value={1}>1.0x</option>
          <option value={1.5}>1.5x</option>
          <option value={2}>2.0x</option>
        </select>

        {!isDemoMode && (
          <button
            type="button"
            className="btn btn-subtle"
            style={{ width: 28, height: 28, padding: 0 }}
            onClick={() => onMutedChange(!isMuted)}
            title={isMuted ? '取消静音' : '静音'}
            aria-label={isMuted ? '取消静音' : '静音'}
          >
            {isMuted ? <VolumeX size={14} /> : <Volume2 size={14} />}
          </button>
        )}

        <button
          type="button"
          className="btn btn-subtle"
          style={{ width: 28, height: 28, padding: 0 }}
          onClick={() => {
            if (stageBoxRef.current?.requestFullscreen) {
              stageBoxRef.current.requestFullscreen().catch(() => undefined)
            }
          }}
          title="全屏查看"
          aria-label="全屏查看"
        >
          <Maximize2 size={14} />
        </button>
      </div>
    </div>
  )

  return (
    <div ref={stageBoxRef} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {isVertical3Panel ? (
        /* BV1ADm2zrEPC 884x1920 3-Panel Vertical Preview */
        <>
          <div
            style={{
              display: 'flex',
              justifyContent: 'center',
              padding: '4px 0',
            }}
          >
            <div
              className="card-surface"
              style={{
                width: '100%',
                maxWidth: 440,
                overflow: 'hidden',
                border: '1px solid rgba(232,197,90,0.38)',
                display: 'flex',
                flexDirection: 'column',
              }}
            >
              {zoomedFacecamPanel}
              <div style={{ height: 1, background: 'rgba(255,255,255,0.08)' }} />
              {sourceVideoPanel}
              <div style={{ height: 1, background: 'rgba(255,255,255,0.08)' }} />
              {timelineElement}
            </div>
          </div>
          {transportBar}
        </>
      ) : isPortraitSide ? (
        /* Portrait Side-by-Side (1920x1080): Left Portrait Video + Right (Zoomed Facecam + Timeline) */
        <>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'minmax(250px, 0.85fr) minmax(0, 1.25fr)',
              gap: 12,
              alignItems: 'stretch',
            }}
          >
            <div className="card-surface" style={{ padding: 0, overflow: 'hidden', display: 'flex', alignItems: 'center' }}>
              {sourceVideoPanel}
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, minWidth: 0 }}>
              <div className="card-surface" style={{ padding: 0, overflow: 'hidden' }}>
                {zoomedFacecamPanel}
              </div>
              {timelineElement}
            </div>
          </div>
          {transportBar}
        </>
      ) : isPortraitBottom ? (
        /* Portrait Bottom (1080x1920): Centered Portrait Video + Timeline Below */
        <>
          <div
            className="card-surface"
            style={{
              padding: 12,
              display: 'flex',
              justifyContent: 'center',
            }}
          >
            <div style={{ width: '100%', maxWidth: 460 }}>{sourceVideoPanel}</div>
          </div>
          {transportBar}
          {timelineElement}
        </>
      ) : (
        /* Landscape Bottom (1920x1080): Top-Left Source + Top-Right Zoomed Facecam + Bottom Timeline */
        <>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'minmax(0, 2.05fr) minmax(240px, 1fr)',
              gap: 10,
            }}
          >
            {sourceVideoPanel}
            {zoomedFacecamPanel}
          </div>
          {transportBar}
          {timelineElement}
        </>
      )}
    </div>
  )
}
