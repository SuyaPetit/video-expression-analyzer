import React, { useEffect, useMemo, useState } from 'react'
import { Flame, Image as ImageIcon, Play } from 'lucide-react'
import { fetchJobPeaks, getFrameThumbnailUrl } from '../api/client'
import { DEFAULT_EMOTIONS, EMOTION_COLOR_MAP } from '../constants'
import { formatTime } from '../utils/emotionUtils'
import type { EmotionFrame, EmotionSpec, PeakMoment } from '../types'

interface PeaksTabProps {
  activeJobId: string
  isDemoMode: boolean
  frames: EmotionFrame[]
  emotions: EmotionSpec[]
  onSeek: (timeSec: number) => void
}

export const PeaksTab: React.FC<PeaksTabProps> = ({
  activeJobId,
  isDemoMode,
  frames,
  emotions,
  onSeek,
}) => {
  const palette = emotions && emotions.length > 0 ? emotions : DEFAULT_EMOTIONS
  const [selectedEmotion, setSelectedEmotion] = useState<string>('')
  const [peaks, setPeaks] = useState<PeakMoment[]>([])
  const [loading, setLoading] = useState(false)

  // Compute client-side fallback peaks (for Demo mode or offline mode)
  const localComputedPeaks = useMemo(() => {
    if (!frames || frames.length === 0) return []
    const scored = frames
      .map((f) => {
        const target = selectedEmotion || f.dominant_emotion
        const score = f.emotions?.[target] ?? f.dominant_score ?? 0
        return {
          time_sec: f.time_sec,
          frame_index: f.frame_index,
          emotion: target,
          dominant_emotion: f.dominant_emotion,
          score: Number(score.toFixed(1)),
          note: f.note,
          face: f.face,
          top4: f.top4,
        } satisfies PeakMoment
      })
      .sort((a, b) => b.score - a.score)

    // Non-maximum suppression within 2.5s window so peaks are distinct moments
    const picked: PeakMoment[] = []
    for (const cand of scored) {
      if (picked.every((p) => Math.abs(p.time_sec - cand.time_sec) >= 2.5)) {
        picked.push(cand)
        if (picked.length >= 8) break
      }
    }
    return picked
  }, [frames, selectedEmotion])

  useEffect(() => {
    if (isDemoMode || !activeJobId) {
      setPeaks(localComputedPeaks)
      return
    }
    let cancelled = false
    setLoading(true)
    fetchJobPeaks(activeJobId, selectedEmotion || undefined, 8)
      .then((res) => {
        if (!cancelled) {
          setPeaks(res.length > 0 ? res : localComputedPeaks)
        }
      })
      .catch(() => {
        if (!cancelled) setPeaks(localComputedPeaks)
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [activeJobId, isDemoMode, selectedEmotion, localComputedPeaks])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <span style={{ fontSize: 13, fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
          <Flame size={14} color="#E8C55A" />
          <span>高光情绪片段检索</span>
        </span>
        <span style={{ fontSize: 11, color: '#9aa3b2' }}>点击卡片立即跳转播放</span>
      </div>

      {/* Emotion Filter Pills */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
        <button
          type="button"
          className="btn"
          style={{
            padding: '4px 10px',
            fontSize: 11.5,
            borderRadius: 999,
            borderColor: selectedEmotion === '' ? '#E8C55A' : undefined,
            background: selectedEmotion === '' ? 'rgba(232,197,90,0.16)' : '#101217',
            color: selectedEmotion === '' ? '#E8C55A' : '#cbd3df',
          }}
          onClick={() => setSelectedEmotion('')}
        >
          全部主导
        </button>

        {palette.map((emo) => {
          const active = selectedEmotion === emo.name
          return (
            <button
              key={emo.name}
              type="button"
              className="btn"
              style={{
                padding: '4px 9px',
                fontSize: 11.5,
                borderRadius: 999,
                borderColor: active ? emo.color : undefined,
                background: active ? `${emo.color}24` : '#101217',
                color: active ? '#ffffff' : '#cbd3df',
              }}
              onClick={() => setSelectedEmotion(active ? '' : emo.name)}
            >
              <span
                style={{
                  width: 7,
                  height: 7,
                  borderRadius: '50%',
                  background: emo.color,
                  display: 'inline-block',
                }}
              />
              <span>{emo.name}</span>
            </button>
          )
        })}
      </div>

      {/* Peak Cards List */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        {loading && (
          <div style={{ fontSize: 12, color: '#9aa3b2', padding: '12px 0', textAlign: 'center' }}>
            正在检索高光帧...
          </div>
        )}

        {!loading && peaks.length === 0 && (
          <div style={{ fontSize: 12, color: '#6c7585', padding: '24px 0', textAlign: 'center' }}>
            暂无高光帧数据，请先完成视频分析。
          </div>
        )}

        {peaks.map((peak, idx) => {
          const emoName = peak.emotion || peak.dominant_emotion || '专注'
          const emoColor = EMOTION_COLOR_MAP[emoName] ?? '#E8C55A'
          const thumbUrl = !isDemoMode
            ? getFrameThumbnailUrl(activeJobId, peak.time_sec, true)
            : null

          return (
            <button
              key={`${peak.time_sec}-${idx}`}
              type="button"
              onClick={() => onSeek(peak.time_sec)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 10,
                width: '100%',
                textAlign: 'left',
                padding: 8,
                borderRadius: 11,
                border: '1px solid var(--border-hairline)',
                background: 'var(--bg-surface)',
                color: '#EEF0F4',
                cursor: 'pointer',
                fontFamily: 'inherit',
                transition: 'border-color 0.15s ease, background 0.15s ease',
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.borderColor = 'rgba(229,193,88,0.4)'
                e.currentTarget.style.background = '#1B1F2A'
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.borderColor = 'rgba(255,255,255,0.065)'
                e.currentTarget.style.background = '#14171F'
              }}
            >
              {/* Thumbnail */}
              <div
                style={{
                  width: 84,
                  height: 54,
                  borderRadius: 7,
                  overflow: 'hidden',
                  background: '#1b1f28',
                  border: `1px solid ${emoColor}55`,
                  flexShrink: 0,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  position: 'relative',
                }}
              >
                {thumbUrl ? (
                  <img
                    src={thumbUrl}
                    alt={`${emoName} @ ${formatTime(peak.time_sec, true)}`}
                    loading="lazy"
                    style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                  />
                ) : (
                  <div
                    style={{
                      display: 'flex',
                      flexDirection: 'column',
                      alignItems: 'center',
                      gap: 2,
                      color: emoColor,
                      fontSize: 10.5,
                    }}
                  >
                    <ImageIcon size={15} />
                    <span>#{idx + 1}</span>
                  </div>
                )}
                <span
                  className="tabular-nums"
                  style={{
                    position: 'absolute',
                    left: 4,
                    bottom: 3,
                    fontSize: 10,
                    fontWeight: 600,
                    padding: '1px 5px',
                    borderRadius: 4,
                    background: 'rgba(15,17,21,0.85)',
                    color: '#E8C55A',
                  }}
                >
                  {formatTime(peak.time_sec, true)}
                </span>
              </div>

              {/* Info */}
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 13, fontWeight: 600 }}>
                    <span
                      style={{
                        width: 8,
                        height: 8,
                        borderRadius: '50%',
                        background: emoColor,
                      }}
                    />
                    <span>{emoName}</span>
                  </span>
                  <span
                    className="tabular-nums"
                    style={{
                      fontSize: 12.5,
                      fontWeight: 700,
                      color: emoColor,
                    }}
                  >
                    {Math.round(peak.score)}%
                  </span>
                </div>
                <div
                  style={{
                    fontSize: 11.5,
                    color: '#9aa3b2',
                    marginTop: 4,
                    whiteSpace: 'nowrap',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                  }}
                >
                  {peak.note || `主导情绪: ${peak.dominant_emotion || emoName}`}
                </div>
              </div>

              <Play size={13} color="#E8C55A" style={{ flexShrink: 0 }} />
            </button>
          )
        })}
      </div>
    </div>
  )
}
