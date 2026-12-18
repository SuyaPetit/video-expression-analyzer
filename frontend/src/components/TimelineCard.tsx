import React, { useEffect, useMemo, useRef, useState } from 'react'
import * as echarts from 'echarts'
import { Activity, Clock } from 'lucide-react'
import { DEFAULT_EMOTIONS } from '../constants'
import { computeTop4Sum100, formatTime } from '../utils/emotionUtils'
import type { EmotionFrame, EmotionSpec } from '../types'

interface TimelineCardProps {
  frames: EmotionFrame[]
  emotions: EmotionSpec[]
  currentTime: number
  duration: number
  currentFrame: EmotionFrame | null
  onSeek: (timeSec: number) => void
  compact?: boolean
  growWithPlayhead?: boolean
  heightPx?: number
}

export const TimelineCard: React.FC<TimelineCardProps> = ({
  frames,
  emotions,
  currentTime,
  duration,
  currentFrame,
  onSeek,
  compact = false,
  growWithPlayhead = false,
  heightPx = 250,
}) => {
  const chartContainerRef = useRef<HTMLDivElement | null>(null)
  const chartInstanceRef = useRef<echarts.ECharts | null>(null)
  const [growingToggle, setGrowingToggle] = useState<boolean>(growWithPlayhead)

  useEffect(() => {
    setGrowingToggle(growWithPlayhead)
  }, [growWithPlayhead])

  const palette = emotions && emotions.length > 0 ? emotions : DEFAULT_EMOTIONS

  const top4 = useMemo(() => {
    if (currentFrame?.emotions) {
      return computeTop4Sum100(currentFrame.emotions, palette)
    }
    if (currentFrame?.top4 && currentFrame.top4.length > 0) {
      return currentFrame.top4
    }
    return computeTop4Sum100(
      Object.fromEntries(palette.map((p, i) => [p.name, i === 0 ? 40 : 6.6])),
      palette
    )
  }, [currentFrame, palette])

  // Determine frames shown in the chart (either full timeline or growing 0 -> currentTime)
  const visibleFrames = useMemo(() => {
    if (!frames || frames.length === 0) return []
    if (!growingToggle) return frames
    const filtered = frames.filter((f) => f.time_sec <= currentTime + 0.05)
    if (filtered.length >= 2) return filtered
    return frames.slice(0, Math.min(2, frames.length))
  }, [frames, growingToggle, currentTime])

  const maxTimeAxis = useMemo(() => {
    if (growingToggle) {
      return Math.max(0.5, currentTime, visibleFrames[visibleFrames.length - 1]?.time_sec ?? 0.5)
    }
    return Math.max(duration || 1, frames[frames.length - 1]?.time_sec ?? 1)
  }, [growingToggle, currentTime, duration, frames, visibleFrames])

  // Initialize ECharts instance
  useEffect(() => {
    const el = chartContainerRef.current
    if (!el) return

    const chart = echarts.init(el, undefined, { renderer: 'canvas' })
    chartInstanceRef.current = chart

    const ro = new ResizeObserver(() => {
      chart.resize()
    })
    ro.observe(el)

    return () => {
      ro.disconnect()
      chart.dispose()
      chartInstanceRef.current = null
    }
  }, [])

  // Click-to-seek on ECharts plot area
  useEffect(() => {
    const chart = chartInstanceRef.current
    if (!chart) return

    const zr = chart.getZr()
    const handleClick = (params: { offsetX: number; offsetY: number }) => {
      const pointInPixel = [params.offsetX, params.offsetY]
      if (!chart.containPixel('grid', pointInPixel)) return
      const coord = chart.convertFromPixel({ seriesIndex: 0 }, pointInPixel)
      if (Array.isArray(coord) && Number.isFinite(coord[0])) {
        const clamped = Math.max(0, Math.min(duration || maxTimeAxis, coord[0]))
        onSeek(clamped)
      }
    }

    zr.on('click', handleClick)
    return () => {
      zr.off('click', handleClick)
    }
  }, [duration, maxTimeAxis, onSeek])

  // Update chart option whenever frames, palette, or playhead changes
  useEffect(() => {
    const chart = chartInstanceRef.current
    if (!chart) return

    // Downsample to ~300 points for a clean, smooth strata look and silky playhead
    let plotFrames = visibleFrames
    if (visibleFrames.length > 300) {
      const step = Math.ceil(visibleFrames.length / 300)
      plotFrames = visibleFrames.filter((_, idx) => idx % step === 0 || idx === visibleFrames.length - 1)
    }

    const playheadX = growingToggle
      ? visibleFrames[visibleFrames.length - 1]?.time_sec ?? currentTime
      : Math.max(0, Math.min(maxTimeAxis, currentTime))

    // Manually compute cumulative 100% strata (ECharts native stacking on a value x-axis
    // fills every band down to 0, letting the top band cover everything).
    const cumulative: number[][] = plotFrames.map((f) => {
      const vals = palette.map((emo) => Math.max(0, f.emotions?.[emo.name] ?? 0))
      const total = vals.reduce((a, b) => a + b, 0) || 1
      let acc = 0
      return vals.map((v) => {
        acc += (v / total) * 100
        return acc
      })
    })

    const series: echarts.SeriesOption[] = palette.map((emo, idx) => {
      const dataPoints = plotFrames.map((f, fi) => {
        const raw = f.emotions?.[emo.name] ?? 0
        return [
          Number(f.time_sec.toFixed(2)),
          Number(Math.min(100, cumulative[fi][idx]).toFixed(2)),
          Number(raw.toFixed(2)),
        ]
      })

      const baseSeries: echarts.SeriesOption = {
        name: emo.name,
        type: 'line',
        smooth: 0.3,
        showSymbol: false,
        symbol: 'none',
        z: 2 + (palette.length - idx),
        encode: { x: 0, y: 1 },
        lineStyle: {
          width: 0,
        },
        areaStyle: {
          color: emo.color,
          opacity: 1,
          origin: 'start',
        },
        itemStyle: {
          color: emo.color,
        },
        emphasis: {
          disabled: true,
        },
        data: dataPoints,
      }

      // Attach white vertical playhead line + top/bottom circle markers to the first series
      if (idx === 0) {
        baseSeries.markLine = {
          silent: true,
          symbol: ['circle', 'circle'],
          symbolSize: [7, 7],
          animation: false,
          lineStyle: {
            color: '#FFFFFF',
            width: 1.8,
            type: 'solid',
            shadowBlur: 6,
            shadowColor: 'rgba(255, 255, 255, 0.5)',
          },
          label: { show: false },
          data: [{ xAxis: Number(playheadX.toFixed(2)) }],
        }
      }

      return baseSeries
    })

    // Add invisible top scatter marker to ensure white endpoint dot at 100% + 0% like BV1ADm2zrEPC
    series.push({
      name: '_playhead_dots',
      type: 'scatter',
      silent: true,
      animation: false,
      z: 20,
      symbol: 'circle',
      symbolSize: 8,
      itemStyle: {
        color: '#FFFFFF',
        borderColor: '#0F1115',
        borderWidth: 1.5,
      },
      data: [
        [Number(playheadX.toFixed(2)), 0],
        [Number(playheadX.toFixed(2)), 100],
      ],
      tooltip: { show: false },
    })

    const option: echarts.EChartsOption = {
      animation: false,
      backgroundColor: 'transparent',
      grid: {
        left: compact ? 38 : 44,
        right: 14,
        top: 12,
        bottom: compact ? 22 : 26,
      },
      tooltip: {
        trigger: 'axis',
        confine: true,
        backgroundColor: 'rgba(22, 23, 28, 0.96)',
        borderColor: 'rgba(232, 197, 90, 0.45)',
        borderWidth: 1,
        textStyle: {
          color: '#F1F3F5',
          fontSize: 12,
          fontFamily: '"PingFang SC", "Microsoft YaHei", sans-serif',
        },
        axisPointer: {
          type: 'line',
          lineStyle: {
            color: 'rgba(232, 197, 90, 0.65)',
            width: 1,
            type: 'dashed',
          },
        },
        formatter: (params: unknown) => {
          const items = Array.isArray(params) ? params : []
          if (items.length === 0) return ''
          const firstVal = items[0]?.value
          const t = Array.isArray(firstVal) ? Number(firstVal[0]) : 0

          const ranked = items
            .filter((it) => it.seriesName && !String(it.seriesName).startsWith('_'))
            .map((it) => ({
              name: String(it.seriesName),
              color: String(it.color),
              val: Array.isArray(it.value) ? Number(it.value[2] ?? it.value[1]) : 0,
            }))
            .sort((a, b) => b.val - a.val)
            .slice(0, 6)

          const rows = ranked
            .map(
              (r) =>
                `<div style="display:flex;align-items:center;justify-content:space-between;gap:14px;line-height:1.55;">
                  <span style="display:flex;align-items:center;gap:6px;">
                    <span style="width:8px;height:8px;border-radius:50%;background:${r.color};display:inline-block;"></span>
                    <span>${r.name}</span>
                  </span>
                  <span style="font-weight:700;color:${r.color};font-variant-numeric:tabular-nums;">${r.val.toFixed(1)}%</span>
                </div>`
            )
            .join('')

          return `<div style="min-width:150px;">
            <div style="font-weight:700;color:#E8C55A;margin-bottom:5px;border-bottom:1px solid rgba(255,255,255,0.08);padding-bottom:4px;">
              时间点 ${formatTime(t, true)} <span style="color:#9aa3b2;font-weight:400;font-size:11px;">(点击跳转)</span>
            </div>
            ${rows}
          </div>`
        },
      },
      xAxis: {
        type: 'value',
        min: 0,
        max: Number(maxTimeAxis.toFixed(2)),
        axisLine: { lineStyle: { color: 'rgba(255,255,255,0.12)' } },
        axisTick: { show: false },
        splitLine: { show: false },
        axisLabel: {
          color: '#7f8999',
          fontSize: 10.5,
          formatter: (val: number) => formatTime(val, false),
        },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 100,
        interval: 25,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: {
          lineStyle: {
            color: 'rgba(255, 255, 255, 0.08)',
            type: 'dashed',
          },
        },
        axisLabel: {
          color: '#7f8999',
          fontSize: 10.5,
          formatter: '{value}%',
        },
      },
      series,
    }

    chart.setOption(option, { notMerge: true, lazyUpdate: false })
  }, [visibleFrames, palette, currentTime, maxTimeAxis, growingToggle, compact])

  return (
    <div
      className="card-surface"
      style={{
        padding: compact ? '10px 12px 8px' : '12px 14px 10px',
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
        backgroundColor: '#0E1015',
      }}
    >
      {/* Top-4 Live Ticker Row */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', minWidth: 0 }}>
          <div
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 5,
              color: '#8F98A8',
              fontSize: 11.5,
              fontWeight: 500,
              flexShrink: 0,
            }}
          >
            <Activity size={13} color="#E5C158" />
            <span>实时情绪</span>
          </div>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: compact ? 6 : 8,
              flexWrap: 'wrap',
            }}
          >
            {top4.map((item) => (
              <div
                key={item.name}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: compact ? '2px 7px' : '3px 9px',
                  borderRadius: 7,
                  background: 'rgba(255, 255, 255, 0.035)',
                  border: '1px solid rgba(255, 255, 255, 0.06)',
                  fontSize: compact ? 11.5 : 12.5,
                }}
              >
                <span
                  style={{
                    width: 7,
                    height: 7,
                    borderRadius: '50%',
                    backgroundColor: item.color,
                    display: 'inline-block',
                  }}
                />
                <span style={{ color: '#D6DBE4', fontWeight: 500 }}>{item.name}</span>
                <span
                  className="tabular-nums"
                  style={{ color: item.color, fontWeight: 700, fontFamily: 'var(--font-mono)' }}
                >
                  {Math.round(item.score)}%
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Chart mode toggle */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button
            type="button"
            className={`btn ${growingToggle ? 'btn-ghost-gold' : 'btn-subtle'}`}
            style={{ padding: '4px 9px', fontSize: 11.5 }}
            onClick={() => setGrowingToggle((v) => !v)}
            title="切换全片时间轴 vs 随播放进度向左生长的实时曲线"
          >
            <Clock size={12} />
            <span>{growingToggle ? '实时生长' : '全片时间轴'}</span>
          </button>
        </div>
      </div>

      {/* ECharts 100% Stacked Area Chart */}
      <div
        ref={chartContainerRef}
        style={{
          width: '100%',
          height: heightPx,
          cursor: 'pointer',
        }}
      />

      {/* Compact 10-emotion Legend Strip */}
      {!compact && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            flexWrap: 'wrap',
            paddingTop: 4,
            borderTop: '1px solid rgba(255,255,255,0.05)',
            fontSize: 11,
            color: '#AAB2C0',
          }}
        >
          {palette.map((emo) => (
            <span
              key={emo.name}
              style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
              title={emo.description}
            >
              <span
                style={{
                  width: 8,
                  height: 8,
                  borderRadius: 2,
                  backgroundColor: emo.color,
                  display: 'inline-block',
                }}
              />
              <span>{emo.name}</span>
            </span>
          ))}
          <span style={{ marginLeft: 'auto', color: '#7A8394' }}>
            点击曲线任意位置可精准跳转时间戳
          </span>
        </div>
      )}
    </div>
  )
}
