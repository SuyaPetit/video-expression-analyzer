import { DEFAULT_DEMO_SOURCE_PATH, DEFAULT_EMOTIONS, EMOTION_COLOR_MAP } from '../constants'
import type {
  AnalysisResult,
  EmotionFrame,
  EmotionSpec,
  LayoutMode,
  ResolvedLayoutMode,
  TopEmotionItem,
} from '../types'

export function resolveLayoutMode(
  layoutMode: LayoutMode,
  width: number,
  height: number
): ResolvedLayoutMode {
  if (layoutMode !== 'auto') return layoutMode
  return height > width ? 'portrait_side' : 'landscape_bottom'
}

/**
 * Format seconds into mm:ss or mm:ss.d
 */
export function formatTime(seconds: number, withTenths = false): string {
  const safe = Number.isFinite(seconds) && seconds >= 0 ? seconds : 0
  const mins = Math.floor(safe / 60)
  const secs = Math.floor(safe % 60)
  const tenths = Math.floor((safe % 1) * 10)
  const base = `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
  return withTenths ? `${base}.${tenths}` : base
}

/**
 * Largest-remainder rounding so integer percentages always sum to 100.
 */
export function normalizeToIntegerSum100(
  entries: Array<{ name: string; color: string; raw: number }>
): TopEmotionItem[] {
  if (entries.length === 0) return []
  const sum = entries.reduce((acc, item) => acc + Math.max(0, item.raw), 0)
  if (sum <= 0) {
    const base = Math.floor(100 / entries.length)
    let rem = 100 - base * entries.length
    return entries.map((e) => ({
      name: e.name,
      color: e.color,
      score: base + (rem-- > 0 ? 1 : 0),
    }))
  }

  const scaled = entries.map((e, idx) => {
    const exact = (Math.max(0, e.raw) / sum) * 100
    const floor = Math.floor(exact)
    return {
      idx,
      name: e.name,
      color: e.color,
      floor,
      remainder: exact - floor,
    }
  })

  let diff = 100 - scaled.reduce((acc, s) => acc + s.floor, 0)
  const sortedByRem = [...scaled].sort((a, b) => b.remainder - a.remainder)
  for (let i = 0; i < sortedByRem.length && diff > 0; i++) {
    sortedByRem[i].floor += 1
    diff -= 1
  }

  return scaled.map((s) => ({
    name: s.name,
    color: s.color,
    score: s.floor,
  }))
}

/**
 * Compute Top-4 emotions whose integer percentages strictly sum to 100%.
 */
export function computeTop4Sum100(
  emotionsMap: Record<string, number>,
  palette: EmotionSpec[] = DEFAULT_EMOTIONS
): TopEmotionItem[] {
  const colorByName = new Map(palette.map((e) => [e.name, e.color]))
  const ranked = Object.entries(emotionsMap)
    .map(([name, val]) => ({
      name,
      color: colorByName.get(name) ?? EMOTION_COLOR_MAP[name] ?? '#8A8CF2',
      raw: Number(val) || 0,
    }))
    .sort((a, b) => b.raw - a.raw)
    .slice(0, 4)

  return normalizeToIntegerSum100(ranked)
}

/**
 * Find the interpolated/nearest frame at a given playback timestamp.
 */
export function sampleFrameAtTime(
  frames: EmotionFrame[],
  timeSec: number,
  palette: EmotionSpec[] = DEFAULT_EMOTIONS
): EmotionFrame | null {
  if (!frames || frames.length === 0) return null
  if (frames.length === 1) return frames[0]

  if (timeSec <= frames[0].time_sec) return frames[0]
  if (timeSec >= frames[frames.length - 1].time_sec) return frames[frames.length - 1]

  // Binary search for bracketing frames
  let lo = 0
  let hi = frames.length - 1
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1
    if (frames[mid].time_sec <= timeSec) lo = mid
    else hi = mid
  }

  const f0 = frames[lo]
  const f1 = frames[hi]
  const span = Math.max(1e-6, f1.time_sec - f0.time_sec)
  const alpha = Math.min(1, Math.max(0, (timeSec - f0.time_sec) / span))

  // Smoothly interpolate face box & emotions for silky 60fps reticle tracking
  const interpEmotions: Record<string, number> = {}
  const keys = new Set([
    ...palette.map((p) => p.name),
    ...Object.keys(f0.emotions),
    ...Object.keys(f1.emotions),
  ])
  let total = 0
  for (const key of keys) {
    const v = (f0.emotions[key] ?? 0) * (1 - alpha) + (f1.emotions[key] ?? 0) * alpha
    interpEmotions[key] = v
    total += v
  }
  if (total > 0) {
    for (const key of keys) {
      interpEmotions[key] = (interpEmotions[key] / total) * 100
    }
  }

  let face = alpha < 0.5 ? f0.face : f1.face
  if (f0.face && f1.face) {
    face = {
      x: f0.face.x * (1 - alpha) + f1.face.x * alpha,
      y: f0.face.y * (1 - alpha) + f1.face.y * alpha,
      w: f0.face.w * (1 - alpha) + f1.face.w * alpha,
      h: f0.face.h * (1 - alpha) + f1.face.h * alpha,
      cx: f0.face.cx * (1 - alpha) + f1.face.cx * alpha,
      cy: f0.face.cy * (1 - alpha) + f1.face.cy * alpha,
      radius: f0.face.radius * (1 - alpha) + f1.face.radius * alpha,
      confidence: f0.face.confidence * (1 - alpha) + f1.face.confidence * alpha,
    }
  }

  const top4 = computeTop4Sum100(interpEmotions, palette)
  const dominant = top4[0] ?? {
    name: f0.dominant_emotion,
    color: EMOTION_COLOR_MAP[f0.dominant_emotion] ?? '#4CC7AA',
    score: Math.round(f0.dominant_score),
  }

  // Keep raw dominant score rounded from full distribution for badge accuracy
  const sortedFull = Object.entries(interpEmotions).sort((a, b) => b[1] - a[1])
  const domName = sortedFull[0]?.[0] ?? dominant.name
  const domScore = Math.round(sortedFull[0]?.[1] ?? dominant.score)

  const nearest = alpha < 0.5 ? f0 : f1

  return {
    time_sec: timeSec,
    frame_index: nearest.frame_index,
    face,
    emotions: interpEmotions,
    dominant_emotion: domName,
    dominant_score: domScore,
    top4,
    note: nearest.note,
  }
}

/**
 * Generates an interactive BV1ADm2zrEPC-inspired demo AnalysisResult
 * so the studio is immediately playable & inspectable even before running a job.
 */
export function createDemoAnalysisResult(): AnalysisResult {
  const duration = 36
  const sampleFps = 2
  const totalFrames = duration * sampleFps
  const frames: EmotionFrame[] = []

  const scenes: Array<{
    end: number
    weights: Record<string, number>
    note: string
    pipSide: 'right' | 'left'
  }> = [
    {
      end: 8,
      weights: { 专注: 56, 认真: 19, 平静: 13, 疑惑: 6, 急躁: 3, 激动: 1, 愤怒: 0.5, 戏谑: 0.5, 苦笑: 0.5, 无奈: 0.5 },
      note: '开局专注对线，眼神紧盯屏幕',
      pipSide: 'right',
    },
    {
      end: 15,
      weights: { 愤怒: 66, 激动: 17, 急躁: 11, 疑惑: 3, 无奈: 1, 苦笑: 0.5, 戏谑: 0.5, 专注: 0.5, 认真: 0.3, 平静: 0.2 },
      note: '团战失利情绪爆发，连续高声吐槽',
      pipSide: 'right',
    },
    {
      end: 22,
      weights: { 戏谑: 55, 苦笑: 21, 激动: 12, 无奈: 6, 疑惑: 2, 专注: 1.5, 平静: 1, 认真: 0.5, 急躁: 0.5, 愤怒: 0.5 },
      note: '镜头切到左下角画中画，开始调侃整活',
      pipSide: 'left',
    },
    {
      end: 29,
      weights: { 苦笑: 54, 无奈: 22, 疑惑: 11, 戏谑: 6, 平静: 3, 认真: 1.5, 专注: 1, 急躁: 0.5, 激动: 0.5, 愤怒: 0.5 },
      note: '复盘失误瞬间，露出标志性苦笑与摊手',
      pipSide: 'left',
    },
    {
      end: 36,
      weights: { 平静: 63, 专注: 18, 认真: 10, 无奈: 4, 戏谑: 2, 苦笑: 1, 疑惑: 0.8, 急躁: 0.5, 激动: 0.4, 愤怒: 0.3 },
      note: '喝水休息恢复平静，情绪曲线趋于稳定',
      pipSide: 'left',
    },
  ]

  for (let i = 0; i <= totalFrames; i++) {
    const t = Number((i / sampleFps).toFixed(2))
    const sceneIdx = scenes.findIndex((s) => t <= s.end)
    const scene = scenes[sceneIdx === -1 ? scenes.length - 1 : sceneIdx]
    const prevScene = scenes[Math.max(0, sceneIdx - 1)]

    // Smooth transition near scene boundaries
    const emotions: Record<string, number> = {}
    let sum = 0
    for (const spec of DEFAULT_EMOTIONS) {
      const base = scene.weights[spec.name] ?? 0.5
      const wobble = Math.sin(t * 1.9 + spec.name.charCodeAt(0) * 0.37) * (base > 10 ? 3.2 : 0.6)
      const prevBase = prevScene.weights[spec.name] ?? 0.5
      const localBlend = sceneIdx > 0 && t - prevScene.end < 1.5 ? (t - prevScene.end) / 1.5 : 1
      const val = Math.max(0.2, prevBase * (1 - localBlend) + base * localBlend + wobble)
      emotions[spec.name] = val
      sum += val
    }
    for (const spec of DEFAULT_EMOTIONS) {
      emotions[spec.name] = Number(((emotions[spec.name] / sum) * 100).toFixed(2))
    }

    const top4 = computeTop4Sum100(emotions, DEFAULT_EMOTIONS)
    const sorted = Object.entries(emotions).sort((a, b) => b[1] - a[1])
    const domName = sorted[0][0]
    const domScore = Number(sorted[0][1].toFixed(1))

    const isLeft = scene.pipSide === 'left'
    const baseCx = isLeft ? 0.145 : 0.855
    const baseCy = 0.76
    const jitterX = Math.sin(t * 1.6) * 0.008
    const jitterY = Math.cos(t * 2.1) * 0.007
    const cx = baseCx + jitterX
    const cy = baseCy + jitterY
    const radius = 0.068

    frames.push({
      time_sec: t,
      frame_index: i,
      face: {
        x: cx - radius,
        y: cy - radius * 1.35,
        w: radius * 2,
        h: radius * 2.7,
        cx,
        cy,
        radius,
        confidence: 0.96,
      },
      emotions,
      dominant_emotion: domName,
      dominant_score: domScore,
      top4,
      note: scene.note,
    })
  }

  return {
    job_id: 'demo-bv1adm2zrepc',
    source_path: DEFAULT_DEMO_SOURCE_PATH,
    duration_sec: duration,
    fps: 30,
    width: 1920,
    height: 1080,
    backend: 'demo-simulator',
    emotions: DEFAULT_EMOTIONS,
    frames,
    transcript: [
      { start: 0, end: 8, text: '先稳住这波兵线，注意对面打野位置…' },
      { start: 8, end: 15, text: '这波怎么能直接上去送啊？！我人晕了！' },
      { start: 15, end: 22, text: '好好好，这么玩是吧，直接切换左下角机位给兄弟们整一个。' },
      { start: 22, end: 29, text: '算了算了，这把只能说确实有点离谱，苦笑一下。' },
      { start: 29, end: 36, text: '喝口水冷静一下，2:59 这里最舒服。' },
    ],
    summary: {
      dominant_emotion: '愤怒',
      total_frames: frames.length,
      detected_faces: frames.length,
      average_emotions: {
        专注: 17.5,
        愤怒: 14.8,
        平静: 14.2,
        戏谑: 13.6,
        苦笑: 12.4,
        认真: 8.1,
        无奈: 7.5,
        激动: 5.9,
        急躁: 3.4,
        疑惑: 2.6,
      },
    },
    created_at: new Date().toISOString(),
  }
}
