import type { FaceBox } from '../types'

const GOLD = '#E5C158'
const BADGE_BG = 'rgba(14, 16, 21, 0.90)'

function roundRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const radius = Math.min(r, w / 2, h / 2)
  ctx.beginPath()
  ctx.moveTo(x + radius, y)
  ctx.arcTo(x + w, y, x + w, y + h, radius)
  ctx.arcTo(x + w, y + h, x, y + h, radius)
  ctx.arcTo(x, y + h, x, y, radius)
  ctx.arcTo(x, y, x + w, y, radius)
  ctx.closePath()
}

export interface ReticleStyleOptions {
  showScore?: boolean
  badgeScale?: number
}

/**
 * Draws the BV1ADm2zrEPC gold circular reticle, 4 cardinal ticks, upper-right arrow,
 * and dark rounded dominant emotion badge (#1E222A + #E8C55A border).
 */
export function drawFaceReticle(
  ctx: CanvasRenderingContext2D,
  canvasW: number,
  canvasH: number,
  cxPx: number,
  cyPx: number,
  radiusPx: number,
  dominantEmotion: string,
  dominantScore: number,
  emotionColor: string,
  opts: ReticleStyleOptions = {}
) {
  const scale = opts.badgeScale ?? 1
  const r = Math.max(20, radiusPx)
  const strokeW = Math.max(1.6, Math.min(2.4, r * 0.032))

  ctx.save()

  // Subtle outer shadow glow for contrast against bright gameplay/video frames
  ctx.shadowColor = 'rgba(0, 0, 0, 0.55)'
  ctx.shadowBlur = 8

  // Main gold circle
  ctx.strokeStyle = GOLD
  ctx.lineWidth = strokeW
  ctx.beginPath()
  ctx.arc(cxPx, cyPx, r, 0, Math.PI * 2)
  ctx.stroke()

  // 4 cardinal crosshair ticks (N, S, E, W)
  const tickLen = Math.max(7, r * 0.22)
  const tickOffset = r * 0.88
  ctx.lineCap = 'round'
  const cardinals: Array<[number, number]> = [
    [0, -1],
    [0, 1],
    [-1, 0],
    [1, 0],
  ]
  for (const [dx, dy] of cardinals) {
    ctx.beginPath()
    ctx.moveTo(cxPx + dx * tickOffset, cyPx + dy * tickOffset)
    ctx.lineTo(cxPx + dx * (r + tickLen * 0.65), cyPx + dy * (r + tickLen * 0.65))
    ctx.stroke()
  }

  // Compute badge dimensions first so we can keep arrow + badge inside canvas bounds
  const fontSize = Math.round(Math.max(13, Math.min(20, 15 * scale)))
  ctx.font = `700 ${fontSize}px "PingFang SC", "Microsoft YaHei", "Noto Sans SC", sans-serif`
  const labelText = dominantEmotion || '专注'
  const scoreText = `${Math.round(dominantScore)}%`
  const labelWidth = ctx.measureText(labelText).width
  const scoreWidth = ctx.measureText(scoreText).width
  const padX = Math.round(12 * scale)
  const gap = Math.round(7 * scale)
  const badgeW = labelWidth + gap + scoreWidth + padX * 2
  const badgeH = Math.round(fontSize * 1.95)

  // Default upper-right (-42 deg), flip horizontally or vertically if near edges
  let dirX = 1
  let dirY = -1
  const arrowLen = Math.max(26, r * 0.55)
  const approxEndX = cxPx + Math.cos(-Math.PI / 4) * (r + arrowLen) + badgeW
  const approxEndY = cyPx + Math.sin(-Math.PI / 4) * (r + arrowLen) - badgeH * 0.6

  if (approxEndX > canvasW - 10) dirX = -1
  if (approxEndY < 10) dirY = 1

  const angle = Math.atan2(dirY * 0.78, dirX * 0.72)
  const startX = cxPx + Math.cos(angle) * (r + 3)
  const startY = cyPx + Math.sin(angle) * (r + 3)
  const tipX = cxPx + Math.cos(angle) * (r + arrowLen)
  const tipY = cyPx + Math.sin(angle) * (r + arrowLen)

  // Arrow shaft
  ctx.beginPath()
  ctx.moveTo(startX, startY)
  ctx.lineTo(tipX, tipY)
  ctx.stroke()

  // Arrowhead
  const headLen = Math.max(7, 8 * scale)
  const headAngle = Math.PI / 6
  ctx.fillStyle = GOLD
  ctx.beginPath()
  ctx.moveTo(tipX, tipY)
  ctx.lineTo(
    tipX - headLen * Math.cos(angle - headAngle),
    tipY - headLen * Math.sin(angle - headAngle)
  )
  ctx.lineTo(
    tipX - headLen * Math.cos(angle + headAngle),
    tipY - headLen * Math.sin(angle + headAngle)
  )
  ctx.closePath()
  ctx.fill()

  // Position badge right next to arrow tip, clamped to canvas
  let badgeX = dirX > 0 ? tipX + 4 : tipX - badgeW - 4
  let badgeY = dirY < 0 ? tipY - badgeH * 0.65 : tipY - badgeH * 0.35
  badgeX = Math.max(8, Math.min(canvasW - badgeW - 8, badgeX))
  badgeY = Math.max(8, Math.min(canvasH - badgeH - 8, badgeY))

  // Badge background & gold border
  ctx.shadowColor = 'rgba(0, 0, 0, 0.7)'
  ctx.shadowBlur = 12
  roundRectPath(ctx, badgeX, badgeY, badgeW, badgeH, 8)
  ctx.fillStyle = BADGE_BG
  ctx.fill()

  ctx.shadowBlur = 0
  ctx.lineWidth = 1.25
  ctx.strokeStyle = 'rgba(229, 193, 88, 0.85)'
  ctx.stroke()

  // Text: white emotion name + colored percentage
  ctx.textBaseline = 'middle'
  const textY = badgeY + badgeH / 2 + 0.5
  ctx.fillStyle = '#F1F3F5'
  ctx.fillText(labelText, badgeX + padX, textY)

  ctx.fillStyle = emotionColor || GOLD
  ctx.fillText(scoreText, badgeX + padX + labelWidth + gap, textY)

  ctx.restore()
}

/**
 * Draws a subtle corner-bracket tracking indicator on the main source video
 * when a dedicated zoomed facecam panel already displays the hero reticle.
 */
export function drawSubtleFaceBracket(
  ctx: CanvasRenderingContext2D,
  cxPx: number,
  cyPx: number,
  radiusPx: number
) {
  const half = Math.max(18, radiusPx * 0.92)
  const corner = Math.max(7, Math.min(14, half * 0.34))
  const left = cxPx - half
  const right = cxPx + half
  const top = cyPx - half
  const bottom = cyPx + half

  ctx.save()
  ctx.strokeStyle = 'rgba(229, 193, 88, 0.78)'
  ctx.lineWidth = 1.5
  ctx.lineCap = 'round'
  ctx.shadowColor = 'rgba(0, 0, 0, 0.65)'
  ctx.shadowBlur = 4

  // 4 L-shaped corner brackets
  ctx.beginPath()
  // Top-left
  ctx.moveTo(left, top + corner)
  ctx.lineTo(left, top)
  ctx.lineTo(left + corner, top)
  // Top-right
  ctx.moveTo(right - corner, top)
  ctx.lineTo(right, top)
  ctx.lineTo(right, top + corner)
  // Bottom-right
  ctx.moveTo(right, bottom - corner)
  ctx.lineTo(right, bottom)
  ctx.lineTo(right - corner, bottom)
  // Bottom-left
  ctx.moveTo(left + corner, bottom)
  ctx.lineTo(left, bottom)
  ctx.lineTo(left, bottom - corner)
  ctx.stroke()
  ctx.restore()
}

/**
 * Renders the synthetic demo stage (16:9 gameplay background + moving PIP facecam)
 * when no real video file is loaded yet.
 */
export function drawDemoSourceCanvas(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  timeSec: number,
  face: FaceBox | null,
  dominantEmotion: string,
  dominantScore: number,
  emotionColor: string
) {
  ctx.save()

  // Dark esports-like arena gradient backdrop
  const bg = ctx.createLinearGradient(0, 0, w, h)
  bg.addColorStop(0, '#0d1522')
  bg.addColorStop(0.5, '#121d2d')
  bg.addColorStop(1, '#0b1018')
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, w, h)

  // Subtle tactical grid + animated HUD rings representing gameplay footage
  ctx.strokeStyle = 'rgba(83, 190, 232, 0.08)'
  ctx.lineWidth = 1
  const step = Math.max(36, Math.round(w / 18))
  for (let x = 0; x < w; x += step) {
    ctx.beginPath()
    ctx.moveTo(x, 0)
    ctx.lineTo(x, h)
    ctx.stroke()
  }
  for (let y = 0; y < h; y += step) {
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(w, y)
    ctx.stroke()
  }

  // Animated center arena energy pulse
  const pulse = 0.5 + 0.5 * Math.sin(timeSec * 2.2)
  const rad = ctx.createRadialGradient(w * 0.5, h * 0.45, 10, w * 0.5, h * 0.45, w * 0.34)
  rad.addColorStop(0, `rgba(232, 197, 90, ${0.12 + pulse * 0.08})`)
  rad.addColorStop(0.5, 'rgba(76, 199, 170, 0.06)')
  rad.addColorStop(1, 'transparent')
  ctx.fillStyle = rad
  ctx.fillRect(0, 0, w, h)

  // Top demo watermark pill
  ctx.fillStyle = 'rgba(22, 23, 28, 0.86)'
  roundRectPath(ctx, 16, 14, 246, 30, 8)
  ctx.fill()
  ctx.strokeStyle = 'rgba(232, 197, 90, 0.4)'
  ctx.lineWidth = 1
  ctx.stroke()
  ctx.fillStyle = '#E8C55A'
  ctx.font = '600 12px "PingFang SC", "Microsoft YaHei", sans-serif'
  ctx.textBaseline = 'middle'
  ctx.fillText('DEMO 演示模式 · 模拟 BV1ADm2zrEPC', 28, 29)

  // Draw PIP facecam window based on face location
  if (face) {
    const pipW = w * 0.22
    const pipH = h * 0.34
    const pipX = Math.max(12, Math.min(w - pipW - 12, face.cx * w - pipW * 0.5))
    const pipY = Math.max(12, Math.min(h - pipH - 12, face.cy * h - pipH * 0.5))

    ctx.fillStyle = '#1b202b'
    roundRectPath(ctx, pipX, pipY, pipW, pipH, 8)
    ctx.fill()
    ctx.strokeStyle = 'rgba(255,255,255,0.22)'
    ctx.lineWidth = 1.5
    ctx.stroke()

    // Stylized speaker silhouette inside PIP
    const headX = face.cx * w
    const headY = face.cy * h
    const headR = Math.min(pipW, pipH) * 0.26

    // Shoulders
    ctx.fillStyle = '#2d3748'
    ctx.beginPath()
    ctx.ellipse(headX, pipY + pipH * 0.92, headR * 1.55, headR * 0.95, 0, Math.PI, 0)
    ctx.fill()

    // Head
    ctx.fillStyle = '#d7b59a'
    ctx.beginPath()
    ctx.arc(headX, headY, headR, 0, Math.PI * 2)
    ctx.fill()

    // Headset band
    ctx.strokeStyle = '#384354'
    ctx.lineWidth = Math.max(3, headR * 0.16)
    ctx.beginPath()
    ctx.arc(headX, headY, headR * 1.04, Math.PI * 1.08, Math.PI * -0.08)
    ctx.stroke()

    // Eyes & expressive brow
    ctx.fillStyle = '#1d222b'
    ctx.beginPath()
    ctx.arc(headX - headR * 0.32, headY - headR * 0.08, headR * 0.09, 0, Math.PI * 2)
    ctx.arc(headX + headR * 0.32, headY - headR * 0.08, headR * 0.09, 0, Math.PI * 2)
    ctx.fill()

    // Mouth expression shifts slightly with emotion
    ctx.strokeStyle = '#5a352c'
    ctx.lineWidth = Math.max(2, headR * 0.08)
    ctx.beginPath()
    if (dominantEmotion === '愤怒' || dominantEmotion === '激动') {
      ctx.ellipse(headX, headY + headR * 0.36, headR * 0.24, headR * 0.16, 0, 0, Math.PI * 2)
    } else if (dominantEmotion === '戏谑' || dominantEmotion === '苦笑') {
      ctx.arc(headX, headY + headR * 0.22, headR * 0.28, 0.2, Math.PI - 0.35)
    } else {
      ctx.moveTo(headX - headR * 0.22, headY + headR * 0.34)
      ctx.lineTo(headX + headR * 0.22, headY + headR * 0.34)
    }
    ctx.stroke()

    drawFaceReticle(
      ctx,
      w,
      h,
      face.cx * w,
      face.cy * h,
      Math.max(face.radius * Math.min(w, h), headR * 1.35),
      dominantEmotion,
      dominantScore,
      emotionColor,
      { badgeScale: 0.95 }
    )
  }

  ctx.restore()
}

/**
 * Draws the zoomed speaker facecam panel (used in landscape_bottom right panel,
 * portrait_side top-right panel, and vertical_3panel top panel).
 */
export function drawZoomedFacecamPanel(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  videoEl: HTMLVideoElement | null,
  face: FaceBox | null,
  timeSec: number,
  dominantEmotion: string,
  dominantScore: number,
  emotionColor: string,
  isDemo: boolean
) {
  ctx.save()
  ctx.fillStyle = '#12151b'
  ctx.fillRect(0, 0, w, h)

  if (!face) {
    ctx.fillStyle = '#6c7585'
    ctx.font = '500 13px "PingFang SC", "Microsoft YaHei", sans-serif'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText('当前帧未检测到人脸目标', w / 2, h / 2)
    ctx.restore()
    return
  }

  if (!isDemo && videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
    const vw = videoEl.videoWidth
    const vh = videoEl.videoHeight
    const targetAspect = w / h

    // Crop around face with comfortable framing (~2.8x radius)
    const cropHNorm = Math.min(0.85, Math.max(0.24, face.radius * 3.8))
    let cropH = cropHNorm * vh
    let cropW = cropH * targetAspect
    if (cropW > vw) {
      cropW = vw
      cropH = cropW / targetAspect
    }

    // Offset center slightly left so upper-right badge fits cleanly
    const centerX = face.cx * vw + cropW * 0.06
    const centerY = face.cy * vh - cropH * 0.04
    const sx = Math.max(0, Math.min(vw - cropW, centerX - cropW / 2))
    const sy = Math.max(0, Math.min(vh - cropH, centerY - cropH / 2))

    ctx.drawImage(videoEl, sx, sy, cropW, cropH, 0, 0, w, h)

    const mappedCx = ((face.cx * vw - sx) / cropW) * w
    const mappedCy = ((face.cy * vh - sy) / cropH) * h
    const mappedR = ((face.radius * Math.min(vw, vh)) / cropH) * h * 0.96

    drawFaceReticle(
      ctx,
      w,
      h,
      mappedCx,
      mappedCy,
      Math.max(26, Math.min(Math.min(w, h) * 0.29, mappedR)),
      dominantEmotion,
      dominantScore,
      emotionColor,
      { badgeScale: 0.96 }
    )
  } else {
    // Stylized zoomed facecam in Demo mode
    const cx = w * 0.44
    const cy = h * 0.56 + Math.sin(timeSec * 2.1) * 2
    const headR = Math.min(w, h) * 0.24

    const bg = ctx.createRadialGradient(cx, cy, headR * 0.3, cx, cy, Math.max(w, h) * 0.75)
    bg.addColorStop(0, '#222836')
    bg.addColorStop(1, '#12151b')
    ctx.fillStyle = bg
    ctx.fillRect(0, 0, w, h)

    // Shoulders
    ctx.fillStyle = '#2d3748'
    ctx.beginPath()
    ctx.ellipse(cx, h * 0.98, headR * 1.65, headR * 0.95, 0, Math.PI, 0)
    ctx.fill()

    // Head
    ctx.fillStyle = '#d7b59a'
    ctx.beginPath()
    ctx.arc(cx, cy, headR, 0, Math.PI * 2)
    ctx.fill()

    // Headset
    ctx.strokeStyle = '#3c485c'
    ctx.lineWidth = Math.max(4, headR * 0.14)
    ctx.beginPath()
    ctx.arc(cx, cy, headR * 1.05, Math.PI * 1.08, Math.PI * -0.08)
    ctx.stroke()

    // Eyes
    ctx.fillStyle = '#1b2029'
    ctx.beginPath()
    ctx.arc(cx - headR * 0.32, cy - headR * 0.08, headR * 0.09, 0, Math.PI * 2)
    ctx.arc(cx + headR * 0.32, cy - headR * 0.08, headR * 0.09, 0, Math.PI * 2)
    ctx.fill()

    // Expression mouth
    ctx.strokeStyle = '#5a352c'
    ctx.lineWidth = Math.max(2.5, headR * 0.08)
    ctx.beginPath()
    if (dominantEmotion === '愤怒' || dominantEmotion === '激动') {
      ctx.ellipse(cx, cy + headR * 0.38, headR * 0.25, headR * 0.16, 0, 0, Math.PI * 2)
    } else if (dominantEmotion === '戏谑' || dominantEmotion === '苦笑') {
      ctx.arc(cx, cy + headR * 0.24, headR * 0.28, 0.2, Math.PI - 0.35)
    } else {
      ctx.moveTo(cx - headR * 0.22, cy + headR * 0.34)
      ctx.lineTo(cx + headR * 0.22, cy + headR * 0.34)
    }
    ctx.stroke()

    drawFaceReticle(
      ctx,
      w,
      h,
      cx,
      cy,
      headR * 1.28,
      dominantEmotion,
      dominantScore,
      emotionColor,
      { badgeScale: 1.0 }
    )
  }

  ctx.restore()
}
