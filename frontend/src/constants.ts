import type { EmotionSpec, LayoutMode } from './types'

export const LAYOUT_OPTIONS: Array<{
  value: LayoutMode
  label: string
  shortLabel: string
  dimensions: string
  description: string
}> = [
  {
    value: 'auto',
    label: '自动适配 (Auto)',
    shortLabel: '自动适配',
    dimensions: '自适应',
    description: '横屏视频自动使用底栏布局，竖屏视频自动使用左右侧栏布局',
  },
  {
    value: 'landscape_bottom',
    label: '横屏底栏 (1920×1080)',
    shortLabel: '横屏底栏',
    dimensions: '1920×1080',
    description: '左上原视频 + 右上放大特写 + 底部 Top-4 与 100% 堆叠情绪曲线',
  },
  {
    value: 'portrait_side',
    label: '竖屏侧栏 (1920×1080)',
    shortLabel: '竖屏侧栏',
    dimensions: '1920×1080',
    description: '左侧完整竖屏原片 + 右上人脸特写圆框 + 右下情绪曲线面板',
  },
  {
    value: 'portrait_bottom',
    label: '竖屏底栏 (1080×1920)',
    shortLabel: '竖屏底栏',
    dimensions: '1080×1920',
    description: '上方竖屏原片（直接叠加金色圆框）+ 下方情绪曲线面板',
  },
  {
    value: 'vertical_3panel',
    label: '竖屏三联 (884×1920)',
    shortLabel: '竖屏三联',
    dimensions: '884×1920',
    description: '复刻 BV1ADm2zrEPC：顶部特写圆框 + 中部完整原片 + 底部情绪曲线',
  },
]

export const DEFAULT_EMOTIONS: EmotionSpec[] = [
  { name: '愤怒', color: '#F25757', description: '情绪激动、生气、怒斥或强攻击性表情' },
  { name: '急躁', color: '#F79D45', description: '语速急促、不耐烦、焦躁或频繁动作' },
  { name: '激动', color: '#F8D056', description: '高能量亢奋、大笑、惊呼或高光情绪爆发' },
  { name: '疑惑', color: '#8A8CF2', description: '皱眉、歪头、凝视、不解或质疑神态' },
  { name: '戏谑', color: '#B48CE8', description: '调侃、整活、反讽或带笑意地吐槽' },
  { name: '苦笑', color: '#E87BB5', description: '无奈发笑、尴尬赔笑或破防后的自嘲' },
  { name: '专注', color: '#4CC7AA', description: '紧盯屏幕、凝神操作或稳定输出状态' },
  { name: '平静', color: '#78D895', description: '面部舒缓、低波动、平和日常状态' },
  { name: '认真', color: '#53BEE8', description: '严肃讲解、分析复盘或郑重表态' },
  { name: '无奈', color: '#8AC4F2', description: '摊手、叹气、无语或无力感' },
]

export const EMOTION_COLOR_MAP: Record<string, string> = Object.fromEntries(
  DEFAULT_EMOTIONS.map((e) => [e.name, e.color])
)

export const BACKEND_OPTIONS = [
  {
    value: 'local' as const,
    label: 'local · 本地 CPU 零密钥',
    hint: 'OpenCV 人脸跟踪 + 音频能量 + 本地表情启发式推理，无需 API Key',
  },
  {
    value: 'openai_compat' as const,
    label: 'openai_compat · OpenAI / Qwen-VL / Ollama',
    hint: '支持 GPT-4o / Qwen2.5-VL / 通义千问 / 豆包 / vLLM / Ollama 多模态接口',
  },
  {
    value: 'anthropic' as const,
    label: 'anthropic · Claude Multimodal',
    hint: '使用 Anthropic Claude Messages API 进行图像序列 + 字幕联合推理',
  },
  {
    value: 'gemini' as const,
    label: 'gemini · Google Gemini',
    hint: '使用 Gemini generateContent API 进行多模态微表情序列分析',
  },
]

export const DEFAULT_DEMO_SOURCE_PATH =
  'C:\\Users\\T1825\\Downloads\\让 GPT 6.3 看电棍 - 1080P 高清 - 30fps - H.264.mp4'

export const FALLBACK_MCP_CONFIG = {
  mcpServers: {
    'video-expression-analyzer': {
      command:
        'C:\\Users\\T1825\\.gemini\\antigravity\\scratch\\video-expression-analyzer\\.venv\\Scripts\\python.exe',
      args: ['-m', 'vea', 'mcp', '--transport', 'stdio'],
      env: {},
    },
  },
}

export const AGENT_TOOL_PRESETS: Array<{
  name: string
  label: string
  args: Record<string, unknown>
}> = [
  {
    name: 'list_jobs',
    label: 'list_jobs · 列出历史任务',
    args: {},
  },
  {
    name: 'query_emotion_peaks',
    label: 'query_emotion_peaks · 查询高光片段',
    args: { job_id: '<job_id>', emotion: '愤怒', top_k: 5 },
  },
  {
    name: 'summarize_video_emotions',
    label: 'summarize_video_emotions · 汇总情绪分布',
    args: { job_id: '<job_id>' },
  },
  {
    name: 'get_emotion_timeline',
    label: 'get_emotion_timeline · 获取区间时间轴',
    args: { job_id: '<job_id>', start: 0, end: 15 },
  },
  {
    name: 'analyze_video',
    label: 'analyze_video · 提交新分析任务',
    args: {
      source: DEFAULT_DEMO_SOURCE_PATH,
      mode: 'local',
      fps: 2.0,
      start_sec: 0,
      end_sec: 10,
    },
  },
]
