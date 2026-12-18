# Video Expression Analyzer (`vea`)

多模态 AI 视频面部表情与微情绪分析工作台。自动追踪视频中说话人面部 / 画中画（PIP）位置，输出归一化 **10 类精细中文情绪时间轴**（每帧总和严格 `100%`），提供交互式 **Web Studio**、**自适应横/竖屏分析视频导出（MP4）**、**FastAPI REST + SSE 服务**、**CLI**、**MCP Server** 以及面向 **OpenAI / Anthropic / Gemini / Qwen-VL / Ollama** 的通用 Agent 工具层。

---

## 核心特性

1. **全自动人脸与画中画追踪 (`face_tracker.py`)**
   - 基于 OpenCV 多尺度级联检测（支持正脸/侧脸兜底、PIP 角落切换重捕获、EMA 平滑防抖、遮挡短暂保持）。
   - 输出归一化圆环准星坐标 `(cx, cy, radius)`，在金色追踪框（`#E8C55A`）与右上角气泡标签中稳定呈现。

2. **双引擎 10 类情绪分析（零密钥本地 CPU + 多模态大模型 VLM）**
   - **本地引擎 (`local`)**：无需 GPU 与 API Key，融合面部几何动态、嘴角/眼眉对比度与音频 RMS 能量/语速节奏。
   - **多模态 VLM 引擎 (`openai_compat` / `anthropic` / `gemini`)**：构建带时间戳的采样拼图 + 语音片段上下文，支持 GPT、Claude、Gemini、Qwen-VL、DeepSeek、Ollama 等。
   - **10 类情绪词典与配色**：
     | 情绪 | 色值 | 典型表现 | 情绪 | 色值 | 典型表现 |
     | --- | --- | --- | --- | --- | --- |
     | **愤怒** | `#F25757` | 怒吼、皱眉、激动斥责 | **苦笑** | `#E87BB5` | 尴尬笑、无奈嘴角上扬 |
     | **急躁** | `#F79D45` | 焦躁、语速急促、坐立不安 | **专注** | `#4CC7AA` | 盯屏操作、神情集中 |
     | **激动** | `#F8D056` | 亢奋、睁大眼睛、高能反应 | **平静** | `#78D895` | 放松自然、情绪平稳 |
     | **疑惑** | `#8A8CF2` | 歪头、眯眼、困惑不解 | **认真** | `#53BEE8` | 严肃陈述、神情庄重 |
     | **戏谑** | `#B48CE8` | 调侃、坏笑、反讽 | **无奈** | `#8AC4F2` | 叹气、摊手、无可奈何 |

3. **自适应横/竖屏渲染导出 (`renderer.py`)**
   - `auto`（默认）：根据源视频分辨率自动适配布局：
     - **横屏源视频 (`width >= height`) -> `landscape_bottom` (`1920x1080`)**：左上原视频 + 右上人脸放大准星 + 底部 Top-4 情绪条与动态生长 100% 堆叠面积图。
     - **竖屏源视频 (`height > width`) -> `portrait_side` (`1920x1080`)**：左侧完整竖屏原视频 + 右上人脸放大准星 + 右下 Top-4 情绪条与 100% 堆叠面积图。
   - 亦支持显式指定 `vertical_3panel`（`884x1920` 经典竖屏三联：人脸特写 / 原片 / 情绪面积图）与 `portrait_bottom`（`1080x1920`）。

4. **通用 Agent & MCP 接入**
   - 内置 8 个标准工具：`analyze_video`、`get_job_status`、`list_jobs`、`get_emotion_timeline`、`query_emotion_peaks`、`extract_expression_frame`、`render_annotated_video`、`summarize_video_emotions`。
   - 支持 **MCP (`stdio` / `streamable-http` / `sse`)**、**OpenAI / Anthropic / Gemini Function Calling**、**OpenAPI 3.1** 与 **`agent-skill/SKILL.md`**。

---

## 项目结构

```text
video-expression-analyzer/
├── pyproject.toml
├── agent-skill/SKILL.md           # Agent Skill 规范说明
├── src/vea/
│   ├── models.py                  # Pydantic 核心模型与 10 类情绪定义
│   ├── storage.py                 # data/jobs/<job_id>/ 持久化存储
│   ├── cli.py                     # vea CLI 入口
│   ├── engine/
│   │   ├── face_tracker.py        # 人脸追踪与 PIP 重捕获
│   │   ├── audio.py               # 音频能量分析与可选 ASR
│   │   ├── emotion_local.py       # 零密钥 CPU 本地情绪推理
│   │   ├── emotion_vlm.py         # OpenAI-compat / Anthropic / Gemini VLM 推理
│   │   ├── pipeline.py            # analyze_video / peaks / frame / summary
│   │   └── renderer.py            # 自适应 MP4 渲染与 H.264 + AAC 合成
│   ├── integrations/
│   │   ├── agent_tools.py         # 8 工具 Schema 导出与统一分发器
│   │   └── mcp_server.py          # 官方 MCP Server (video-expression-analyzer)
│   └── api/
│       └── app.py                 # FastAPI REST + SSE + Range 视频流 + 前端托管
├── frontend/                      # React + TypeScript + Vite + ECharts Web Studio
└── tests/                         # Pytest 单元与端到端测试
```

---

## 快速开始

### 1. 环境准备

项目使用 `.venv` 虚拟环境（Windows 示例）：

```powershell
# 激活虚拟环境（或直接调用 .venv\Scripts\python.exe）
.\.venv\Scripts\Activate.ps1

# 若需重新构建前端静态资源
cd frontend
npm install
npm run build
cd ..
```

### 2. 桌面端 `.exe` 与 Web Studio 一键启动（推荐）

#### Windows 独立桌面版（免 Python 环境）

打包后的独立版本位于 `dist/VideoExpressionAnalyzer/`：
- **桌面工作台**：双击 `VideoExpressionAnalyzer.exe`（或运行 `vea desktop`），自动启动本地后端并在原生窗口中打开 Web Studio。
- **命令行工具**：`vea-cli.exe` 提供完整的 `analyze` / `query` / `render` / `serve` / `mcp` / `install-agent` / `schemas` 能力。

#### Python 源码模式启动 Web Studio

```powershell
.\.venv\Scripts\python.exe -m vea serve --host 127.0.0.1 --port 8000
```

打开浏览器访问 `http://127.0.0.1:8000`，即可上传或输入本地视频路径、查看实时 SSE 进度、交互拖拽 ECharts 100% 情绪面积图、检索情绪高光片段并导出 MP4。

> 开发模式热更新：后端运行 `vea serve --port 8000`，前端在 `frontend/` 下运行 `npm run dev`（已配置 `/api` 代理至 `127.0.0.1:8000`）。

### 3. CLI 命令行使用

```powershell
# 1) 一键将 VEA 接入本地 AI Agent 客户端（支持 antigravity / claude_desktop / claude_code / cursor / windsurf / all）
vea install-agent --target all --skill
# 如需移除配置：
vea install-agent --target cursor --uninstall

# 2) 启动桌面原生窗口（支持 --no-gui 无窗口后台诊断）
vea desktop --port 8000

# 3) 本地 CPU 零密钥分析（支持 --start / --end 截取片段）
vea analyze "C:\path\to\video.mp4" --backend local --fps 2.0 --start 0 --end 15

# 4) 使用 Qwen-VL / Ollama 等 OpenAI 兼容多模态模型分析并直接渲染
vea analyze "C:\path\to\video.mp4" --backend openai_compat `
  --api-base "https://dashscope.aliyuncs.com/compatible-mode/v1" `
  --model "qwen-vl-max" --api-key "$env:DASHSCOPE_API_KEY" --render

# 5) 查询情绪高光时刻（如“愤怒”最高的前 5 个时间点）
vea query <job_id> --emotion 愤怒 --top-k 5

# 6) 渲染自适应（或指定 vertical_3panel 884x1920）带配音 MP4
vea render <job_id> --layout auto --fps 24
vea render <job_id> --layout vertical_3panel --fps 24

# 7) 导出各大模型的 Function Calling Schema
vea schemas --format openai
vea schemas --format anthropic
vea schemas --format gemini
vea schemas --format openapi
```

---

## 一键接入任意 LLM Agent & MCP Server

### 方式 A：Web Studio 一键接入（零手写 JSON）

打开 Web Studio 右侧 **「Agent / MCP」** 标签页即可使用：
1. **一键接入本地 Agent**：自动检测 `Antigravity`、`Claude Desktop`、`Claude Code`、`Cursor`、`Windsurf`，点击 **「一键写入配置」** 自动备份原配置（`.bak`）并写入 `mcpServers["video-expression-analyzer"]`（可选同时安装 `SKILL.md`）。当检测到 `vea-cli.exe` 时自动优先指向独立可执行文件。
2. **本地 HTTP MCP 服务**：一键启停后台 `Streamable HTTP` MCP 服务（默认 `http://127.0.0.1:8001/mcp`），方便 **Cherry Studio / Dify / Coze / n8n / Open WebUI** 直接连接。
3. **万能 Agent 接入卡片**：一键复制包含实时 MCP URL、REST API 端点和 8 工具说明的 Markdown 提示词，粘贴到任意对话式 AI 即可开始协作。

### 方式 B：命令行一键写入配置

```powershell
vea install-agent --target antigravity --skill
vea install-agent --target claude_desktop
vea install-agent --target claude_code --skill
vea install-agent --target cursor
vea install-agent --target windsurf
```

### 方式 C：手动 MCP Server 配置 (`stdio` / `streamable-http`)

### Claude Desktop / Cursor / Antigravity (`stdio`)

将以下配置添加到对应客户端的 `mcpServers`（也可在运行服务后访问 `GET /api/v1/agent/mcp-config` 一键复制精确路径）：

```json
{
  "mcpServers": {
    "video-expression-analyzer": {
      "command": "C:\\Users\\T1825\\.gemini\\antigravity\\scratch\\video-expression-analyzer\\.venv\\Scripts\\python.exe",
      "args": ["-m", "vea.integrations.mcp_server", "--transport", "stdio"],
      "env": {
        "PYTHONUTF8": "1"
      }
    }
  }
}
```

### Streamable HTTP / SSE 模式

```powershell
vea mcp --transport streamable-http --host 127.0.0.1 --port 8001
# 访问地址: http://127.0.0.1:8001/mcp
```

---

## LLM Function Calling & VLM 接入示例

### 1. OpenAI / Qwen-VL / DeepSeek / Ollama Tool Calling

```python
from openai import OpenAI
from vea.integrations import AgentToolkit

toolkit = AgentToolkit()
tools = toolkit.openai_tools()

client = OpenAI()  # 或传入 base_url="http://localhost:11434/v1" 使用 Ollama
resp = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "分析 D:\\demo.mp4 里什么时候最愤怒？"}],
    tools=tools,
)

for tc in resp.choices[0].message.tool_calls or []:
    tool_msg = toolkit.handle_openai_tool_call(tc)
    print(tool_msg)
```

### 2. Anthropic Claude Tool Use

```python
from vea.integrations import AgentToolkit

toolkit = AgentToolkit()
claude_tools = toolkit.anthropic_tools()
# 传入 client.messages.create(model="claude-sonnet-4-20250514", tools=claude_tools, ...)
# 处理 tool_use block:
# result_block = toolkit.handle_anthropic_tool_use(block)
```

### 3. Google Gemini Function Calling

```python
from vea.integrations import AgentToolkit

toolkit = AgentToolkit()
gemini_tools = toolkit.gemini_tools()
# 传入 Gemini generateContent / google-genai tools=gemini_tools
# 处理 function_call:
# fn_resp = toolkit.handle_gemini_function_call(function_call)
```

### 4. 使用多模态 VLM 进行分析（Qwen-VL / Ollama）

```python
from vea.integrations import AgentToolkit

tk = AgentToolkit()
res = tk.analyze_video(
    source_path=r"C:\path\to\video.mp4",
    backend="openai_compat",
    api_base="http://localhost:11434/v1",  # 本地 Ollama
    model="qwen2.5vl:7b",
    sample_fps=2.0,
)
print(tk.query_emotion_peaks(res["job_id"], emotion="戏谑", top_k=3))
```

---

## REST API 端点一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/v1/health` | 服务健康检查 |
| `GET` | `/api/v1/emotions/default` | 获取 10 类情绪定义与颜色 |
| `POST` | `/api/v1/jobs` | 通过本地路径提交异步分析任务 |
| `POST` | `/api/v1/jobs/upload` | 上传视频文件并启动分析 |
| `GET` | `/api/v1/jobs` | 列出历史任务 |
| `GET` | `/api/v1/jobs/{job_id}` | 获取任务状态与完整分析结果 |
| `GET` | `/api/v1/jobs/{job_id}/events` | SSE 实时订阅任务进度 |
| `GET` | `/api/v1/jobs/{job_id}/timeline` | 获取降采样后的情绪时间轴 |
| `GET` | `/api/v1/jobs/{job_id}/peaks` | 查询情绪高光时刻 |
| `GET` | `/api/v1/jobs/{job_id}/frame` | 获取指定时间点 PNG 帧（支持金圈标注） |
| `POST` | `/api/v1/jobs/{job_id}/render` | 渲染自适应或指定布局 MP4 |
| `GET` | `/api/v1/jobs/{job_id}/video` | 原视频流（支持 HTTP Range） |
| `GET` | `/api/v1/jobs/{job_id}/rendered-video` | 导出视频流（支持 HTTP Range） |
| `GET` | `/api/v1/agent/tools` | 获取 `openai`/`anthropic`/`gemini`/`openapi` Schema |
| `POST` | `/api/v1/agent/call` | 统一执行任意 Agent 工具 |
| `GET` | `/api/v1/agent/mcp-config` | 获取复制即用的 MCP 客户端配置 |
| `GET` | `/api/v1/agent/clients` | 扫描本地 AI Agent 客户端与接入状态 |
| `POST` | `/api/v1/agent/install` | 一键写入指定 Agent 客户端配置（含 `.bak` 备份与可选 `SKILL.md`） |
| `POST` | `/api/v1/agent/uninstall` | 从指定 Agent 客户端移除 VEA 配置 |
| `GET` | `/api/v1/agent/mcp-http/status` | 查询后台 Streamable HTTP MCP 服务状态 |
| `POST` | `/api/v1/agent/mcp-http/start` | 启动后台 Streamable HTTP MCP 服务 |
| `POST` | `/api/v1/agent/mcp-http/stop` | 停止后台 Streamable HTTP MCP 服务 |
| `GET` | `/api/v1/agent/quick-prompt` | 生成万能 Agent Markdown 接入卡片 |
