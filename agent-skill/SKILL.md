---
name: video-expression-analyzer
description: Analyze human facial expressions and 10-class emotion timelines in videos, query peak emotion timestamps, extract annotated keyframes, and render adaptive MP4 visualizations via CLI or MCP.
---

# Video Expression Analyzer (`vea`) Agent Skill

Use this skill whenever the user asks to analyze emotions/facial expressions in a video, locate highlights (e.g., when a speaker gets angry, excited, focused, or wry), extract annotated expression keyframes, or render an emotion-annotated MP4 visualization.

## Prerequisites & Execution

Run commands using the project virtual environment or installed `vea` entrypoint:

```powershell
# Using project venv directly
.venv\Scripts\python.exe -m vea <subcommand>

# Or via installed console script
vea <subcommand>
```

For UTF-8 Chinese emotion names (`愤怒`, `急躁`, `激动`, `疑惑`, `戏谑`, `苦笑`, `专注`, `平静`, `认真`, `无奈`) on Windows PowerShell, `vea` automatically configures UTF-8 stdout, or set `$env:PYTHONUTF8=1`.

## Standard Agent Workflow

1. **Analyze the video** (`analyze_video`):
   - Use `--backend local` for fast zero-API-key CPU analysis, or `--backend openai_compat|anthropic|gemini` for VLM-powered semantic emotion analysis.
   - Example:
     ```bash
     vea analyze "C:\path\to\video.mp4" --backend local --fps 2.0
     ```
   - Returns JSON containing `job_id`, `duration_sec`, `frame_count`, and `summary`.

2. **Query emotion peaks** (`query_emotion_peaks`):
   - Find the exact timestamps where an emotion spikes:
     ```bash
     vea query <job_id> --emotion 愤怒 --top-k 5
     ```
   - Omit `--emotion` to find overall strongest dominant-emotion peaks.

3. **Inspect keyframes** (`extract_expression_frame` via MCP or REST `/api/v1/jobs/{job_id}/frame`):
   - Extract PNG keyframes with the gold face reticle (`#E8C55A`) and dominant emotion badge at peak `time_sec`, then inspect the saved PNG image directly.

4. **Render annotated visualization** (`render_annotated_video`):
   - Default `--layout auto` chooses `landscape_bottom` (`1920x1080`) for landscape sources and `portrait_side` (`1920x1080`) for portrait sources.
   - Use `--layout vertical_3panel` (`884x1920`) for the classic 3-panel vertical short-video layout (zoomed facecam top + full source middle + live Top-4 ticker & 100% stacked emotion chart bottom):
     ```bash
     vea render <job_id> --layout auto --fps 24
     ```

## 10-Emotion Taxonomy

| Emotion | Hex Color | Meaning |
| --- | --- | --- |
| `愤怒` | `#F25757` | Angry / furious / shouting |
| `急躁` | `#F79D45` | Impatient / agitated |
| `激动` | `#F8D056` | Excited / hyped |
| `疑惑` | `#8A8CF2` | Confused / puzzled |
| `戏谑` | `#B48CE8` | Teasing / sarcastic smirk |
| `苦笑` | `#E87BB5` | Wry / awkward smile |
| `专注` | `#4CC7AA` | Focused / locked-in |
| `平静` | `#78D895` | Calm / composed |
| `认真` | `#53BEE8` | Earnest / serious |
| `无奈` | `#8AC4F2` | Helpless / resigned |

## MCP Integration

Start the MCP server (`video-expression-analyzer`) exposing all 8 tools (`analyze_video`, `get_job_status`, `list_jobs`, `get_emotion_timeline`, `query_emotion_peaks`, `extract_expression_frame`, `render_annotated_video`, `summarize_video_emotions`):

```bash
# stdio (Claude Desktop / Cursor / Antigravity)
vea mcp --transport stdio

# Streamable HTTP
vea mcp --transport streamable-http --host 127.0.0.1 --port 8001
```

## Function-Calling Schemas

Export tool definitions for any LLM SDK:

```bash
vea schemas --format openai     # OpenAI / Qwen / DeepSeek / Ollama
vea schemas --format anthropic  # Anthropic Claude
vea schemas --format gemini     # Google Gemini
vea schemas --format openapi    # OpenAPI 3.1.0
```
