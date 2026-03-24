"""PaperPilot Gradio Web UI."""

from __future__ import annotations

import asyncio
import threading
import gradio as gr

from paper_pilot.agents.orchestrator import run_research, run_followup
from paper_pilot import config

# ── Session state ────────────────────────────────────────────────────────────
_current_session: dict[str, str | None] = {"id": None}


# ── Core async helpers ────────────────────────────────────────────────────────
def _run_sync(coro):
    """Run an async coroutine synchronously (Gradio runs in sync context)."""
    return asyncio.run(coro)


# ── UI handlers ───────────────────────────────────────────────────────────────
def handle_research(topic: str, progress=gr.Progress()):
    """Run the full research pipeline and return the report."""
    if not topic.strip():
        return "Please enter a research topic.", gr.update(interactive=False)

    progress(0.1, desc="Starting research pipeline...")
    try:
        report, sid = _run_sync(run_research(topic))
        _current_session["id"] = sid
        progress(1.0, desc="Done!")
        return report, gr.update(interactive=True)
    except Exception as e:
        return f"**Error:** {e}", gr.update(interactive=False)


def handle_followup(question: str, history: list):
    """Handle a follow-up question in the chat."""
    sid = _current_session.get("id")
    if not sid:
        return history + [[question, "Please run a research pipeline first."]]
    if not question.strip():
        return history

    try:
        answer = _run_sync(run_followup(question, sid))
    except Exception as e:
        answer = f"**Error:** {e}"

    return history + [[question, answer]]


# ── UI layout ─────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="PaperPilot",
    theme=gr.themes.Soft(primary_hue="teal"),
    css="""
        .report-box textarea { font-family: monospace; font-size: 13px; }
        .title-row { text-align: center; padding: 10px 0; }
    """,
) as demo:

    gr.HTML("""
        <div class='title-row'>
            <h1 style='color:#0d9488;'>🧭 PaperPilot</h1>
            <p style='color:#6b7280;'>多智能体学术研究助手 &nbsp;|&nbsp; Powered by OpenAI Agents SDK</p>
        </div>
    """)

    with gr.Tab("研究流水线"):
        with gr.Row():
            topic_box = gr.Textbox(
                label="研究主题",
                placeholder="例如：multi-agent reinforcement learning for robotics",
                scale=4,
            )
            run_btn = gr.Button("开始研究", variant="primary", scale=1)

        report_box = gr.Markdown(
            label="研究报告",
            value="*在上方输入研究主题，点击「开始研究」启动流水线...*",
            elem_classes=["report-box"],
        )

    with gr.Tab("论文问答"):
        chat = gr.Chatbot(label="与论文对话", height=450)
        with gr.Row():
            q_box = gr.Textbox(
                label="",
                placeholder="基于已检索的论文提问...",
                scale=4,
                interactive=False,
            )
            send_btn = gr.Button("发送", scale=1, interactive=False)

    with gr.Tab("使用说明"):
        gr.Markdown("""
## 快速上手

1. 在「研究流水线」标签页输入英文研究主题
2. 点击「开始研究」，等待 4 个 Agent 协同完成：
   - **SearchAgent** → 在 Arxiv 检索最相关论文
   - **ReaderAgent** → 下载 PDF 并构建向量索引
   - **AnalystAgent** → 跨论文对比与空白分析
   - **WriterAgent** → 生成结构化研究报告
3. 切换到「论文问答」标签，对检索到的论文进行交互式追问

## 环境配置

复制 `.env.example` 为 `.env` 并填入 `OPENAI_API_KEY`。

## 技术架构

```
User Input
    ↓
Orchestrator Agent
    ├── handoff → SearchAgent   (arxiv API)
    ├── handoff → ReaderAgent   (pymupdf4llm + ChromaDB)
    ├── handoff → AnalystAgent  (RAG)
    └── handoff → WriterAgent   (report generation)
```
        """)

    # ── Event bindings ─────────────────────────────────────────────────────────
    run_btn.click(
        handle_research,
        inputs=[topic_box],
        outputs=[report_box, q_box],
    ).then(
        lambda: gr.update(interactive=True),
        outputs=[send_btn],
    )

    topic_box.submit(
        handle_research,
        inputs=[topic_box],
        outputs=[report_box, q_box],
    ).then(
        lambda: gr.update(interactive=True),
        outputs=[send_btn],
    )

    send_btn.click(
        handle_followup,
        inputs=[q_box, chat],
        outputs=[chat],
    ).then(lambda: "", outputs=[q_box])

    q_box.submit(
        handle_followup,
        inputs=[q_box, chat],
        outputs=[chat],
    ).then(lambda: "", outputs=[q_box])


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
