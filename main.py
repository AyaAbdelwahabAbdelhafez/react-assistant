"""
ReAct Assistant
===============
A tool-using AI agent built with LangChain, Groq, Tavily and Gradio.

It decides on its own when to search the web, when to check the weather and
when to simply answer, and it shows every tool call in the chat.

Run:  python main.py   ->   http://127.0.0.1:7860
Env:  GROQ_API_KEY, TAVILY_API_KEY  (see .env.example)
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Iterator
from zoneinfo import ZoneInfo

import gradio as gr
import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

load_dotenv()

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
APP_TITLE = "ReAct Assistant"
MODEL = os.getenv("MODEL", "openai/gpt-oss-120b")
TIMEZONE = ZoneInfo(os.getenv("TIMEZONE", "Africa/Cairo"))
RECURSION_LIMIT = 12  # max reasoning/tool steps per question
HTTP_TIMEOUT = 10  # seconds
MAX_TOOL_PREVIEW = 700  # characters of a tool result shown in the chat
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "7860"))

# Open-Meteo WMO weather codes -> readable text
WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Freezing fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow",
    80: "Rain showers", 81: "Heavy rain showers", 82: "Violent rain showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Severe thunderstorm with hail",
}


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city. Use this when the user asks about weather."""
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=HTTP_TIMEOUT,
        )
        geo.raise_for_status()
        results = geo.json().get("results")
        if not results:
            return f"Could not find a city named '{city}'."
        place = results[0]

        wx = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "wind_speed_10m,weather_code"
                ),
                "timezone": "auto",
            },
            timeout=HTTP_TIMEOUT,
        )
        wx.raise_for_status()
        cur = wx.json()["current"]
    except (requests.RequestException, KeyError, ValueError) as exc:
        return f"Weather service is unavailable right now ({type(exc).__name__})."

    condition = WEATHER_CODES.get(cur.get("weather_code"), "Unknown")
    return (
        f"Weather in {place['name']}, {place.get('country', '')}\n"
        f"Condition: {condition}\n"
        f"Temperature: {cur['temperature_2m']}°C (feels like {cur['apparent_temperature']}°C)\n"
        f"Humidity: {cur['relative_humidity_2m']}%\n"
        f"Wind: {cur['wind_speed_10m']} km/h"
    )


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
def system_prompt() -> str:
    now = datetime.now(TIMEZONE).strftime("%A, %d %B %Y, %H:%M (%Z)")
    return f"""You are a precise, helpful AI assistant.
Current date and time: {now}.

Rules:
- Reply in the same language the user writes in.
- Use `get_weather` for weather questions.
- Use web search for anything recent or time-sensitive (latest, current, today, news,
  prices, sports results). Never answer those from memory; search again with a more
  specific query if results are unclear.
- Answer stable general-knowledge questions directly, without tools.
- Always mention the year for events such as tournaments.
- Be concise. Never invent facts or sources."""


_agent = None


def get_agent():
    """Build the agent lazily so the UI can start even if keys are missing."""
    global _agent
    if _agent is None:
        missing = [k for k in ("GROQ_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]
        if missing:
            raise RuntimeError(
                f"Missing {', '.join(missing)}. Copy .env.example to .env and add your keys."
            )
        llm = ChatGroq(model=MODEL, temperature=0)
        tools = [get_weather, TavilySearch(max_results=4)]
        _agent = create_agent(model=llm, tools=tools)
    return _agent


# --------------------------------------------------------------------------- #
# Chat logic
# --------------------------------------------------------------------------- #
def to_text(content: Any) -> str:
    """Flatten LangChain / Gradio content (str or list of blocks) into plain text."""
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def build_messages(message: str, history: list[dict]) -> list[dict]:
    """System prompt + past turns (tool steps excluded) + the new question."""
    messages = [{"role": "system", "content": system_prompt()}]
    messages += [
        {"role": m["role"], "content": to_text(m["content"])}
        for m in history
        if not m.get("metadata") and to_text(m["content"]).strip()
    ]
    messages.append({"role": "user", "content": message})
    return messages


def chat(message: str, history: list[dict]) -> Iterator[tuple[str, list[dict]]]:
    message = (message or "").strip()
    history = history or []
    if not message:
        yield "", history
        return

    messages = build_messages(message, history)
    history = history + [{"role": "user", "content": message}]
    yield "", history

    try:
        answer = ""
        for update in get_agent().stream(
            {"messages": messages},
            config={"recursion_limit": RECURSION_LIMIT},
            stream_mode="updates",
        ):
            for node in update.values():
                for msg in (node or {}).get("messages", []):
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for call in msg.tool_calls:
                            history.append({
                                "role": "assistant",
                                "content": f"`{call['name']}({call['args']})`",
                                "metadata": {"title": f"🔧 {call['name']}", "status": "done"},
                            })
                    elif isinstance(msg, ToolMessage):
                        text = to_text(msg.content)
                        suffix = " …" if len(text) > MAX_TOOL_PREVIEW else ""
                        history.append({
                            "role": "assistant",
                            "content": text[:MAX_TOOL_PREVIEW] + suffix,
                            "metadata": {"title": "📥 Result", "status": "done"},
                        })
                    elif isinstance(msg, AIMessage) and to_text(msg.content).strip():
                        answer = to_text(msg.content)
                yield "", history
        history.append({"role": "assistant", "content": answer or "No answer. Try rephrasing."})
    except Exception as exc:  # show the error in the chat instead of crashing the UI
        history.append({"role": "assistant", "content": f"❌ {type(exc).__name__}: {exc}"})
    yield "", history


# --------------------------------------------------------------------------- #
# UI  (a clean, centered chat layout: greeting, soft composer, suggestion chips)
# --------------------------------------------------------------------------- #
CSS = """
:root, .gradio-container {
    --bg: #FAF9F5; --surface: #FFFFFF; --text: #29261B; --muted: #7A7566;
    --border: #E6E2D6; --user-bg: #EFEBDF; --accent: #C96442; --accent-hover: #B3563A;
}
.dark, .dark .gradio-container {
    --bg: #262624; --surface: #30302E; --text: #ECEAE2; --muted: #A09B8C;
    --border: #44423E; --user-bg: #3A3935; --accent: #D9775A; --accent-hover: #E58A6E;
}
body, .gradio-container { background: var(--bg) !important; color: var(--text); }
.gradio-container { max-width: 760px !important; margin: auto !important; }
.gradio-container .block, .gradio-container .form { border: none !important; box-shadow: none !important; background: transparent !important; }

/* Top bar */
#topbar { align-items: center; padding: 14px 0 4px; }
#brand { font-size: 1.05rem; font-weight: 600; color: var(--text); }
#newchat { max-width: 130px; margin-inline-start: auto;
    background: transparent !important; color: var(--muted) !important;
    border: 1px solid var(--border) !important; border-radius: 999px !important; }
#newchat:hover { color: var(--text) !important; background: var(--user-bg) !important; }

/* Conversation: no panel, assistant text is plain, user text sits in a soft bubble */
#chatbot, #chatbot .bubble-wrap, #chatbot .wrapper { background: transparent !important; border: none !important; }
#chatbot .message { unicode-bidi: plaintext; text-align: start; line-height: 1.75; font-size: 1rem; }
#chatbot .message.bot, #chatbot .bot { background: transparent !important; border: none !important; box-shadow: none !important; }
#chatbot .message.user, #chatbot .user { background: var(--user-bg) !important; border: none !important;
    color: var(--text) !important; border-radius: 18px !important; }
#chatbot .placeholder h3, #chatbot .placeholder-content h3 { font-size: 1.9rem; font-weight: 600; margin-bottom: 6px; color: var(--text); }
#chatbot .placeholder, #chatbot .placeholder-content { color: var(--muted); }

/* Composer: one rounded card with the send button inside */
#composer { align-items: center; gap: 8px; padding: 8px 10px 8px 18px; margin-top: 8px;
    background: var(--surface); border: 1px solid var(--border); border-radius: 26px;
    box-shadow: 0 2px 14px rgba(0, 0, 0, .06); }
#composer:focus-within { border-color: var(--accent); }
#box textarea { background: transparent !important; border: none !important; box-shadow: none !important;
    font-size: 1rem; color: var(--text); unicode-bidi: plaintext; text-align: start; }
#send { min-width: 44px !important; max-width: 44px; height: 44px; padding: 0 !important; border-radius: 50% !important;
    background: var(--accent) !important; color: #fff !important; border: none !important; font-size: 1.15rem; }
#send:hover { background: var(--accent-hover) !important; }

/* Suggestions */
#chips { gap: 8px; flex-wrap: wrap; justify-content: center; margin-top: 10px; }
.chip { flex: 0 1 auto !important; min-width: 0 !important; font-size: .9rem !important;
    background: transparent !important; color: var(--muted) !important;
    border: 1px solid var(--border) !important; border-radius: 999px !important; }
.chip:hover { color: var(--text) !important; background: var(--user-bg) !important; }

#note { text-align: center; color: var(--muted); font-size: .8rem; margin: 10px 0 18px; }
footer { display: none !important; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
"""

EMPTY_STATE = (
    "### How can I help today?\n"
    "I can search the web, check the weather, or just answer.\n\n"
    "اسأل بالعربي أو بالإنجليزي."
)

EXAMPLES = [
    "What's the weather in Aswan right now?",
    "Which country won the latest FIFA World Cup?",
    "ما هو الذكاء الاصطناعي الوكيل (AI Agent)؟",
]

THEME = gr.themes.Base(
    primary_hue="orange",
    neutral_hue="stone",
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("IBM Plex Sans Arabic"), "ui-sans-serif", "system-ui", "sans-serif"],
)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title=APP_TITLE) as demo:
        with gr.Row(elem_id="topbar"):
            gr.HTML(f"<div id='brand'>{APP_TITLE}</div>")
            clear = gr.Button("New chat", elem_id="newchat", size="sm")

        chatbot = gr.Chatbot(
            elem_id="chatbot",
            height=480,
            layout="panel",
            show_label=False,
            container=False,
            placeholder=EMPTY_STATE,
        )

        with gr.Row(elem_id="composer"):
            box = gr.Textbox(
                elem_id="box",
                placeholder="Message the assistant…  (اكتب سؤالك هنا)",
                show_label=False, scale=10, container=False, autofocus=True,
                lines=1, max_lines=6,
            )
            send = gr.Button("↑", elem_id="send", scale=0)

        with gr.Row(elem_id="chips"):
            for text in EXAMPLES:
                chip = gr.Button(text, elem_classes="chip", size="sm")
                chip.click(lambda t=text: t, outputs=box).then(chat, [box, chatbot], [box, chatbot])

        gr.HTML("<div id='note'>Answers can be wrong. Check important facts in the sources.</div>")

        box.submit(chat, [box, chatbot], [box, chatbot])
        send.click(chat, [box, chatbot], [box, chatbot])
        clear.click(lambda: ([], ""), outputs=[chatbot, box])
    return demo


if __name__ == "__main__":
    build_ui().queue().launch(
        server_name=HOST,
        server_port=PORT,
        theme=THEME,
        css=CSS,
    )