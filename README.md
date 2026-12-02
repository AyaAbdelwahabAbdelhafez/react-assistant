# ReAct Assistant

A tool-using AI agent that decides for itself when to search the web, when to check the weather, and when to just answer. Every tool call is visible in the chat, so you can see how it reached its answer.

Built with **LangChain**, **Groq**, **Tavily** and **Gradio**. Works in Arabic and English.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-agent-1C3C3C)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)
![License](https://img.shields.io/badge/License-MIT-green)

<!-- Add a screenshot: save it as docs/screenshot.png, then uncomment the next line -->
<!-- ![Screenshot](docs/screenshot.png) -->

## Features

- **ReAct loop**: the model reasons, calls a tool, reads the result, and repeats until it can answer.
- **Live web search** through Tavily for news, prices, sports results and anything time-sensitive.
- **Current weather** for any city through Open-Meteo (free, no API key).
- **Transparent steps**: tool calls and results appear as collapsible messages in the chat.
- **Bilingual**: replies in the language you write in, with right-to-left text handled in the chat.
- **Safe by default**: step limit per question, request timeouts, and errors shown in the chat instead of crashing the app.

## How it works

```mermaid
flowchart LR
    U[User question] --> A[ReAct agent]
    A -->|needs fresh info| S[Tavily web search]
    A -->|weather question| W[Open-Meteo weather]
    S --> A
    W --> A
    A --> R[Final answer]
```

The agent is created with `langchain.agents.create_agent` and runs on Groq's `openai/gpt-oss-120b`. The system prompt includes the current date and time so the model knows what "today" means, and tells it to search instead of answering recent questions from memory.

## Quick start

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/react-assistant.git
cd react-assistant
```

**2. Create a virtual environment and install dependencies**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Add your API keys**

```bash
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env` and fill in:

| Variable | Where to get it |
| --- | --- |
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com/keys) |
| `TAVILY_API_KEY` | [app.tavily.com](https://app.tavily.com) |

**4. Run**

```bash
python main.py
```

Open <http://127.0.0.1:7860>.

## Configuration

All settings are optional and go in `.env`.

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL` | `openai/gpt-oss-120b` | Any tool-calling model available on Groq |
| `TIMEZONE` | `Africa/Cairo` | Timezone used for the date in the system prompt |
| `HOST` | `127.0.0.1` | Use `0.0.0.0` to expose the app on your network |
| `PORT` | `7860` | Port for the web UI |

## Example prompts

- What's the weather in Aswan right now?
- Which country won the latest FIFA World Cup?
- ما هو الذكاء الاصطناعي الوكيل (AI Agent)؟

## Project structure

```
react-assistant/
├── main.py            # tools, agent, chat logic and Gradio UI
├── requirements.txt
├── .env.example       # template for your API keys
├── .gitignore
├── LICENSE
└── README.md
```

## Adding your own tool

Define a function with the `@tool` decorator and add it to the list in `get_agent()`:

```python
@tool
def get_time(city: str) -> str:
    """Get the current local time for a city."""
    ...

tools = [get_weather, TavilySearch(max_results=4), get_time]
```

The docstring is what the model reads to decide when to use the tool, so write it clearly.

## Roadmap

- [ ] Stream the final answer token by token
- [ ] Conversation memory that persists between sessions
- [ ] Docker image
- [ ] More tools (calculator, currency rates, document Q&A)

 