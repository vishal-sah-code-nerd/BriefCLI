# BRIEFCLI 🔍

An autonomous, conversational **Command-Line Interface (CLI) Research Assistant** powered by Google Gemini, LangChain, DuckDuckGo Search (`ddgs`), and Wikipedia. 

It dynamically decides when to query external sources v/s answering from general knowledge, maintains session-level conversational memory for followed-up questions, and formats every response into clean, human-readable terminal briefings backed by Pydantic validation.

---

## ✨ Features

* **Autonomous Tool Routing:** Uses Gemini (`gemini-3.5-flash-lite`) to decide whether a prompt requires live web search (`search`), encyclopedic lookup (`wikipedia`), or direct reasoning (math, coding, logic, translations).
* **Multi-Source Resilience:** Combines `ddgs` (`backend="auto"`) with Wikipedia fallback and custom Pydantic input schemas (`query` or `queries`) to prevent tool-call crashes.
* **Conversational Memory:** Tracks `chat_history` across turns so you can ask natural follow-up questions without repeating context.
* **Structured & Terminal-Optimized Output:** Enforces a strict `ResearchResponse` schema (`topic`, `summary`, `sources`, `tools_used`) and formats equations and bullet points in clean, wrapped Unicode text rather than raw LaTeX.

---

## 🛠️ Tech Stack

* **LLM:** Google Gemini (`gemini-3.5-flash-lite`) via `langchain-google-genai`
* **Agent Framework:** LangChain (`create_tool_calling_agent`, `AgentExecutor`)
* **Search & Knowledge Tools:** `ddgs` (DuckDuckGo Search) & `wikipedia`
* **Data Validation:** Pydantic (`BaseModel`, `PydanticOutputParser`)
* **Environment Management:** `python-dotenv`

---

## 📂 Project Structure

```text
anvesh-cli/
├── main.py            # Main CLI loop, prompt template, memory, and output formatting
├── tools.py           # Custom @tool wrappers for DuckDuckGo Search and Wikipedia
├── .env               # API keys (ignored by Git)
├── requirements.txt   # Python dependencies
└── README.md          # Project documentation
