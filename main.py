from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.agents import create_tool_calling_agent,AgentExecutor
from tools import search_tool,wiki_tool
from langchain_core.messages import HumanMessage,AIMessage
import re
import textwrap


load_dotenv(override=True)       # load the environment variable from .env file

class ResearchResponse(BaseModel):
    topic: str
    summary :str
    sources: list[str]
    tools_used : list[str]

    def __str__(self : str) -> str:
        # Remove any stray LaTeX/Markdown symbols
        clean_summary = re.sub(r"\$\$?", "", self.summary).replace("**", "")

        # Wrap each paragraph/line cleanly to 78 characters for easy terminal reading
        wrapped_lines = []
        for line in clean_summary.splitlines():
            if not line.strip():
                wrapped_lines.append("")
            elif line.lstrip().startswith(("-", "•", "*")):
                wrapped_lines.append(
                    textwrap.fill(line, width=78, subsequent_indent="    ")
                )
            else:
                wrapped_lines.append(textwrap.fill(line, width=78))

        formatted_summary = "\n".join(wrapped_lines)
        sources_str=", ".join(self.sources) if self.sources else "None"
        tools_str = ", ".join(self.tools_used) if self.tools_used else "None"
        return (
            f"\n{"=" * 100}\n"
            f"Topics : {self.topic}\n"
            f"\n{"-" * 100}\n"
            f"Summary : {self.summary}\n"
            f"\n{"-" * 100}\n"
            f"Sources : {sources_str}\n"
            f"Tools_used : {tools_str}\n"
            f"\n{"=" * 100}\n"
        )

llm= ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser =PydanticOutputParser(pydantic_object = ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI research assistant that answers every question asked by the user.
                - Use `search` or `wikipedia` whenever external facts, current events, or verification are helpful.
                - If a question is about math, coding, logic, or general concepts—or if the tools return no results—answer directly using your own knowledge.
                - Write the `summary` in clean, human-readable plain text optimized for a terminal/CLI: NEVER use LaTeX syntax (no `$`, `$$`, `\\text`, `\\frac`, or `\\sqrt`). Use plain text and standard Unicode symbols (e.g., Attention(Q, K, V) = softmax((Q · Kᵀ) / √d_k) · V).
                - Format `summary` for easy reading in a terminal:
                  1. Start with a short, plain-English 1–2 sentence explanation.
                  2. Put formulas or code on their own separate line surrounded by blank lines (`\\n\\n`), using Unicode symbols (√, ᵀ, ∑, ·) instead of raw LaTeX (`$`, `\\frac`, `\\sqrt`) or `sqrt(...)`.
                  3. Break down variables or key points as concise bullet points (`- ...`) on separate lines instead of packing everything into one long paragraph.
                - Never refuse to answer just because a tool fails. If no external tool was needed, set `tools_used` to [] and `sources` to ["General Knowledge"].
                - Wrap your final output strictly in this format and provide no other text:
                {format_instructions}"""
        ),
        ("placeholder","{chat_history}"),
        ("human","{query}"),
        ("placeholder","{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

tools=[search_tool,wiki_tool]
agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)
agent_executor = AgentExecutor(
    agent =agent,
    tools=tools,
    verbose=True,
    handles_parsing_errors=True
)
chat_history=[]
while True:
    query = input("Enter your query here (or exit to quit): ").strip()
    if query.capitalize() in  {"Exit","Quit","Stop"}:
        break
    if not query:
        continue

    raw_response=agent_executor.invoke({
        "query":query,
        "chat_history":chat_history})

    output = raw_response.get("output", "")
    text_output = (
        "".join(block.get("text", "") for block in output if isinstance(block, dict))
        if isinstance(output, list)
        else str(output)
    )
    try:
        structured_response = parser.parse(text_output)
        print(structured_response)      # response we get

        chat_history.extend([
            HumanMessage(content=query),
            AIMessage(content=structured_response.summary),
        ])
    except Exception as e:
        print("Error in parsing the response",e,"\nRaw Response : ", raw_response)