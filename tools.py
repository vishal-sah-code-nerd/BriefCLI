from langchain_community.tools import WikipediaQueryRun,DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper,DuckDuckGoSearchAPIWrapper
from langchain_core.tools import tool
from typing import Optional
from pydantic import BaseModel,Field

search = DuckDuckGoSearchRun()

# wikipedia tool using WikipediaAPIWrapper 
api_wrapper = WikipediaAPIWrapper(
    top_k_results=2,
    doc_content_chars_max=2000
)
_wiki = WikipediaQueryRun(api_wrapper=api_wrapper)


@tool("wikipedia")
def wiki_tool(query: str) -> str:
    """Search Wikipedia for facts, biography, and historical datas."""        # docstring
    try:
        result = _wiki.run(query)
        return result if result else "No Wikipedia page found. Try the search tool or general knowledge."
    except Exception as e:
        return f"Wikipedia lookup failed ({e}). Try the search tool or answer using your general knowledge."
    
class SearchInput(BaseModel):
    query: Optional[str] = Field(default=None, description="A single search query string.")
    queries: Optional[list[str]] = Field(default=None, description="Optional list of search queries.")

@tool("search", args_schema=SearchInput)
def search_tool(query: Optional[str] = None, queries: Optional[list[str]] = None) -> str:
    """Search the web for real-time news and events"""                        # docstring
    search_list = queries if queries else ([query] if query else [])
    
    if not search_list:
        return "No query provided. Pass a question in `query`."

    all_output = []
    
    for q in search_list:
        try:
            from ddgs import DDGS
            results = DDGS().text(q1, backend="auto", max_results=5)
            if results:
                formatted = "\n".join(
                    f"- {r.get('title', '')}: {r.get('body', '')} (Source: {r.get('href', '')})"
                    for r in results
                )
                all_output.append(f"Results for '{q1}':\n{formatted}")
            else:
                all_output.append(f"No search results found for '{q1}'.")
                
        except ImportError:
            try:
                wrapper = DuckDuckGoSearchAPIWrapper(backend="auto", max_results=5)
                all_output.append(DuckDuckGoSearchRun(api_wrapper=wrapper).run(q1))
            except Exception as e:
                all_output.append(f"Search unavailable for '{q1}' ({e}).")
        except Exception as e:
            all_output.append(f"Search failed for '{q1}' ({e}).")

    
    return "\n\n".join(all_output)
