#Tool 1
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

api_wrapper = WikipediaAPIWrapper(
    top_k_results=5,
    doc_content_chars_max=500
)

wiki_tools = WikipediaQueryRun(api_wrapper=api_wrapper)

# print(wiki_tools.invoke({"query": "What is Machine Learning?"}))






#Tool 2
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Adds a and b"""
    return a + b

#Tool 3
@tool
def multiply(a: int, b: int) -> int:
    """Multiplies a and b"""
    return a * b




#Tool 4
import os
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from pprint import pprint
load_dotenv()

os.environ["TAVILY_API_KEY"]= os.getenv("TAVILY_API_KEY")

tavily_tool = TavilySearch(
    max_results=5,
    topic="general",
    # include_answer=False,
    # include_raw_content=False,
    # include_images=False,
    # include_image_descriptions=False,
    # search_depth="basic",
    # time_range="day",
    # include_domains=None,
    # exclude_domains=None
)


tools = [add, multiply, tavily_tool]


import os
from dotenv import load_dotenv
from pprint import pprint as print
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
llm = init_chat_model("groq:qwen/qwen3-32b")

## Tools Binding with llm
llm_with_tools = llm.bind_tools(tools)

query = "use wikipedia tool to search for what is ai"
messages = [HumanMessage(query)]
response = llm_with_tools.invoke(query)   # gives the ai message
messages.append(response)                 # <-- THE MISSING LINE || ab isme HumanMessage aur AI message dono hai


for tool_call in response.tool_calls:
    selected_tools = {
        "add": add, 
        "multiply":multiply, 
        "wikipedia":wiki_tools, 
        "tavily_search":tavily_tool
    }[tool_call["name"].lower()]

    tool_msg = selected_tools.invoke(tool_call)
    print(tool_msg)
    messages.append(tool_msg)

# print(messages)

result = llm_with_tools.invoke(messages)
print(result.content)