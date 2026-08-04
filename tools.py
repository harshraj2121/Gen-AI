from langchain_core.tools import tool
import asyncio

@tool
def divide(a: int, b: int) -> int:
    """divide two numbers"""
    return a / b

# print(divide.name)
# print(divide.description)
# print(divide.__doc__)
# print(divide.args)
# print(divide)


from typing import Annotated, List
@tool
def Multiply_by_max(a: Annotated[int, "A value"], b: Annotated[list[int], "B list of numbers"]) -> int:
    """Multiply two numbers"""
    return a * max(b)

# print(Multiply_by_max.args)





# structured Tool
from langchain_core.tools import StructuredTool


def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b

async def multiply_async(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b

calculator_tool = StructuredTool.from_function(func=multiply, coroutine= multiply_async)

# print(calculator_tool.invoke({"a": 2, "b": 3}))
# async def main():
#     result = await calculator_tool.ainvoke({"a": 2, "b": 5})
#     print(result)

# asyncio.run(main())


# wikipedia integration
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

api_wrapper = WikipediaAPIWrapper(
    top_k_results=5,
    doc_content_chars_max=500
)

tool = WikipediaQueryRun(api_wrapper=api_wrapper)

print(tool.invoke({"query": "What is Machine Learning?"}))

# import os
# from dotenv import load_dotenv
# from langchain_tavily import TavilySearch
# from pprint import pprint
# load_dotenv()

# os.environ["TAVILY_API_KEY"]= os.getenv("TAVILY_API_KEY")


# tool = TavilySearch(
#     max_results=5,
#     topic="general",
#     # include_answer=False,
#     # include_raw_content=False,
#     # include_images=False,
#     # include_image_descriptions=False,
#     # search_depth="basic",
#     # time_range="day",
#     # include_domains=None,
#     # exclude_domains=None
# )

# result = tool.invoke({"query": "Is tailwind css really better than vanilla css"})
# pprint(result.keys())
# pprint(result["results"])