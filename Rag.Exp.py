import glob
import os
from pprint import pprint
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain.chat_models import init_chat_model

DOCS_DIR = "sample_docs"
INDEX_DIR = "faiss_index"
MAX_CHUNK_SIZE = 25

def load_and_split(docs_dir):
    chunks = []
    for path in glob.glob(os.path.join(docs_dir,"*.txt")):
        with open(path, "r", encoding="utf-8") as file:
            text = file.read()
        source = os.path.basename(path)
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        current = ""
        for para in paragraphs:
            if len(current) + len(para) + 2 <= MAX_CHUNK_SIZE:
                current = (current + "\n\n" + para).strip()
            else:
                if current:
                    chunks.append(Document(page_content=current, metadata={"source": source}))
                current = para
        if current:
            chunks.append(Document(page_content=current, metadata={"source": source}))
    return chunks

chunks = load_and_split(DOCS_DIR)
pprint(f"{len(chunks)} chunks")

## yahan first step hua ki pdfs ke data chunks me divide ho chuke hai


import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
# embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local(INDEX_DIR)
# pprint(f"index saved to {INDEX_DIR}")

from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Adds a and b"""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiplies a and b"""
    return a * b

@tool
def divide(a: int, b: int) -> float:
    """Divides a and b"""
    return a / b

@tool
def search_docs(query: str) -> str:
    """
    Search the knowledge base for information about the candidate's resume.
    Use this tool whenever the user asks about the person's:
    - Name
    - Education
    - Skills
    - Experience
    - Projects
    - Certifications
    - Achievements
    - Contact details
    - Career objective
    - Technical skills
    - Any other information present in the resume.
    """
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    # embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    docs = vectorstore.as_retriever(search_kwargs= {"k": 3}).invoke(query)  #yahan top k results aa raha ahi
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

tools = [add, multiply, divide , search_docs]

model = init_chat_model("groq:qwen/qwen3.6-27b", temperature = 0)
model_with_tools = model.bind_tools(tools)

import operator
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    llm_calls : int

from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage, AIMessage

def llm_call(state: MessagesState) -> dict:
    response = model_with_tools.invoke(
        [SystemMessage(content=(
            "You are a helpful assistant that can perform arithematic"
            "and answer questions about AI/ML concepts"
            "Use search_docs for OCR Questions, math tools for calculations"
        ))] + state["messages"]
    )


    return{
        "messages" : [response],
        "llm_calls": state.get('llm_calls', 0) + 1,
    }

tools_by_name = {
    "add": add,
    "multiply": multiply,
    "divide": divide,
    "search_docs": search_docs,
}

def tool_node(state: MessagesState) -> dict:
    results = []
    for tool_call in state["messages"][-1].tool_calls:
        t = tools_by_name[tool_call["name"]]
        observation = t.invoke(tool_call["args"])
        results.append(ToolMessage(content=str(observation), tool_call_id= tool_call["id"]))
    
    return {
        "messages" : results
    }


from typing import Literal
from langgraph.graph import END, StateGraph, START

def should_continue(state: MessagesState) -> Literal["tool_node", "__end__"]:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tool_node"
    return END

agent_builder = StateGraph(MessagesState)

agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)

agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
agent_builder.add_edge("tool_node", "llm_call")

agent = agent_builder.compile()



def run_agent(question: str):
    pprint(f"Q: {question}")
    result = agent.invoke({"messages" : [HumanMessage(content=question)], "llm_calls":0})
    for msg in result["messages"]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                pprint(f"tool: {tc['name']} args: {tc['args']}")
        if isinstance(msg, ToolMessage):
            pprint(f"result: {msg.content[:120]}")
    pprint(f"A: {result['messages'][-1].content}")
    # print()
run_agent("harsh's school")

