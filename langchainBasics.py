import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")


# Example 1 LLM call with streaming

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

model = init_chat_model("groq:llama-3.1-8b-instant")

messages = [
    SystemMessage("you are a helpful AI Assistant"),
    HumanMessage("write a code in python to add two numbers")
]

### User input se output kaise niklawaye......
# response = model.invoke(messages)
# print(response.content)

# Streaming Example
# for chunks in model.stream(messages):
#     print(chunks.content, end="", flush=True)   #One by One Print karega








### Dynamic Prompt Templates
#matlab ye ki jo bhi Human aur Syatem messages hum de rahe hai usse dynamically bhej sakte hai
from langchain_core.prompts import ChatPromptTemplate

# translation_template = ChatPromptTemplate.from_messages([
#     ("system","You are a professional translator, translate the following text {text} from {source_language} to {target_language}. Maintain the tone and style"),
#     ("user","{text}"),
# ])

# prompt = translation_template.invoke({
#     "source_language": "English",
#     "target_language":"Hinglish",
#     "text": "Langchain makes building AI applicaition incredibely faster"
# })

# response = model.invoke(prompt)
# print(response.content)








### Building your first chain
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

def create_story_chain():
    #template for story generation
    story_prompt = ChatPromptTemplate.from_messages(
        [("system","You are a creative storyteller. write a short and engaging story based on the given theme, character and settings."),
        ("user","theme: {theme}\n main character: {character}\n setting: {setting}")]
    )

    #template for story analysis
    analysis_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a literary critic, analyze the following story and provide insights."),
        ("user","{story}")
    ])


    #it generates the story from output
    story_chain = (
        story_prompt | model | StrOutputParser()
    )

    def analyse_story(story_text):
        return {"story": story_text}

    analysis_chain = (
        story_chain | RunnableLambda(analyse_story) | analysis_prompt | model | StrOutputParser()
    )

    return analysis_chain


chain = create_story_chain()
result = chain.invoke({
    "theme": "AI and its impact on society",
    "character": "A curious young scientist",
    "setting": "A futuristic city where technology and nature coexist"
})

print(result)