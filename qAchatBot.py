import os
import streamlit as st
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="QA ChatBot",
    page_icon="🤖",
)

# -------------------- Load Environment --------------------
load_dotenv()

# -------------------- Title --------------------
st.title("🤖 QA ChatBot")
st.markdown("Chat with Groq or Gemini using LangChain + Streamlit")

# -------------------- Sidebar --------------------
with st.sidebar:
    st.header("⚙️ Settings")

    provider = st.selectbox(
        "Select Provider",
        ["Groq", "Gemini"]
    )

    if provider == "Groq":
        model_name = st.selectbox(
            "Select Model",
            [
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile"
            ]
        )

        # api_key = st.text_input(
        #     "Groq API Key",
        #     value=os.getenv("GROQ_API_KEY", ""),
        #     type="password"
        # )

        api_key = os.environ.get("GROQ_API_KEY")

    else:
        model_name = st.selectbox(
            "Select Model",
            [
                "gemini-2.5-flash",
                "gemini-2.5-pro"
            ]
        )

        # api_key = st.text_input(
        #     "Google API Key",
        #     value=os.getenv("GOOGLE_API_KEY", ""),
        #     type="password"
        # )
        api_key = os.environ.get("GOOGLE_API_KEY")

    if st.button("🗑 Clear Chat"):
        st.session_state["messages"] = []
        st.rerun()

# -------------------- Session --------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------- Chain --------------------
@st.cache_resource
def get_chain(provider, api_key, model_name):

    if not api_key:
        return None

    if provider == "Groq":
        os.environ["GROQ_API_KEY"] = api_key

        llm = init_chat_model(
            model=model_name,
            model_provider="groq"
        )

    else:
        os.environ["GOOGLE_API_KEY"] = api_key

        llm = init_chat_model(
            model=model_name,
            model_provider="google_genai"
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful AI assistant. Give accurate, concise and easy-to-understand answers. If you don't know something, simply say you don't know."
            ),
            ("user", "{question}")
        ]
    )

    chain = prompt | llm | StrOutputParser()

    return chain

# -------------------- Initialize --------------------
chain = get_chain(provider, api_key, model_name)

if not chain:
    st.warning("Please enter your Api key in the sidebar to start chatting with the bot.", icon="⚠️")
    st.markdown("Get your API key from [Groq](https://groq.com/) or [Google Cloud](https://cloud.google.com/).")
else:
    #Display the chat messages

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

#chat input
if question := st.chat_input("Ask Anything..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)


    #Generate response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        try:
            for chunk in chain.stream({"question": question}):
                full_response += chunk
                message_placeholder.markdown(full_response + " ")

            message_placeholder.markdown(full_response)

            #add to history
            st.session_state.messages.append({"role": "assistant", "content": full_response})

        except Exception as e:
            message_placeholder.markdown(f"Error: {e}")




#examples
st.markdown("---")
st.markdown("### Try these examples:")
col1, col2 = st.columns(2)
with col1:
    st.markdown("- What is LangChain?")
    st.markdown("- Explain the concept of Reinforcement Learning in simple terms.")
with col2:
    st.markdown("- How does a blockchain work?")
    st.markdown("- What are the benefits of using AI in healthcare?")

    #footer
    st.markdown("---")
    st.markdown("Made with ❤️ by Harsh Raj")























# -------------------- Display Old Messages --------------------
# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         st.markdown(message["content"])

# # -------------------- Chat --------------------
# user_input = st.chat_input("Ask anything...")

# if user_input:

#     st.session_state.messages.append(
#         {
#             "role": "user",
#             "content": user_input
#         }
#     )

#     with st.chat_message("user"):
#         st.markdown(user_input)

#     with st.chat_message("assistant"):

#         if chain is None:
#             response = "Please enter a valid API key."

#         else:
#             response = chain.invoke(
#                 {
#                     "question": user_input
#                 }
#             )

#         st.markdown(response)

#     st.session_state.messages.append(
#         {
#             "role": "assistant",
#             "content": response
#         }
#     )