# GenAI Learning Journey — LangChain, Tools, RAG & QA Chatbot

This repository is a single-file, hands-on record of my journey learning **Generative AI application development** using **LangChain**. It covers the core building blocks in the order you'd naturally learn and combine them — from basic LLM calls all the way to a working Retrieval-Augmented Generation (RAG) QA chatbot.

> 📁 All code for this project currently lives in **one file** for simplicity while learning. See the [Project Structure](#project-structure) section for how this can be modularized later.

---

## 📚 What's Inside

| # | Topic | Description |
|---|-------|-------------|
| 1 | LangChain Fundamentals | Chains, prompts, models, and output parsers |
| 2 | LLM Built-in Tools | Using LangChain's pre-built tools (search, calculator, etc.) |
| 3 | LLM Custom Tools | Writing and binding your own tools/functions to an LLM |
| 4 | RAG (Retrieval-Augmented Generation) | Loading, splitting, embedding, and retrieving documents |
| 5 | Pipelining | Chaining components together (LCEL / sequential chains) |
| 6 | QA Chatbot | A basic end-to-end question-answering chatbot combining everything above |

---

## 🧠 Learning Process (Recommended Order)

This is the order I followed (and recommend to anyone learning this stack), since each concept builds on the previous one:

### Step 1 — LangChain Basics
- Understand **what an LLM wrapper is** (`ChatOpenAI`, `ChatGoogleGenerativeAI`, `GroqAPI`, etc.)
- Learn **PromptTemplates** — how to structure reusable prompts
- Learn **Output Parsers** — converting raw LLM text into structured data (str, JSON, Pydantic)
- Build your **first simple chain**: `prompt | llm | output_parser`

### Step 2 — LLM Built-in Tools
- Understand what a "tool" means in the agentic context (a function the LLM can call)
- Explore LangChain's **pre-built tools** (e.g., web search, Wikipedia, calculator)
- Learn how to **bind tools to an LLM** (`llm.bind_tools([...])`)
- Understand **tool calling vs. function calling**

### Step 3 — Custom Tools
- Learn the `@tool` decorator to turn any Python function into an LLM-usable tool
- Understand **tool schemas** (name, description, args) — why good descriptions matter for tool selection
- Practice giving the LLM a **custom tool** (e.g., a calculator, a weather fetcher, a database lookup)
- Learn how the LLM **decides when to call a tool** vs. answer directly

### Step 4 — RAG (Retrieval-Augmented Generation)
- **Document Loading** — loading PDFs, text files, or web pages (`DocumentLoader`)
- **Text Splitting** — chunking large documents (`RecursiveCharacterTextSplitter`)
- **Embeddings** — converting text chunks into vectors
- **Vector Stores** — storing/retrieving chunks (FAISS, Chroma, Pinecone, etc.)
- **Retriever** — fetching the most relevant chunks for a query
- Understand *why* RAG is needed: grounding LLM answers in real/private data and reducing hallucination

### Step 5 — Pipelining
- Learn **LCEL (LangChain Expression Language)** — the `|` pipe syntax to compose runnables
- Combine retriever + prompt + LLM + parser into a **single pipeline**
- Understand **RunnablePassthrough**, **RunnableParallel**, and **RunnableLambda** for flexible data flow
- Learn how pipelining makes chains **modular, testable, and swappable**

### Step 6 — Building the QA Chatbot
- Combine everything: retriever (RAG) + custom/built-in tools + memory + LLM
- Add **conversation memory** so the chatbot remembers prior turns
- Wire up a simple **chat loop** (input → retrieve context → generate answer → display)
- Test with real questions against your document set

---

## 🛠️ Tech Stack

- **Python**
- **LangChain** (core framework)
- **LLM Provider** — (e.g., OpenAI / Google Gemini / Groq)
- **Vector Store** — (e.g., FAISS / Chroma)
- **Embeddings Model** — (e.g., OpenAIEmbeddings / HuggingFace)
- **Memory In llms** - (e.g., Custom memory form recent chats and previously stored in vector database)

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2. Install dependencies
```bash
pip install langchain langchain-community langchain-core faiss-cpu python-dotenv
# add/remove packages based on what your file actually imports
```

### 3. Set up environment variables
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your_api_key_here
# add any other API keys your tools/LLM provider need
```

### 4. Run the file
```bash
python main.py
```

---

## 📁 Project Structure

Currently:
```
├── your_file_name   # among them: lanchain.py, tools.py, LLMTools.py, Rag.Exp.py, qAchatBot.py
├── .env                 # API keys (not committed)
└── README.md
```

---

## 🎯 Key Concepts Learned

- ✅ Prompt engineering with `PromptTemplate` / `ChatPromptTemplate`
- ✅ Structured output parsing
- ✅ Tool calling — both built-in and custom
- ✅ Document loading, chunking, embedding, and vector search
- ✅ LCEL pipelining for composable chains
- ✅ Conversation memory basics
- ✅ Building a functional end-to-end QA chatbot

---

## 📌 Next Steps / Ideas to Extend This Project

- [ ] Add **agents** (ReAct-style) that decide which tool to use dynamically
- [ ] Add **conversation memory persistence** (across sessions, not just in-memory)
- [ ] Add a **UI** using Streamlit
- [ ] Try **multiple vector stores** and compare retrieval quality
- [ ] Add **evaluation** ( RAGAS ) to measure answer quality
- [ ] Deploy the chatbot as an API (FastAPI) or web app
- [ ] Split the single file into a modular project structure (see above)

---

## 📝 Notes

This project is part of an ongoing GenAI learning path. Concepts were learned and implemented in sequence — from foundational LangChain usage up to a working RAG-based chatbot — to build intuition for how each layer (prompting → tools → retrieval → pipelining) fits together in a real application.

---

## 📄 License

This project is for personal learning purposes. Feel free to fork and use as a reference for your own GenAI learning journey.

---

## Review us

If you find any questions or want to give your suggestions please contact me through my [linkedin](#https://linkedin.com/harshraj2121) or harsh.r2121@gmail.com