from flask import Flask, render_template, jsonify, request, session
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from src.helper import download_hugging_face_embeddings
from src.prompt import system_prompt
import os, uuid, traceback

# ── Setup ─────────────────────────────────────────────────────────────────────
load_dotenv()
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET", "medai-secret-key-2024")

# ── COOKIE FIX: makes browser send session cookie on every AJAX request ───────
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_HTTPONLY'] = True

# ── Vector Store ──────────────────────────────────────────────────────────────
embeddings = download_hugging_face_embeddings()
docsearch  = PineconeVectorStore.from_existing_index(
    index_name="medicalbot", embedding=embeddings
)
retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 5})

# ── LLM ───────────────────────────────────────────────────────────────────────
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.4)

# ── Prompt ────────────────────────────────────────────────────────────────────
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt + "\n\nContext from documents:\n{context}"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

# ── RAG Chain ─────────────────────────────────────────────────────────────────
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

inner_chain = (
    RunnablePassthrough.assign(
        context=lambda x: format_docs(retriever.invoke(x["input"]))
    )
    | prompt
    | llm
    | StrOutputParser()
)

# ── Per-session history store ─────────────────────────────────────────────────
store: dict[str, ChatMessageHistory] = {}

def get_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

conversational_rag = RunnableWithMessageHistory(
    inner_chain,
    get_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.before_request
def ensure_session():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())

@app.route("/")
def index():
    sid = session.get("sid")
    if sid and sid in store:
        store[sid] = ChatMessageHistory()
    return render_template("chat.html")

@app.route("/get", methods=["POST"])
def chat():
    msg = request.form.get("msg", "").strip()
    if not msg:
        return jsonify({"response": "Please enter a message."}), 400

    sid = session.get("sid")
    if not sid:
        return jsonify({"response": "⚠️ Session expired. Please refresh the page."}), 400

    try:
        result = conversational_rag.invoke(
            {"input": msg},
            config={"configurable": {"session_id": sid}},
        )
        return jsonify({"response": result})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"response": f"⚠️ Error: {str(e)}"}), 500

@app.route("/history", methods=["GET"])
def get_chat_history():
    sid = session.get("sid")
    if not sid or sid not in store:
        return jsonify([])
    return jsonify([
        {"role": m.type, "content": m.content}
        for m in store[sid].messages
    ])

@app.route("/clear", methods=["POST"])
def clear():
    sid = session.get("sid")
    if sid:
        store[sid] = ChatMessageHistory()
    return jsonify({"status": "cleared"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)