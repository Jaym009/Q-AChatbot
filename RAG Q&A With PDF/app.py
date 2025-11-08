import streamlit as st
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# Load environment variables
load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Streamlit UI
st.title("📄🤖 Chat with your PDFs (Conversational RAG with PDF and Chat History)")
st.write("Upload your PDF and ask questions — powered by Groq + Chroma + HuggingFace Embeddings.")

# API key input
api_key = st.text_input("Enter your Groq API Key:", type="password")
if not api_key:
    st.warning("Please enter your Groq API Key to proceed.")
    st.stop()

# Initialize LLM
llm = ChatGroq(api_key=api_key, model_name="meta-llama/llama-4-scout-17b-16e-instruct")

# Session handling
session_id = st.text_input("Session ID:", value="default_session")
if "store" not in st.session_state:
    st.session_state.store = {}
if "history" not in st.session_state:
    st.session_state.history = ChatMessageHistory(session_id=session_id)

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"], accept_multiple_files=False)

if uploaded_file:
    # --- Save uploaded file to a temporary directory ---
    temp_dir = os.path.join(os.getcwd(), "temp_files")
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, uploaded_file.name)
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success(f"File saved to: {temp_path}")

    # --- Load and process the PDF ---
    loader = PyPDFLoader(temp_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    # --- Create or get vectorstore ---
    if session_id not in st.session_state.store:
        vector_store = Chroma.from_documents(chunks, embeddings)
        st.session_state.store[session_id] = vector_store
    else:
        vector_store = st.session_state.store[session_id]

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    # --- Chat section ---
    user_input = st.text_input("Ask a question about your document:")

    if user_input:
        # ✅ Updated retriever call for LC 0.3+
        results = retriever.invoke(user_input)

        # Combine context from retrieved documents
        context = "\n\n".join([doc.page_content for doc in results])

        # Build the LLM prompt
        prompt = f"""
        You are a helpful assistant. Use the following context to answer the user's question.
        If the answer is not contained within the context, say "I couldn't find that in the document."

        Context:
        {context}

        Chat History:
        {st.session_state.history.messages}

        Question: {user_input}

        Answer:
        """

        # Query the LLM
        response = llm.invoke(prompt)

        # Update chat history
        st.session_state.history.add_user_message(user_input)
        st.session_state.history.add_ai_message(response.content)

        # Display result
        st.markdown(f"**Answer:** {response.content}")

        # Optionally show retrieved context
        with st.expander("🔍 View Retrieved Context"):
            st.write(context)

else:
    st.info("Please upload a PDF to start chatting.")
