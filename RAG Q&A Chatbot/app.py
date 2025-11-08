import streamlit as st
import os
import time
from dotenv import load_dotenv

# LangChain imports
from langchain_groq import ChatGroq
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# Load environment variables
load_dotenv()

# Set Groq API key
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
groq_api_key = os.getenv("GROQ_API_KEY")

# Initialize LLM (Groq Llama 4)
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="meta-llama/llama-4-scout-17b-16e-instruct",
)

# Define RAG prompt template
prompt = ChatPromptTemplate.from_template(
    """
    You are an intelligent research assistant.
    Answer the question strictly based on the provided context.
    Be concise and accurate.
    
    <context>
    {context}
    </context>
    
    Question: {input}
    """
)

# Function to create FAISS vector embeddings
def create_vector_embedding():
    if "vectors" not in st.session_state:
        with st.spinner("🔄 Creating embeddings, please wait..."):
            st.session_state.embeddings = OllamaEmbeddings(model="nomic-embed-text")
            st.session_state.loader = PyPDFDirectoryLoader("research_papers")
            st.session_state.docs = st.session_state.loader.load()

            # Split documents
            st.session_state.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=200
            )
            st.session_state.final_documents = (
                st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
            )

            # Create FAISS index
            st.session_state.vectors = FAISS.from_documents(
                st.session_state.final_documents, st.session_state.embeddings
            )
        st.success("✅ Vector database is ready!")

# Streamlit UI
st.title("📚 RAG Document Q&A with Groq (Llama 4) + Ollama Embeddings")

user_prompt = st.text_input("🔍 Ask a question from your research papers")

# Create embedding button
if st.button("⚙️ Create Document Embeddings"):
    create_vector_embedding()

# Generate answer (no chains — uses LCEL instead)
if user_prompt:
    if "vectors" not in st.session_state:
        st.warning("⚠️ Please create document embeddings first!")
    else:
        retriever = st.session_state.vectors.as_retriever(search_kwargs={"k": 3})

        # Step 1: Retrieve context
        rag_chain = (
            {"context": retriever | (lambda docs: "\n\n".join([d.page_content for d in docs])),
             "input": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        with st.spinner("🤔 Thinking..."):
            start = time.process_time()
            response = rag_chain.invoke(user_prompt)
            elapsed = time.process_time() - start

        st.success(f"✅ Answer generated in {elapsed:.2f} seconds!")
        st.markdown(f"### 🧾 **Answer:**\n{response}")
