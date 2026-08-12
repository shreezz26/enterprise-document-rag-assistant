import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Setup Streamlit UI (Modern & Attractive)
st.set_page_config(page_title="Enterprise Document AI", page_icon="📄", layout="wide")

st.title("📄 Enterprise Document AI Assistant")
st.caption("Upload a technical document and chat with it in real-time.")

# Initialize chat history in the session memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for Configuration and Uploads
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter Google Gemini API Key", type="password")
    
    st.divider()
    
    st.header("📂 Document Upload")
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
    
    st.divider()
    
    # Add a button so you can manually clear the chat history without restarting the app
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Helper function to format retrieved documents
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Cache the document processing so it only happens once per file upload
@st.cache_resource(show_spinner=False)
def process_document(file):
    pdf_reader = PdfReader(file)
    document_text = ""
    for page in pdf_reader.pages:
        extracted = page.extract_text()
        if extracted:
            document_text += extracted
            
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_text(document_text)
    
    # Using the latest 2026 Embedding Model
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    return vector_store.as_retriever()

# Main Application Logic
if uploaded_file and api_key:
    os.environ["GOOGLE_API_KEY"] = api_key
    
    with st.spinner("Processing document into memory..."):
        retriever = process_document(uploaded_file)
        
    # Setup the modern LCEL RAG Chain
    llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0.2)
    
    system_prompt = (
        "You are a highly capable technical assistant. Use the provided context from the uploaded document "
        "to answer the user's question accurately. If the answer is not contained in the context, "
        "simply state that you do not have enough information."
        "\n\nContext:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    st.success("✅ Document processed and ready!")
    st.markdown("---")
    
    # Display existing chat messages from the session state
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat Input Widget for the user
    if user_query := st.chat_input("Ask a question about the uploaded document..."):
        
        # 1. Display the user's question on the screen
        st.chat_message("user").markdown(user_query)
        
        # 2. Add the user's question to the session memory
        st.session_state.messages.append({"role": "user", "content": user_query})

        # 3. Generate the AI's response
        with st.spinner("Analyzing document..."):
            response = rag_chain.invoke(user_query)
            
        # 4. Display the AI's response on the screen
        with st.chat_message("assistant"):
            st.markdown(response)
            
        # 5. Add the AI's response to the session memory
        st.session_state.messages.append({"role": "assistant", "content": response})

elif not api_key:
    st.info("👋 Welcome! Please enter your Gemini API Key in the sidebar to begin.")