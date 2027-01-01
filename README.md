# Enterprise Document AI Assistant – RAG Pipeline

An AI-powered PDF question-answering application built using Python, Streamlit, LangChain, FAISS, and Google Gemini. The application retrieves relevant document content and generates context-grounded answers to user queries.

## 1. Project Overview

Enterprise Document AI Assistant enables users to upload technical PDF documents and interact with their content through a conversational interface.

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant document chunks and provide answers based on the uploaded document.

### Key Features

- Upload technical PDF documents.
- Extract text from PDF files.
- Split documents into manageable semantic retrieval chunks.
- Generate document embeddings using Google Gemini.
- Store and retrieve document vectors using FAISS.
- Generate context-grounded answers using Gemini LLM.
- Maintain chat history using Streamlit session state.
- Cache document processing to reduce repeated processing.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | Interactive user interface |
| PyPDF2 | PDF text extraction |
| LangChain | RAG pipeline orchestration |
| RecursiveCharacterTextSplitter | Document chunking |
| Google Gemini Embeddings | Text embedding generation |
| FAISS | Vector similarity search |
| Gemini LLM | Context-grounded answer generation |

## 3. System Architecture

The application follows a Retrieval-Augmented Generation workflow.

1. Document Upload: Users upload PDF documents through Streamlit.
2. Text Extraction: PyPDF2 extracts text from available PDF pages.
3. Text Chunking: RecursiveCharacterTextSplitter divides the extracted content into 1,000-character chunks with 100-character overlap.
4. Embedding Generation: Google Gemini generates vector representations of document chunks.
5. Vector Storage: FAISS stores the generated embeddings and supports similarity-based retrieval.
6. Context Retrieval: The retriever identifies relevant document chunks for user queries.
7. Answer Generation: LangChain LCEL passes the retrieved context and user question to the Gemini LLM.
8. Response Display: The generated answer is displayed in the Streamlit chat interface.

## 4. Retrieval-Augmented Generation Implementation

The application implements an LCEL-based RAG pipeline using:

- FAISS as the vector store.
- Google Gemini embeddings for semantic document representation.
- LangChain retrievers for relevant context retrieval.
- ChatPromptTemplate for prompt construction.
- Gemini LLM for response generation.
- StrOutputParser for response formatting.

The system prompt instructs the model to answer using the uploaded document and acknowledge when the required information is unavailable in the retrieved context.

## 5. Document Processing Configuration

| Parameter | Value |
|---|---|
| Chunk size | 1,000 characters |
| Chunk overlap | 100 characters |
| PDF extraction | PyPDF2 |
| Embedding model | gemini-embedding-2 |
| Vector database | FAISS |
| LLM | Gemini |
| LLM temperature | 0.2 |

## 6. Installation and Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd enterprise-document-ai-assistant
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 7. Configure Google Gemini API

Obtain an API key through Google AI Studio.

The application accepts the API key through a password-type input field in the Streamlit sidebar.

Never commit API keys or other credentials to GitHub.

## 8. Run the Application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in the terminal.

Upload a PDF, enter your Gemini API key, and start asking questions about the document.

## 9. Dependencies

```text
streamlit
langchain
langchain-google-genai
langchain-community
langchain-text-splitters
faiss-cpu
PyPDF2
```

## 10. Current Limitations and Future Enhancements

- Add source citations with page-level references.
- Implement actual conversational context in the RAG chain.
- Add document upload validation and error handling.
- Evaluate retrieval quality using a labelled question-answer dataset.
- Add support for scanned PDFs through OCR.
- Introduce persistent vector storage.
- Add FastAPI backend integration.
- Implement Docker-based deployment.

## 11. Author

Developed by Shreelekha Behara.

GitHub: https://github.com/shreezz26

