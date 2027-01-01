
# Document Processing and RAG Business Logic

## 1. Document Upload
Users upload PDF documents through the Streamlit file uploader.

## 2. PDF Text Extraction
PyPDF2 extracts text from each PDF page. Pages without extractable text are skipped.

## 3. Text Chunking
RecursiveCharacterTextSplitter divides extracted text into chunks.

- Chunk size: 1000 characters
- Chunk overlap: 100 characters

## 4. Embedding Generation
Google Gemini embeddings convert document chunks into numerical vector representations.

## 5. Vector Storage
FAISS stores the generated embeddings and provides similarity-based retrieval.

## 6. Query Processing
When a user submits a question:
1. The retriever searches for relevant document chunks.
2. Retrieved text is combined into context.
3. LangChain constructs the prompt.
4. Gemini generates a response using the supplied context.
5. StrOutputParser formats the response.

## 7. Response Grounding
The system prompt instructs the model to answer using the uploaded document context and acknowledge when sufficient information is unavailable.

## 8. Chat Interface
Streamlit session state stores user and assistant messages for display.

Note: Previous messages are not currently passed into the RAG chain.

## 9. Document Processing Cache
Streamlit cache_resource avoids repeating document processing for cached inputs.
