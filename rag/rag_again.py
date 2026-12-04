from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from rich import print

load_dotenv()
model = "gemini-embedding-2"
pdfPath = Path(__file__).parent.parent / "pdf/pdf.pdf"
qdrandtPath = Path(__file__).parent.parent / "qdrant_DB2"

document = PyPDFLoader(pdfPath)
docs = document.load()

chunkDocument = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=250)
chunks = chunkDocument.split_documents(documents=docs)
embeddings = GoogleGenerativeAIEmbeddings(model=model)
# vectorStore = QdrantVectorStore.from_documents(
#     documents=chunks,
#     embedding=embeddings,
#     path = str(qdrandtPath),
#     collection_name = "nnEmbedding"
# )
vectorStore = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    path = str(qdrandtPath),
    collection_name = "nnEmbedding"
)
print("RAG. Ask anything from nn segment 5 pdf")
query = input("Query: ")
res = vectorStore.similarity_search(query=query, k=3)
vectorStore.client.close()
for value in res:
    print("---------------------------------------------")
    print(value.page_content)
    print("---------------------------------------------")


