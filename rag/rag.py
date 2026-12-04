from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from rich import print
from pathlib import Path


load_dotenv()

document = PyPDFLoader("../pdf/pdf.pdf")
docs = document.load()
spliter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap = 200)
chunk = spliter.split_documents(documents=docs)

embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
path = Path(__file__).parent.parent / "qdrant_DB"

vectore_store = QdrantVectorStore.from_existing_collection(
    embedding=embedding,
    path = str(path),
    collection_name="pdf_collection",
    output_dimensionality=3072, 
)

res = vectore_store.similarity_search(query=" Lack of Translation Invariance in ANN", k=5)
vectore_store.client.close()
for doc in res:
    print(doc.page_content)
