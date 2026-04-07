from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres.vectorstores import PGVector
from langchain_core.documents import Document
import uuid
from pathlib import Path

doc_path = Path(__file__).resolve().parent / "doc1.txt"
loader = TextLoader(str(doc_path))
raw_documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100,
 chunk_overlap=10)
documents = text_splitter.split_documents(raw_documents)

embeddings_model = OpenAIEmbeddings()
connection = 'postgresql+psycopg://langchain:langchain@localhost:6024/langchain'
#stores both original text data and their corresponding embeddings.
vectorstore = PGVector.from_documents(documents, embeddings_model, connection=connection)

#create a query document
query = "Explain Kubernetes"
list_sim = vectorstore.similarity_search(query, k=3)
print([l.page_content for l in list_sim])