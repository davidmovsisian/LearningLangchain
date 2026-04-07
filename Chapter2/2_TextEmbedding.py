from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

doc_path = Path(__file__).resolve().parent / "doc1.txt"
loader = TextLoader(str(doc_path))
doc = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
 chunk_size=100,
 chunk_overlap=20,
)
chunks = text_splitter.split_documents(doc)
embeddings_model = OpenAIEmbeddings()
embeddings = embeddings_model.embed_documents(
 [chunk.page_content for chunk in chunks]
)
# print(embeddings)