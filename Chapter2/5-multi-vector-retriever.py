from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_postgres.vectorstores import PGVector
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_classic.retrievers.multi_vector import MultiVectorRetriever
from langchain_classic.storage import InMemoryStore
from pathlib import Path
import uuid

doc_path = Path(__file__).resolve().parent / "doc1.txt"

connection = "postgresql+psycopg://langchain:langchain@localhost:6024/langchain"
collection_name = "summaries"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

#load the text document
loader = TextLoader(doc_path)
docs = loader.load()

print("length of loaded docs: ", len(docs[0].page_content))
#Split the document into smaller
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=10)
chunks = splitter.split_documents(docs)

promt_txt = """Summarize the following text: {text}"""

promt = ChatPromptTemplate.from_template(promt_txt)
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# create a chain to summarize the chunk, to store later in vectore store.
summrize_chain = {"text": lambda x: x.page_content} | promt | llm | StrOutputParser()

# summrize chunks concurently
summaries = summrize_chain.batch(chunks, {"max_concurrency": 5})
  
# vectorstore to store the summaries and their corresponding embeddings.
vectorstore = PGVector(
    embeddings=embedding_model,
    collection_name=collection_name,
    connection=connection,
    pre_delete_collection=True, # delete the collection if it already exists to prevent duplicates
    use_jsonb=True,
)

# InMemory store to store original chunks
store = InMemoryStore()
id_key = "chunk_id" # store the original chunks in the in-memory store with a unique id

# create a multi-vector retriever
retriever = MultiVectorRetriever(
vectorstore=vectorstore,
    docstore=store,
    id_key=id_key,
)

# for each chunk create a unique id
doc_ids = [str(uuid.uuid4()) for _ in chunks]

# Each summary is linked to the original document by the doc_id
summary_docs = [
    Document(page_content=s, metadata={id_key: doc_ids[i]})
    for i, s in enumerate(summaries)
]

# Add the document summaries to the vector store for similarity search
retriever.vectorstore.add_documents(summary_docs)

# Store the original documents in the document store, linked to their summaries via doc_ids
retriever.docstore.mset(list(zip(doc_ids, chunks)))

# vector store retrieves the summaries
query = "Explain pods in Kubernetes ?"
similar_summaries = retriever.vectorstore.similarity_search(
    query, k=2)

# for each summary retrieved, we can use the id in the metadata 
# to get the original chunk from the document store
# original_docs = retriever.docstore.mget([doc.metadata[id_key] for doc in similar_summaries]) 

for sum in similar_summaries:
    print("summary: ", sum.page_content)
    # retrieve the original chunk from the document store using the id in the metadata
    original_doc = retriever.docstore.mget([sum.metadata[id_key]])[0]
    print("original doc: ", original_doc.page_content if original_doc else None)



