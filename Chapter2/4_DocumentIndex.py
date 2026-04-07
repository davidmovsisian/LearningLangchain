# example of documents indexing vector database 
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres.vectorstores import PGVector
from langchain_classic.indexes import SQLRecordManager, index

connection = "postgresql+psycopg://langchain:langchain@localhost:6024/langchain"
collection_name = "my_docs"
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
namespace = "my_docs_namespace"

vectorstore = PGVector(
    embeddings=embeddings_model,
    connection=connection, 
    collection_name=collection_name, 
    use_jsonb=True,
)

record_manager = SQLRecordManager(
    namespace,
    db_url="postgresql+psycopg://langchain:langchain@localhost:6024/langchain"
)

# Create the schema if it doesn't exist
record_manager.create_schema()

# Create documents
docs = [
 Document(page_content='there are cats in the pond', metadata={
 "id": 1, "source": "cats.txt"}),
 Document(page_content='ducks are also found in the pond', metadata={
 "id": 2, "source": "ducks.txt"}),
]

# Index the documents
index_1 = index(
    docs, 
    record_manager,
    vectorstore,
    cleanup="incremental", # prevent duplicate documents
    source_id_key="source", # use the source field as the source_id
)

print("Index attempt 1:", index_1)

# second time you attempt to index, it will not add the documents again
index_2 = index(
 docs,
 record_manager,
 vectorstore,
 cleanup="incremental",
 source_id_key="source",
)

print("Index attempt 2:", index_2)

# If we mutate a document, the new version will be written and all old
# versions sharing the same source will be deleted.
docs[0].page_content = "I just modified this document!"
index_3 = index(
 docs,
 record_manager,
 vectorstore,
 cleanup="incremental",
 source_id_key="source",
)
print("Index attempt 3:", index_3)