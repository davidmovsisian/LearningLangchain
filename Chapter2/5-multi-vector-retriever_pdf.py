from langchain_community.document_loaders import UnstructuredPDFLoader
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
import shutil
import uuid

# multi modal retriever supporting pdf files

doc_path = Path(__file__).resolve().parent / "report.pdf"

connection = "postgresql+psycopg://langchain:langchain@localhost:6024/langchain"
collection_name = "multi_modal_summaries"
embedding_model = OpenAIEmbeddings()

# 1. Load and Partition the PDF
# 'mode="elements"' tells unstructured to identify 'Table' vs 'NarrativeText'
# Use OCR only when Tesseract is available, otherwise fall back to fast parsing.
# tesseract_available = shutil.which("tesseract") is not None
loader = UnstructuredPDFLoader(
    doc_path,
    mode="elements",
    strategy="hi_res", #if tesseract_available else "fast",
    languages=["eng"],
)
raw_elements = loader.load()
types = set(el.type for el in raw_elements)
print(f"Identified element types: {types}")

# 2. Separate tables and text chunks
tables = [el for el in raw_elements if el.type == "Table"]
text_chunks = [el for el in raw_elements if el.type == "NarrativeText"]

# 3. Summarize text chunks
promt_txt = """You are an assistant tasked with summarizing tables and text. 
Give a concise summary of the table or text chunk that is optimized for retrieval.
Table or text: {element}"""

promt = ChatPromptTemplate.from_template(promt_txt)
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
output_parser = StrOutputParser()

summaries_chain = {"element": lambda x: x} | promt | llm | output_parser

table_summaries = summaries_chain.batch([table.page_content for table in tables], {"max_concurrency": 5})
text_summaries = summaries_chain.batch([text.page_content for text in text_chunks], {"max_concurrency": 5})

# 4. Initialize Multi-Vector Retriever
vector_store = PGVector(
    embeddings=embedding_model,
    collection_name=collection_name,
    connection=connection,
    pre_delete_collection=True, # delete the collection if it already exists to prevent duplicates
    use_jsonb=True
)

store = InMemoryStore()
id_key = "doc_id"

retriever = MultiVectorRetriever(
    vectorstore=vector_store, 
    docstore=store, 
    id_key=id_key)

# 5. Indexing Logic
def add_to_retriever(retriever, content_list, summary_list):
    docs_id = [str(uuid.uuid4()) for _ in content_list]
    summary_docs = [
        Document(page_content=summary, metadata={id_key: docs_id[i]})
        for i, summary in enumerate(summary_list)
    ]
    retriever.vectorstore.add_documents(summary_docs)
    retriever.docstore.mset_many(list(zip(docs_id, content_list)))

add_to_retriever(retriever, tables, table_summaries)
add_to_retriever(retriever, text_chunks, text_summaries)

# 6. Usage
query = "What were the financial results in the profit table?"
retrieved_docs = retriever.invoke(query)

# If it retrieved a table, you can access the original structure
print(f"Retrieved {len(retrieved_docs)} documents.")
print("First doc content snippet:", retrieved_docs[0].page_content[:100])