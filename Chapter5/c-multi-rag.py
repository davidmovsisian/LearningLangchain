from typing import Annotated, TypedDict, Literal
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import StateGraph, START, END, add_messages
from langchain_core.vectorstores.in_memory import InMemoryVectorStore
from langchain_core.documents import Document
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

img_path = Path(__file__).resolve().parent / "graph.png"

model_low_temp = ChatOpenAI(temperature=0.1)
model_high_temp = ChatOpenAI(temperature=0.7)
embeddings = OpenAIEmbeddings()

class State(TypedDict):
    messages: Annotated[list, add_messages]
    # input
    user_query: str
    domain: str
    # output
    documents : list[Document]
    answer: str

class Input(TypedDict):
    user_query: str

class Output(TypedDict):
    documents : list[Document]
    answer: str


@dataclass
class MedicalRecord:
    patient_id: str
    name: str
    age: int
    diagnosis: str
    medications: list
    technical_metadata: dict


@dataclass
class InsurancePolicyRecord:
    policy_id: str
    holder_name: str
    coverage_type: str
    premium_amount: float
    technical_metadata: dict


# -----------------------------
# Create Example Records
# -----------------------------

medical_record = MedicalRecord(
    patient_id="MR-001",
    name="John Doe",
    age=45,
    diagnosis="Hypertension",
    medications=["Lisinopril", "Amlodipine"],
    technical_metadata={
        "created_at": datetime.utcnow().isoformat(),
        "source_system": "Hospital-EMR",
        "version": "1.0"
    }
)

insurance_record = InsurancePolicyRecord(
    policy_id="POL-789",
    holder_name="John Doe",
    coverage_type="Full Health Coverage",
    premium_amount=249.99,
    technical_metadata={
        "created_at": datetime.utcnow().isoformat(),
        "source_system": "Insurance-DB",
        "version": "2.1"
    }
)

# -----------------------------
# Convert to JSON and Wrap in Documents
# -----------------------------

medical_doc = Document(
    page_content=json.dumps(asdict(medical_record)),
    metadata={"domain": "medical_record"}
)

insurance_doc = Document(
    page_content=json.dumps(asdict(insurance_record)),
    metadata={"domain": "insurance_policy"}
)

# Initialize vectore stores
medical_records_store = InMemoryVectorStore.from_documents([medical_doc], embeddings)
medical_records_retriever = medical_records_store.as_retriever()
insurance_policies_store = InMemoryVectorStore.from_documents([insurance_doc], embeddings)
insurance_policies_retriever = insurance_policies_store.as_retriever()

router_prompt = SystemMessage(
    """Act as a Router. You have two domains to choose from:
- medical_record: contains medical records of the patient, such as diagnosis, treatment, and prescriptions.
- insurance_policy: contains frequently asked questions about insurance policies, claims, and coverage.

Output only the domain name."""
)

def router_node(state: State) -> State:
    user_message = HumanMessage(state["user_query"])
    messages = [router_prompt, *state["messages"], user_message]
    res = model_low_temp.invoke(messages)
    return{
        "domain": res.content.strip().lower(),
        "messages": [user_message, res]
    }

def pick_retriver(state: State) -> Literal["retrieve_medical_records", "retrieve_insurance_faqs"]:
    domain = state["domain"]
    if domain == "medical_record":
        return "retrieve_medical_records"
    elif domain == "insurance_policy":
        return "retrieve_insurance_faqs"
    else:
        raise ValueError(f"Unknown domain: {domain}")
    
def retrieve_medical_records(state: State) -> State:
    documents = medical_records_retriever.invoke(state["user_query"])
    return {
        "documents": documents
    }

def retrieve_insurance_faqs(state: State) -> State:
    documents = insurance_policies_retriever.invoke(state["user_query"])
    return {
        "documents": documents
    }

medical_records_prompt = SystemMessage(
    "You are a helpful medical chatbot, who answers questions based on the patient's medical records, such as diagnosis, treatment, and prescriptions."
)

insurance_faqs_prompt = SystemMessage(
    "You are a helpful medical insurance chatbot, who answers frequently asked questions about insurance policies, claims, and coverage."
)

def generate_answer(state: State) -> State:
    domain = state["domain"]
    if domain == "medical_record":
        messages = [medical_records_prompt, *state["messages"], HumanMessage(f"Documents: {state['documents']}")]
    elif domain == "insurance_policy":
        messages = [insurance_faqs_prompt, *state["messages"], HumanMessage(f"Documents: {state['documents']}")]
    else:
        raise ValueError(f"Unknown domain: {domain}")
    
    res = model_high_temp.invoke(messages)
    return {
        "answer": res.content,
        "messages": [res]
    }

builder = StateGraph(state_schema=State, input_schema=Input, output_schema=Output)
builder.add_node("router", router_node)
builder.add_node("retrieve_medical_records", retrieve_medical_records)
builder.add_node("retrieve_insurance_faqs", retrieve_insurance_faqs)
builder.add_node("generate_answer", generate_answer)
builder.add_edge(START, "router")
builder.add_conditional_edges("router", pick_retriver)
builder.add_edge("retrieve_medical_records", "generate_answer")
builder.add_edge("retrieve_insurance_faqs", "generate_answer")
builder.add_edge("generate_answer", END)

graph = builder.compile()
graph.get_graph().draw_mermaid_png(output_file_path = img_path)

input = {"user_query": "Am I covered for COVID-19 treatment?"}
#each chunk is a dictionary representing the current state at that step. 
# The final chunk will contain the keys defined in Output (i.e., "documents" and "answer").
# for chunk in graph.stream(input):
#     print(chunk)

# result = graph.invoke(input)
# print(result["answer"])
# print(result["documents"])