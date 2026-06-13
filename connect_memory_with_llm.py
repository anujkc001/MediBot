import os
from huggingface_hub import InferenceClient
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

# Step 1: Setup LLM 
HF_TOKEN = os.environ.get("HF_TOKEN")
HUGGINGFACE_REPO_ID = "HuggingFaceH4/zephyr-7b-beta"

class HuggingFaceInferenceLLM:
    """A clean custom wrapper to make the native HF client compatible with LangChain pipelines"""
    def __init__(self, repo_id, token):
        self.client = InferenceClient(model=repo_id, token=token)
        
    def invoke(self, prompt, *args, **kwargs):
        
        prompt_str = str(prompt)
        response = self.client.text_generation(
            prompt_str,
            temperature=0.5,
            max_new_tokens=512
        )
        return response
        
    def __or__(self, other):
        
        return RunnablePassthrough() | self | other

def load_llm(huggingface_repo_id):
    return HuggingFaceInferenceLLM(repo_id=huggingface_repo_id, token=HF_TOKEN)

# Step 2: Custom Prompt 
CUSTOM_PROMPT_TEMPLATE = """Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer. 
Dont provide anything out of the given context

Context: {context}
Question: {question}

Start the answer directly. No small talk please."""

def set_custom_prompt(custom_prompt_template):
    return PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])

# Load Database
DB_FAISS_PATH = "vectorstore/db_faiss"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)


retriever = db.as_retriever(search_kwargs={'k': 3})
llm = load_llm(HUGGINGFACE_REPO_ID)
prompt_template = set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Create  RAG Chain 
rag_chain = (
    {
        "context": retriever | format_docs, 
        "question": RunnablePassthrough()
    }
    | prompt_template
    | llm
    | StrOutputParser()
)

user_query = input("Write Query Here: ")


source_documents = retriever.invoke(user_query)

# Run the chain to generate the answer
print("\nThinking...")
result = rag_chain.invoke(user_query)

# Print Results
print("\n" + "="*30 + " RESULT " + "="*30)
print(result)

print("\n" + "="*26 + " SOURCE DOCUMENTS " + "="*26)
for i, doc in enumerate(source_documents, 1):
    source_name = doc.metadata.get('source', 'Unknown Source')
    print(f"[{i}] Source: {source_name}")
    print(f"Content snippet: {doc.page_content[:150]}...\n")


