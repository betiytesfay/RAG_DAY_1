import os
from dotenv import load_dotenv

# Try to import the Groq client; provide a lightweight stub if missing
try:
    from langchain_groq import ChatGroq
except Exception:
    print("Warning: optional package 'langchain_groq' not installed; using stub LLM.")

    class _DummyResponse:
        def __init__(self, content):
            self.content = content

    class ChatGroq:
        def __init__(self, *args, **kwargs):
            pass

        def invoke(self, prompt):
            text = str(prompt).strip()
            return _DummyResponse(f"(stub) {text}")

# -----------------------------
# Step 1: Load Environment Variables
# -----------------------------
load_dotenv()

# Accept several possible environment variable names (user may have named it differently)
_candidates = [
    "GROQ_API_KEY",
    "GROQ_API",
    "GROQ_KEY",
    "GROQ",
    "grok_API",
    "GROK_API",
]

groq_api_key = None
for _name in _candidates:
    _val = os.getenv(_name)
    if _val:
        groq_api_key = _val
        print(f"Using API key from env var {_name}")
        break

if not groq_api_key:
    print("Warning: GROQ API key not found in .env file; running in demo stub mode.")

# -----------------------------
# Step 2: Simulate Documents in File
# -----------------------------
documents = [
    {
        "title": "Addis Ababa University",
        "content": "Addis Ababa University was established in 1950. "
                   "It has 10 colleges. It offers undergraduate, masters, and PhD programs."
    },
    {
        "title": "Ethiopian Higher Education",
        "content": "Ethiopia has many universities including Addis Ababa University, "
                   "Jimma University, and Mekelle University."
    }
]

# -----------------------------
# Step 3: Simple Retriever
# -----------------------------


def retrieve_doc(query):
    for doc in documents:
        if query.lower() in doc["title"].lower():
            return doc["content"]
    return "No document found."


# -----------------------------
# Step 4: Initialize Groq LLM
# -----------------------------
if groq_api_key:
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0,
        groq_api_key=groq_api_key
    )
else:
    class DummyResponse:
        def __init__(self, content):
            self.content = content

    class DummyLLM:
        def invoke(self, prompt):
            text = str(prompt).strip()
            return DummyResponse(f"(stub) {text}")

    llm = DummyLLM()

# -----------------------------
# Step 5: Prompt Engineering Demo
# -----------------------------
print("=== Prompt Engineering Demo ===\n")

basic_question = "Explain Artificial Intelligence."
print("Basic Prompt Output:\n")
print(llm.invoke(basic_question).content)


improved_prompt = """
Explain Artificial Intelligence to a high school student.
Use simple language and 2 real-life examples.
"""

print("\nImproved Prompt Output:\n")
print(llm.invoke(improved_prompt).content)

# -----------------------------
# Step 6: RAG Demo
# -----------------------------
print("\n=== RAG Demo: Addis Ababa University ===\n")

user_question = "How many colleges does Addis Ababa University have?"

# WITHOUT retrieval
print("Answer WITHOUT retrieval:\n")
print(llm.invoke(user_question).content)

# WITH retrieval
context = retrieve_doc("Addis Ababa University")

rag_prompt = f"""
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{user_question}
"""

print("\nAnswer WITH retrieval (RAG):\n")
print(llm.invoke(rag_prompt).content)

# -----------------------------
# Step 7: Workflow Visualization
# -----------------------------
print("\n=== RAG Workflow ===\n")
print("""
User Question
      ↓
Retriever (search documents list)
      ↓
Retrieved Context
      ↓
Context + Question → Prompt
      ↓
Groq LLM
      ↓
Final Answer
""")
