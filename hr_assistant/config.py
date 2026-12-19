"""All settings for our app live application, in one place"""

import os 
from dotenv import load_dotenv

load_dotenv()

# Environment variables 
groq_api_key = os.getenv("GROQ_API_KEY")
jina_api_key = os.getenv("JINA_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")
openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
redis_url = os.getenv("REDIS_URL")

#Guard
GUARD_MODEL_NAME = "openai/gpt-oss-safeguard-20b"

# Gateway (LiteLLM)
GATEWAY_TIMEOUT_SECONDS = 30.0
GATEWAY_MAX_RETRIES = 2
GATEWAY_COOLDOWN_SECONDS = 60
GATEWAY_ALLOWED_FAILS = 2
GATEWAY_CACHE_TTL_SECONDS = 3600
CHAT_FALLBACK_GROQ_MODEL = "llama-3.1-8b-instant"
GEMINI_FALLBACK_MODEL = "gemini/gemini-2.5-flash"
OPENROUTER_FALLBACK_MODEL = "openrouter/meta-llama/llama-3.3-70b-instruct:free"

# VECTOR_STORE
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME")

# TRACING
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT")

# Define path - vector_store or data 
file_path = os.path.join('data', 'HR_Data.txt')
vec_store_path = os.path.join('data', 'faiss_index')

# Models 
LLM_model = "openai/gpt-oss-120b"
Embeddings_model = "jina-embeddings-v4"

# Chunk / Splitter config
chunk_size = 500
chunk_overlap = 50

# Retrieval
top_k = 5

# System instructions
system_prompt = "You are a professional HR assistant who answers employee and recruitment questions accurately using the provided HR knowledge base, protects confidential information, never invents policies, and escalates sensitive or company-specific issues to authorized HR personnel."

def check_api_key() :
    if not groq_api_key :
        raise ValueError("Missing GROQ api key")
    if not jina_api_key :
        raise ValueError("Missing JINA api key")

# Evaluation
JUDGE_MODEL_NAME = "openai/gpt-oss-120b"