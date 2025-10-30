import os
from dotenv import load_dotenv
from llama_index.readers.web import SimpleWebPageReader
from llama_index.core import VectorStoreIndex, Settings

# --- UPDATED IMPORTS ---
from llama_index.llms.azure_openai import AzureOpenAI
# Import the open-source embedding model
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# --- END UPDATED IMPORTS ---

# Load environment variables from .env file
load_dotenv()

try:
    # --- Load Azure LLM Credentials ---
    azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
    azure_api_base = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    llm_deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")

    if not all([azure_api_key, azure_api_base, azure_api_version, llm_deployment_name]):
        raise ValueError("One or more Azure OpenAI LLM environment variables are missing.")
    
    # --- 1. CONFIGURE AZURE LLM ---
    llm = AzureOpenAI(
        model="gpt-4",  # This is the model type, not the deployment name
        deployment_name=llm_deployment_name,
        azure_endpoint=azure_api_base,
        api_key=azure_api_key,
        api_version=azure_api_version,
    )

    # --- 2. CONFIGURE OPEN-SOURCE EMBEDDING MODEL ---
    # This will automatically download the model "BAAI/bge-small-en-v1.5"
    # the first time you run it.
    embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )

    # --- 3. SET GLOBALLY FOR LLAMA-INDEX ---
    Settings.llm = llm
    Settings.embed_model = embed_model
    # --- END CONFIGURATION ---

except Exception as e:
    print(f"Error loading environment variables or configuring models: {e}")
    exit()

def main(url: str) -> None:
    print(f"Loading data from {url}...")
    documents = SimpleWebPageReader(html_to_text=True).load_data(urls=[url])
    
    print("Creating index... (This will use the open-source BGE embedding model)")
    # This now uses the local Settings.embed_model
    index = VectorStoreIndex.from_documents(documents)
    
    print("Creating query engine...")
    # This now uses the Azure Settings.llm
    query_engine = index.as_query_engine()
    
    print("Querying index...")
    response = query_engine.query("Provide a concise summary of the content on this webpage.")
    
    print("\n--- Summary of the webpage ---")
    print(response)
    print("------------------------------")

if __name__ == "__main__":
    test_url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
    main(test_url)