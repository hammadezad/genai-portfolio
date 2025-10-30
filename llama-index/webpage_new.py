# Import standard Python libraries for environment variables and OS interaction
import os
from dotenv import load_dotenv

# --- LlamaIndex Imports (Corrected for modern structure) ---
# FIX 1: Corrected path for SimpleWebPageReader 
from llama_index.readers.web import SimpleWebPageReader 

# Corrected path for core components (VectorStoreIndex)
from llama_index.core import VectorStoreIndex
from llama_index.core import Settings

# FIX 2: Correct import path for the LlamaIndex AzureOpenAI LLM wrapper
# The package name likely consolidated to llama-index-llms-openai.
from llama_index.llms.openai import OpenAI as LlamaIndexAzureOpenAI 

# FIX 3 (NEW): Import for the Azure OpenAI Embedding Model
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
# NOTE: You will need to install the corresponding packages for these imports.

# --- Configuration & Environment Setup ---

load_dotenv()

# Load and validate environment variables
try:
    azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
    azure_api_base = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME") 
    
    # You MUST also define your embedding deployment name in the .env file
    embedding_deployment_name = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME") 
    
    if not all([azure_api_key, azure_api_base, azure_api_version, deployment_name, embedding_deployment_name]):
        raise ValueError("One or more Azure OpenAI environment variables are missing (LLM or Embedding).")
    
except Exception as e:
    # Use a print statement instead of raising an external error in the try block's scope
    print(f"Environment Error: {e}")
    # We exit here because the program cannot proceed without credentials
    exit()


def main(url: str) -> None:
    # 1. Initialize LLM/Embedding Settings
    
    # 1a. Initialize the LLM for QUERYING
    llm = LlamaIndexAzureOpenAI(
        model=deployment_name,  
        api_key=azure_api_key,
        api_base=azure_api_base,
        api_version=azure_api_version,
        temperature=0,
        api_type="azure", 
    )
    
    # 1b. Initialize the Embedding Model for INDEXING (The fix for the traceback!)
    embed_model = AzureOpenAIEmbedding(
        model=embedding_deployment_name, # Your model deployment name (e.g., 'text-embedding-ada-002-deployment')
        api_key=azure_api_key,
        api_base=azure_api_base,
        api_version=azure_api_version,
        api_type="azure",
    )

    # Set the models for global use in the RAG pipeline
    Settings.llm = llm
    Settings.embed_model = embed_model
    
    # 2. Data Loading (Scraping)
    print(f"Scraping URL: {url}...")
    reader = SimpleWebPageReader(html_to_text=True)
    documents = reader.load_data(urls=[url])
    
    # 3. Index Creation (Vector Store Step)
    # This step now uses Settings.embed_model (AzureOpenAIEmbedding) instead of defaulting to OpenAI
    print("--- Creating Vector Store Index ---")
    index = VectorStoreIndex.from_documents(documents)
    
    # 4. Querying
    query_engine = index.as_query_engine()
    
    response = query_engine.query("Provide a concise summary of the content on this webpage.")
    
    # 5. Output
    print("\nSummary of the webpage:")
    print("-----------------------------------")
    print(response.response)
    print("-----------------------------------")


if __name__ == "__main__":
    test_url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
    
    # You MUST add 'AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME' to your .env file!
    #
    # FIX: Run these commands in your terminal to ensure all dependencies are met:
    # pip install llama-index-llms-openai
    # pip install llama-index-readers-web
    # pip install llama-index-embeddings-azure-openai
    #
    main(test_url)
