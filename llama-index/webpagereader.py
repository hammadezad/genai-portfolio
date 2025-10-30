import os
from openai import AzureOpenAI
from dotenv import load_dotenv
from llama_index.readers.web import SimpleWebPageReader
import llama_index
from llama_index.core import VectorStoreIndex



load_dotenv()



try:
    azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
    azure_api_base = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION")
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
    if not all([azure_api_key, azure_api_base, azure_api_version, deployment_name]):
        raise ValueError("One or more Azure OpenAI environment variables are missing.")
    
except Exception as e:
    raise EnvironmentError("Failed to load Azure OpenAI environment variables.") from e
    exit()

def main(url: str) -> None:
    documents = SimpleWebPageReader(html_to_text=True).load_data(urls=[url])
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()
    response = query_engine.query("Provide a concise summary of the content on this webpage.")
    print("Summary of the webpage:")

    print(response)

if __name__ == "__main__":
    test_url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
    main(test_url)