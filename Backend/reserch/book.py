import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(__file__)
load_dotenv()
pine_api_key = os.getenv("PINECODE_API_KEY")
mistrial_api_key= os.getenv("MISTRAL_API_KEY")
# print(mistrial_api_key)

os.environ["PINECONE_API_KEY"] = pine_api_key
os.environ["MISTRAL_API_KEY"] = mistrial_api_key




medical_book = os.path.abspath(
    os.path.join(BASE_DIR, "../../data/medical.pdf")
)

def load_medical_book(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    return docs


docs = load_medical_book(medical_book)


# def chunk_docs(docs):
#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=100
#     )
#     return text_splitter.split_documents(docs)

# chunked_docs = chunk_docs(docs)

# filtered_docs = [
#     {
#         "page_content": doc.page_content,
#     }
#     for doc in chunked_docs
# ]

# print(filtered_docs[:20])


# higging face model 

# sentences = ["This is an example sentence"]

# model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
# embeddings = model.encode(sentences)
# print(len(embeddings))


# db setup

from pinecone import Pinecone
pc = Pinecone(api_key=pine_api_key)
index_name = "medical_chatbot"
if not pc.has_index(index_name):
    pc.create_index_for_model(
        name=index_name,
        # dimension=2,
        metrix="consine",
        cloud="aws",
        region="us-east-1",
        # embed={
        #     "model":"llama-text-embed-v2",
        #     "field_map":{"text": "chunk_text"}
        # }
    )

    dense_index = pc.Index(index_name)
