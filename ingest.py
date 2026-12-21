from dotenv import load_dotenv
load_dotenv()
import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_postgres import PGEngine, PGVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_postgres.v2.hybrid_search_config import (
    HybridSearchConfig,
    reciprocal_rank_fusion,
)

# PDF load
loader = PyPDFDirectoryLoader(
    path="./PDF",
    glob="**/*.pdf"
)
pdf = loader.load()

# Text split
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_docs = text_splitter.split_documents(pdf)

# print(len(split))

# Embedding  
embedder = OpenAIEmbeddings(
    model="text-embedding-3-large", 
    api_key= os.getenv("OPENAI_API_KEY"),
    dimensions=768
)

# vector db ingection
CONNECTION_STRING = (
    "postgresql+asyncpg://langchain:langchain@localhost:6024/langchain"
)
pg_engine = PGEngine.from_connection_string(url=CONNECTION_STRING)

#hybrid config
hybrid_config = HybridSearchConfig(
   tsv_column="content_tsv",
   tsv_lang="pg_catalog.english",
   index_type="GIN",
   fusion_function=reciprocal_rank_fusion,
   fusion_function_parameters= {
       "rrf": 60,
       "fetch_top_k": 8
   }
)

# Create a new table
pg_engine.init_vectorstore_table(
    table_name = "my_pdfdocuments_hybrid",
    vector_size=768,
    hybrid_search_config=hybrid_config
)

# creating vector db
vector_store = PGVectorStore.create_sync(
    engine=pg_engine,
    table_name="my_pdfdocuments_hybrid",
    embedding_service=embedder,
    hybrid_search_config=hybrid_config
)

vector_store.add_documents(documents=split_docs)
