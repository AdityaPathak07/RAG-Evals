from functools import lru_cache
import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()


@lru_cache(maxsize=1)
def _get_rag_components() -> tuple[Any, Any, Any]:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_postgres import PGEngine, PGVectorStore
    from langchain_postgres.v2.hybrid_search_config import (
        HybridSearchConfig,
        reciprocal_rank_fusion,
    )
    from langchain_openai import OpenAIEmbeddings

    embedder = OpenAIEmbeddings(
        model="text-embedding-3-large",
        api_key=os.getenv("OPENAI_API_KEY"),
        dimensions=768,
    )
    hybrid_config = HybridSearchConfig(
        tsv_column="content_tsv",
        tsv_lang="pg_catalog.english",
        index_type="GIN",
        fusion_function=reciprocal_rank_fusion,
        fusion_function_parameters={"rrf": 60, "fetch_top_k": 8},
    )
    connection_string = (
        "postgresql+asyncpg://langchain:langchain@localhost:6024/langchain"
    )
    pg_engine = PGEngine.from_connection_string(url=connection_string)
    vector_store = PGVectorStore.create_sync(
        engine=pg_engine,
        table_name="my_pdfdocuments_hybrid",
        embedding_service=embedder,
        hybrid_search_config=hybrid_config,
    )
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    return vector_store, llm, hybrid_config


def run_rag(query: str, k: int = 5) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage, SystemMessage

    vector_store, llm, _ = _get_rag_components()
    result_content = vector_store.similarity_search(query=query, k=k)
    context = "\n\n".join(doc.page_content for doc in result_content)
    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant that answers questions based on "
                f"the context provided. context: {context}"
            )
        ),
        HumanMessage(content=query),
    ]
    result = llm.invoke(messages)
    return {
        "answer": result.content,
        "docs": result_content,
        "context": context,
    }


if __name__ == "__main__":
    sample = (
        "What are the image dimensions, color format, and number of expression "
        "categories in the FER-2013 dataset used in the study?"
    )
    print(run_rag(sample))
