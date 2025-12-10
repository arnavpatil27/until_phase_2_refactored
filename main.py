"""
Main entry point for the RAG system
"""

from application.builders.pipeline_builder import RAGPipelineBuilder


def main():
    """
    Main function - demonstrates how to build and use the RAG pipeline
    """
    # TODO: Build pipeline using builder pattern
    # pipeline = (RAGPipelineBuilder()
    #     .with_vector_store(host="localhost", port=8080)
    #     .with_embedder("sentence-transformers")
    #     .with_retrieval_strategy("hybrid")
    #     .with_caching(cache_size=100)
    #     .with_timing()
    #     .with_reranker("cross-encoder")
    #     .with_llm(primary="ollama", fallback="gemini")
    #     .build())
    
    # TODO: Query the pipeline
    # response = pipeline.query("What are positive statements about economy?", top_k=5)
    # print(f"Answer: {response.answer}")
    # print(f"Sources: {len(response.sources)}")
    # print(f"Time: {response.metrics.total_time_ms}ms")
    
    print("RAG System - Ready for implementation!")


if __name__ == "__main__":
    main()
