"""
WeaviateAdapter - Adapter for Weaviate vector database

This adapter implements the VectorStore interface for Weaviate,
providing vector search, keyword search, and hybrid search capabilities.

Design Pattern: Adapter Pattern (adapts Weaviate API to VectorStore interface)
SOLID Principles:
- Single Responsibility: Only handles Weaviate database operations
- Dependency Inversion: Implements VectorStore abstraction
"""

import logging
from typing import List, Dict, Any, Optional
import numpy as np
from core.interfaces import VectorStore

# Weaviate imports (external dependency)
try:
    import weaviate
    from weaviate.classes.query import Filter, MetadataQuery
    WEAVIATE_AVAILABLE = True
except ImportError:
    WEAVIATE_AVAILABLE = False


class WeaviateAdapter(VectorStore):
    """
    Adapter for Weaviate vector database.
    
    Implements the VectorStore interface for Weaviate, providing:
    - Vector similarity search
    - BM25 keyword search
    - Hybrid search (vector + keyword)
    - Metadata filtering
    
    Attributes:
        host (str): Weaviate server host
        port (int): Weaviate server port
        collection_name (str): Name of the Weaviate collection
    """
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 8080,
        scheme: str = "http",
        collection_name: str = "PoliticalStatements"
    ):
        """
        Initialize Weaviate adapter.
        
        Args:
            host (str): Weaviate server host
            port (int): Weaviate server port
            scheme (str): Connection scheme (http/https)
            collection_name (str): Weaviate collection name
            
        Raises:
            ImportError: If weaviate-client package is not installed
            RuntimeError: If connection to Weaviate fails
        """
        if not WEAVIATE_AVAILABLE:
            raise ImportError(
                "weaviate-client package not installed. "
                "Install with: pip install weaviate-client"
            )
        
        self.host = host
        self.port = port
        self.scheme = scheme
        self.collection_name = collection_name
        
        self.logger = logging.getLogger(__name__)
        
        # Connect to Weaviate
        try:
            url = f"{scheme}://{host}:{port}"
            self._client = weaviate.connect_to_custom(
                http_host=host,
                http_port=port,
                http_secure=(scheme == "https"),
                grpc_host=host,
                grpc_port=50051,
                grpc_secure=(scheme == "https")
            )
            
            # Get collection reference
            self._collection = self._client.collections.get(collection_name)
            
            self.logger.info(f"WeaviateAdapter connected to {url}, collection: {collection_name}")
            
        except Exception as e:
            self.logger.error(f"Failed to connect to Weaviate: {e}")
            raise RuntimeError(f"Weaviate connection failed: {e}")
    
    def vector_search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform pure vector similarity search.
        
        Args:
            query_vector (np.ndarray): Query embedding vector
            top_k (int): Number of results to return
            filters (Optional[Dict[str, Any]]): Metadata filters
            
        Returns:
            List[Dict[str, Any]]: Retrieved documents with scores
            
        Raises:
            ValueError: If query_vector is invalid
            RuntimeError: If search fails
        """
        # Validate input
        if query_vector is None or len(query_vector) == 0:
            raise ValueError("query_vector cannot be None or empty")
        
        if not isinstance(query_vector, np.ndarray):
            query_vector = np.array(query_vector)
        
        try:
            # Build Weaviate filter
            weaviate_filter = self._build_filter(filters) if filters else None
            
            # Perform vector search
            response = self._collection.query.near_vector(
                near_vector=query_vector.tolist(),
                limit=top_k,
                filters=weaviate_filter,
                return_metadata=MetadataQuery(distance=True)
            )
            
            # Convert results to standard format
            return self._convert_results(response.objects, search_type="vector")
            
        except Exception as e:
            self.logger.error(f"Weaviate vector search failed: {e}")
            raise RuntimeError(f"Vector search failed: {e}")
    
    def keyword_search(
        self,
        query_text: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform pure keyword-based search (BM25).
        
        Args:
            query_text (str): Query text
            top_k (int): Number of results to return
            filters (Optional[Dict[str, Any]]): Metadata filters
            
        Returns:
            List[Dict[str, Any]]: Retrieved documents with scores
            
        Raises:
            ValueError: If query_text is empty
            RuntimeError: If search fails
        """
        if not query_text or not query_text.strip():
            raise ValueError("query_text cannot be empty")
        
        try:
            # Build Weaviate filter
            weaviate_filter = self._build_filter(filters) if filters else None
            
            # Perform BM25 search
            response = self._collection.query.bm25(
                query=query_text,
                limit=top_k,
                filters=weaviate_filter,
                return_metadata=MetadataQuery(score=True)
            )
            
            # Convert results to standard format
            return self._convert_results(response.objects, search_type="keyword")
            
        except Exception as e:
            self.logger.error(f"Weaviate keyword search failed: {e}")
            raise RuntimeError(f"Keyword search failed: {e}")
    
    def hybrid_search(
        self,
        query_vector: np.ndarray,
        query_text: str,
        top_k: int = 5,
        alpha: float = 0.5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining vector and keyword search.
        
        Args:
            query_vector (np.ndarray): Query embedding vector
            query_text (str): Query text
            top_k (int): Number of results to return
            alpha (float): Balance between vector (1.0) and keyword (0.0)
            filters (Optional[Dict[str, Any]]): Metadata filters
            
        Returns:
            List[Dict[str, Any]]: Retrieved documents with scores
            
        Raises:
            ValueError: If inputs are invalid
            RuntimeError: If search fails
        """
        # Validate inputs
        if query_vector is None or len(query_vector) == 0:
            raise ValueError("query_vector cannot be None or empty")
        
        if not query_text or not query_text.strip():
            raise ValueError("query_text cannot be empty")
        
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
        
        if not isinstance(query_vector, np.ndarray):
            query_vector = np.array(query_vector)
        
        try:
            # Build Weaviate filter
            weaviate_filter = self._build_filter(filters) if filters else None
            
            # Perform hybrid search
            response = self._collection.query.hybrid(
                query=query_text,
                vector=query_vector.tolist(),
                alpha=alpha,
                limit=top_k,
                filters=weaviate_filter,
                return_metadata=MetadataQuery(score=True)
            )
            
            # Convert results to standard format
            return self._convert_results(response.objects, search_type="hybrid")
            
        except Exception as e:
            self.logger.error(f"Weaviate hybrid search failed: {e}")
            raise RuntimeError(f"Hybrid search failed: {e}")
    
    def _build_filter(self, filters: Dict[str, Any]) -> Filter:
        """
        Build Weaviate filter from dictionary.
        
        Args:
            filters (Dict[str, Any]): Filter dictionary
            Example: {"theme": ["Economy"], "sentiment": "Positive"}
            
        Returns:
            Filter: Weaviate filter object
        """
        filter_conditions = []
        
        for key, value in filters.items():
            if value is None:
                continue
            
            # Handle list values (OR condition)
            if isinstance(value, list):
                if len(value) == 1:
                    filter_conditions.append(
                        Filter.by_property(key).contains_any(value)
                    )
                elif len(value) > 1:
                    filter_conditions.append(
                        Filter.by_property(key).contains_any(value)
                    )
            else:
                # Single value (exact match)
                filter_conditions.append(
                    Filter.by_property(key).equal(value)
                )
        
        # Combine with AND logic
        if len(filter_conditions) == 0:
            return None
        elif len(filter_conditions) == 1:
            return filter_conditions[0]
        else:
            combined_filter = filter_conditions[0]
            for condition in filter_conditions[1:]:
                combined_filter = combined_filter & condition
            return combined_filter
    
    def _convert_results(
        self,
        objects: List[Any],
        search_type: str = "vector"
    ) -> List[Dict[str, Any]]:
        """
        Convert Weaviate results to standard format.
        
        Args:
            objects: Weaviate result objects
            search_type (str): Type of search performed
            
        Returns:
            List[Dict[str, Any]]: Standardized results
        """
        results = []
        
        for obj in objects:
            # Extract properties
            properties = obj.properties
            
            # Get score based on search type
            if hasattr(obj.metadata, 'score'):
                score = obj.metadata.score
            elif hasattr(obj.metadata, 'distance'):
                # Convert distance to similarity score (0-1 range)
                score = 1.0 / (1.0 + obj.metadata.distance)
            else:
                score = 0.0
            
            # Create standardized document
            doc = {
                "content": properties.get("statement", ""),
                "score": float(score),
                "metadata": {
                    "summary": properties.get("summary", ""),
                    "politician": properties.get("politician", ""),
                    "sentiment": properties.get("sentiment", ""),
                    "theme": properties.get("theme", []),
                    "classification": properties.get("classification", "")
                },
                "id": str(obj.uuid)
            }
            
            results.append(doc)
        
        return results
    
    def close(self) -> None:
        """Close the connection to Weaviate."""
        try:
            if self._client:
                self._client.close()
                self.logger.info("Weaviate connection closed")
        except Exception as e:
            self.logger.warning(f"Error closing Weaviate connection: {e}")
    
    def is_connected(self) -> bool:
        """
        Check if connection to Weaviate is active.
        
        Returns:
            bool: True if connected, False otherwise
        """
        try:
            return self._client.is_ready()
        except Exception:
            return False
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the Weaviate collection.
        
        Returns:
            Dict[str, Any]: Collection metadata
        """
        try:
            # Get collection stats
            aggregate = self._collection.aggregate.over_all()
            
            return {
                "store_type": "Weaviate",
                "collection_name": self.collection_name,
                "host": self.host,
                "port": self.port,
                "connected": self.is_connected(),
                "document_count": aggregate.total_count if aggregate else 0
            }
        except Exception as e:
            self.logger.warning(f"Failed to get collection info: {e}")
            return {
                "store_type": "Weaviate",
                "collection_name": self.collection_name,
                "connected": self.is_connected()
            }
    
    def __repr__(self) -> str:
        """String representation for debugging"""
        return (
            f"WeaviateAdapter(host={self.host}, port={self.port}, "
            f"collection={self.collection_name}, connected={self.is_connected()})"
        )
    
    def __del__(self):
        """Cleanup on deletion"""
        self.close()