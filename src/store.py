import faiss
import numpy as np
import os
import json
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

@dataclass
class Store:
    index_path: str
    metadata_path: str
    dimension: int = 384
    index: Optional[faiss.IndexFlatIP] = field(default=None, init=False)
    metadata: List[Dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self):
        """Initialize the FAISS index and metadata, loading from files if they exist"""
        # Load or create index
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            if self.index.d != self.dimension:
                raise ValueError(f"Loaded index dimension mismatch. Expected {self.dimension}, got {self.index.d}")
        else:
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        
        # Load or create metadata
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = []

    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """Add embeddings and corresponding metadata to the store"""
        if embeddings.ndim != 2:
            raise ValueError(f"Embeddings must be 2D array, got {embeddings.ndim}D")
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension mismatch. Expected {self.dimension}, got {embeddings.shape[1]}")
        if len(embeddings) != len(metadata):
            raise ValueError(f"Number of embeddings ({len(embeddings)}) must match number of metadata items ({len(metadata)})")
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings.astype(np.float32))
        self.metadata.extend(metadata)

    def save_index(self) -> None:
        """Save the FAISS index and metadata to disk"""
        # Save index
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        
        # Save metadata
        os.makedirs(os.path.dirname(self.metadata_path), exist_ok=True)
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    def semantic_search(self, query_embedding: np.ndarray, top_k: int = 5, 
                       filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Perform semantic search with optional filters"""
        if query_embedding.ndim != 2:
            raise ValueError(f"Query embedding must be 2D array, got {query_embedding.ndim}D")
        if query_embedding.shape[1] != self.dimension:
            raise ValueError(f"Query embedding dimension mismatch. Expected {self.dimension}, got {query_embedding.shape[1]}")
        
        # Normalize query embedding
        faiss.normalize_L2(query_embedding)
        query_embedding = query_embedding.astype(np.float32)
        
        # Search in the FAISS index
        similarities, indices = self.index.search(query_embedding, min(top_k * 3, self.index.ntotal))
        
        results = []
        for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
            if idx < len(self.metadata) and idx >= 0 and similarity > 0.1:  # Minimum similarity threshold
                result = self.metadata[idx].copy()
                result['similarity'] = float(similarity)
                result['rank'] = i + 1
                
                # Apply filters if provided
                if filters and not self._passes_filters(result, filters):
                    continue
                    
                results.append(result)
                
                if len(results) >= top_k:
                    break
        
        # Sort by similarity score (descending)
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results

    def _passes_filters(self, result: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if a result passes all filters based on your metadata structure"""
        for key, value in filters.items():
            if key == 'max_price':
                if result.get('price', float('inf')) > value:
                    return False
            elif key == 'min_year':
                if result.get('published_year', 0) < value:
                    return False
            elif key == 'min_rating':
                if result.get('rating', 0) < value:
                    return False
            elif key == 'is_paid_only' and value:
                if not result.get('is_paid', False):
                    return False
            elif key == 'min_reviews':
                if result.get('num_reviews', 0) < value:
                    return False
        return True

    def get_index_size(self) -> int:
        """Get the number of vectors in the index"""
        return self.index.ntotal

    def is_empty(self) -> bool:
        """Check if the index is empty"""
        return self.index.ntotal == 0

    def get_unique_years(self) -> List[int]:
        """Get unique years from metadata"""
        years = set()
        for item in self.metadata:
            if 'published_year' in item and item['published_year'] > 0:
                years.add(item['published_year'])
        return sorted(years, reverse=True)

    def get_price_range(self) -> tuple:
        """Get min and max price from metadata"""
        prices = [item.get('price', 0) for item in self.metadata if 'price' in item]
        return (min(prices), max(prices)) if prices else (0, 0)

    def get_rating_range(self) -> tuple:
        """Get min and max rating from metadata"""
        ratings = [item.get('rating', 0) for item in self.metadata if 'rating' in item]
        return (min(ratings), max(ratings)) if ratings else (0, 0)