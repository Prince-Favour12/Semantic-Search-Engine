import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from src.embedder import Embedder
from src.store import Store
import re

@dataclass
class SemanticSearchEngine:
    store: Store
    embedder: Embedder

    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for better semantic understanding"""
        if pd.isna(text):
            return ""
        text = str(text).lower().strip()
        # Remove extra whitespace and special characters
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s]', ' ', text)
        return text

    def _prepare_search_text(self, row: pd.Series) -> str:
        """Combine multiple fields for better semantic search based on available metadata"""
        title = self._preprocess_text(row.get('title', ''))
        
        # Since description and headline might not be in your metadata,
        # we'll use what's available. You can add more fields if they exist.
        search_text = f"{title} {title}"  # Title appears twice for emphasis
        
        # If you have additional text fields in your actual metadata, add them here
        # For example, if you have a 'description' field:
        if 'description' in row and pd.notna(row.get('description')):
            description = self._preprocess_text(row.get('description', ''))
            search_text += f" {description}"
            
        return search_text.strip()

    def build_index_from_dataframe(self, data: pd.DataFrame) -> None:
        """Build semantic search index from DataFrame using your metadata format"""
        if self.store.get_index_size() > 0:
            print("Index already exists. Skipping build.")
            return
        
        print("Building semantic search index...")
        
        # Prepare search texts and metadata
        search_texts = []
        metadata_list = []
        
        for idx, row in data.iterrows():
            search_text = self._prepare_search_text(row)
            search_texts.append(search_text)
            
            # Extract metadata based on your JSON structure
            metadata = {
                'id': idx,
                'title': str(row.get('title', '')),
                'url': str(row.get('url', '')),
                'rating': float(row.get('rating', 0)) if pd.notna(row.get('rating')) else 0.0,
                'is_paid': bool(row.get('is_paid', False)) if pd.notna(row.get('is_paid')) else False,
                'price': float(row.get('price', 0)) if pd.notna(row.get('price')) else 0.0,
                'num_reviews': int(row.get('num_reviews', 0)) if pd.notna(row.get('num_reviews')) else 0,
                'published_year': int(row.get('published_year', 0)) if pd.notna(row.get('published_year')) else 0
            }
            
            # Add optional fields if they exist in your data
            optional_fields = ['description', 'headline', 'num_subscribers', 'num_lectures', 
                              'content_duration', 'level', 'published_time']
            
            for field in optional_fields:
                if field in row and pd.notna(row.get(field)):
                    if field in ['num_subscribers', 'num_lectures']:
                        metadata[field] = int(row[field])
                    elif field in ['published_year']:
                        metadata[field] = int(row[field])
                    else:
                        metadata[field] = str(row[field])
            
            metadata_list.append(metadata)
        
        # Generate embeddings
        embeddings, _ = self.embedder.embed_texts(search_texts)
        
        # Add to store
        self.store.add_embeddings(embeddings, metadata_list)
        self.store.save_index()
        
        print(f"Index built successfully with {self.store.get_index_size()} items")

    def search(self, query: str, top_k: int = 10, 
               filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Perform semantic search with optional filters"""
        # Embed the query
        query_embedding, _ = self.embedder.embed_texts([query])
        
        # Perform semantic search
        results = self.store.semantic_search(query_embedding, top_k, filters)
        
        return results

    def batch_search(self, queries: List[str], top_k: int = 5, 
                    filters: Optional[Dict[str, Any]] = None) -> Dict[str, List[Dict[str, Any]]]:
        """Perform multiple semantic searches at once"""
        results = {}
        for query in queries:
            results[query] = self.search(query, top_k, filters)
        return results

    def get_unique_years(self) -> List[int]:
        """Get unique years from the store metadata"""
        return self.store.get_unique_years()

    def get_price_range(self) -> tuple:
        """Get price range from the store metadata"""
        return self.store.get_price_range()