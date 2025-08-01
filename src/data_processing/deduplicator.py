# src/data_processing/deduplicator.py
"""Semantic deduplication for training data - FIXED VERSION"""
import logging
import numpy as np
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import DBSCAN
import hashlib

class SemanticDeduplicator:
    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,  # FIX: Add max_df to avoid overly common terms
            sublinear_tf=True,  # FIX: Use sublinear TF scaling
            norm='l2'  # FIX: Ensure L2 normalization
        )
        self.logger = logging.getLogger(__name__)
        
    def deduplicate(self, documents: List[str]) -> Tuple[List[str], List[int]]:
        """Remove semantically similar documents"""
        self.logger.info(f"Deduplicating {len(documents)} documents")
        
        if len(documents) <= 1:
            return documents, list(range(len(documents)))
        
        # First pass: exact duplicate removal
        unique_docs, exact_mapping = self._remove_exact_duplicates(documents)
        
        if len(unique_docs) <= 1:
            return unique_docs, [exact_mapping[i] for i in range(len(unique_docs))]
        
        # Second pass: semantic similarity removal
        final_docs, semantic_indices = self._remove_semantic_duplicates(unique_docs)
        
        # Map back to original indices
        original_indices = [exact_mapping[i] for i in semantic_indices]
        
        self.logger.info(f"Deduplication complete: {len(documents)} -> {len(final_docs)} documents")
        return final_docs, original_indices
    
    def _remove_exact_duplicates(self, documents: List[str]) -> Tuple[List[str], List[int]]:
        """Remove exact duplicates using content hashing"""
        seen_hashes = set()
        unique_docs = []
        indices = []
        
        for i, doc in enumerate(documents):
            # FIX: Handle potential encoding issues and empty documents
            if not doc or not isinstance(doc, str):
                continue
                
            normalized = doc.lower().strip()
            if len(normalized) < 10:  # Skip very short documents
                continue
                
            doc_hash = hashlib.md5(normalized.encode('utf-8', errors='ignore')).hexdigest()
            
            if doc_hash not in seen_hashes:
                seen_hashes.add(doc_hash)
                unique_docs.append(doc)
                indices.append(i)
        
        self.logger.info(f"Exact deduplication: {len(documents)} -> {len(unique_docs)}")
        return unique_docs, indices
    
    def _remove_semantic_duplicates(self, documents: List[str]) -> Tuple[List[str], List[int]]:
        """Remove semantically similar documents using TF-IDF and clustering."""
        try:
            # FIX: Clean documents before vectorization
            cleaned_docs = []
            for doc in documents:
                if doc and isinstance(doc, str):
                    # Remove null bytes and problematic characters
                    clean_doc = doc.replace('\x00', ' ').strip()
                    if len(clean_doc) >= 10 and any(c.isalpha() for c in clean_doc):
                        cleaned_docs.append(clean_doc)
                    else:
                        cleaned_docs.append("short_document_placeholder")
                else:
                    cleaned_docs.append("empty_document_placeholder")
            
            if len(cleaned_docs) != len(documents):
                self.logger.warning(f"Document count mismatch after cleaning: {len(documents)} -> {len(cleaned_docs)}")
                return documents, list(range(len(documents)))
            
            # FIX: Safe TF-IDF vectorization with error handling
            tfidf_matrix = self.vectorizer.fit_transform(cleaned_docs)
            
            # FIX: Check for empty matrix
            if tfidf_matrix.shape[0] == 0 or tfidf_matrix.shape[1] == 0:
                self.logger.warning("Empty TF-IDF matrix, skipping semantic deduplication")
                return documents, list(range(len(documents)))
            
        except ValueError as e:
            self.logger.warning(f"TF-IDF vectorization failed: {e}. Skipping semantic deduplication.")
            return documents, list(range(len(documents)))
        except Exception as e:
            self.logger.error(f"Unexpected error in vectorization: {e}. Skipping semantic deduplication.")
            return documents, list(range(len(documents)))

        try:
            # FIX: Safe similarity calculation with proper error handling
            similarity_matrix = cosine_similarity(tfidf_matrix)
            
            # FIX: Validate similarity matrix
            if np.isnan(similarity_matrix).any():
                self.logger.warning("NaN values found in similarity matrix, replacing with 0")
                similarity_matrix = np.nan_to_num(similarity_matrix, nan=0.0)
            
            if np.isinf(similarity_matrix).any():
                self.logger.warning("Infinite values found in similarity matrix, clipping")
                similarity_matrix = np.clip(similarity_matrix, 0, 1)
            
            # FIX: Proper distance matrix calculation with bounds checking
            distance_matrix = 1.0 - similarity_matrix
            
            # FIX: Ensure distance matrix is valid for DBSCAN
            distance_matrix = np.clip(distance_matrix, 0.0, 2.0)  # Distance should be non-negative
            
            # FIX: Check for negative values that cause the error
            if (distance_matrix < 0).any():
                self.logger.warning("Negative values found in distance matrix, clipping to 0")
                distance_matrix = np.maximum(distance_matrix, 0.0)
            
            # FIX: Ensure diagonal is zero (distance from doc to itself should be 0)
            np.fill_diagonal(distance_matrix, 0.0)
            
            # FIX: More robust DBSCAN parameters
            eps_value = max(0.01, min(0.99, 1.0 - self.threshold))  # Ensure eps is in valid range
            
            clustering = DBSCAN(
                eps=eps_value,
                min_samples=1,
                metric='precomputed'
            )
            
            cluster_labels = clustering.fit_predict(distance_matrix)
            
            # Select one representative document from each identified cluster.
            unique_indices = self._select_cluster_representatives(documents, cluster_labels)
            
            final_docs = [documents[i] for i in unique_indices]
            return final_docs, unique_indices
            
        except Exception as e:
            self.logger.error(f"Error in semantic deduplication clustering: {e}")
            self.logger.warning("Falling back to exact deduplication only")
            return documents, list(range(len(documents)))
    
    def _select_cluster_representatives(
        self, 
        documents: List[str], 
        cluster_labels: np.ndarray
    ) -> List[int]:
        """
        Selects the most representative document from each cluster.
        FIX: Simplified logic to select the longest document as the representative,
        which is faster and a very effective heuristic.
        """
        try:
            representatives = []
            unique_labels = set(cluster_labels)
            
            for label in unique_labels:
                # Skip noise points (label = -1 in DBSCAN)
                if label == -1:
                    # Add all noise points as individual representatives
                    noise_indices = [i for i, l in enumerate(cluster_labels) if l == label]
                    representatives.extend(noise_indices)
                    continue
                
                # Find all document indices belonging to the current cluster
                doc_indices_in_cluster = [i for i, l in enumerate(cluster_labels) if l == label]
                
                if len(doc_indices_in_cluster) == 1:
                    # If a cluster has only one document, it is automatically the representative
                    representatives.append(doc_indices_in_cluster[0])
                else:
                    # For clusters with multiple documents, select the longest one
                    longest_doc_index = doc_indices_in_cluster[0]  # FIX: Initialize properly
                    max_len = len(documents[longest_doc_index]) if longest_doc_index < len(documents) else 0
                    
                    for idx in doc_indices_in_cluster:
                        if idx < len(documents):  # FIX: Bounds checking
                            doc_len = len(documents[idx])
                            if doc_len > max_len:
                                max_len = doc_len
                                longest_doc_index = idx
                    
                    representatives.append(longest_doc_index)
            
            # FIX: Ensure all indices are valid and unique
            valid_representatives = []
            for idx in representatives:
                if 0 <= idx < len(documents) and idx not in valid_representatives:
                    valid_representatives.append(idx)
            
            return sorted(valid_representatives)
            
        except Exception as e:
            self.logger.error(f"Error selecting cluster representatives: {e}")
            # Fallback: return all indices
            return list(range(len(documents)))