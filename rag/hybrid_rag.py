import os
import re
import math
from collections import Counter, defaultdict
import numpy as np
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi


class PostingIndex:
    """Store rare terms sparsely and score common terms with vector operations."""

    def __init__(self, size):
        self.size = size
        self.sparse = defaultdict(list)
        self.dense = {}

    def add(self, term, idx, weight):
        if term in self.dense:
            self.dense[term][idx] = weight
            return
        entries = self.sparse[term]
        entries.append((idx, weight))
        # A float64 array is cheaper than a long list of Python tuples.
        if len(entries) >= max(16, self.size / 16):
            values = np.zeros(self.size)
            for position, value in entries:
                values[position] = value
            self.dense[term] = values
            del self.sparse[term]

    def rank(self, terms, limit, positive_only=False):
        scores = np.zeros(self.size)
        for term, weight in terms:
            if term in self.dense:
                scores += weight * self.dense[term]
            else:
                for idx, value in self.sparse.get(term, ()):
                    scores[idx] += weight * value
        best = np.argsort(-scores, kind="stable")[:limit]
        if positive_only:
            best = best[scores[best] > 0]
        return [(int(i), float(scores[i])) for i in best]


class FastTFIDFVectorStore:
    """In-memory TF-IDF cosine search over words and word bigrams."""

    def __init__(self):
        self.doc_ids: List[str] = []
        self.documents: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        self.idf: Dict[str, float] = {}
        self.postings = PostingIndex(0)

    def _tokenize(self, text: str) -> List[str]:
        words = re.findall(r"\b\w{2,}\b", text.lower())
        tokens = list(words)
        # Add word bigrams for compound academic terminology (e.g. "adaptive_retrieval", "self_reflection")
        for i in range(len(words) - 1):
            tokens.append(f"{words[i]}_{words[i+1]}")
        return tokens

    def add_documents(self, ids: List[str], documents: List[str], metadatas: List[Dict[str, Any]]):
        for cid, doc, meta in zip(ids, documents, metadatas):
            if cid in self.doc_ids:
                idx = self.doc_ids.index(cid)
                self.documents[idx] = doc
                self.metadatas[idx] = meta
            else:
                self.doc_ids.append(cid)
                self.documents.append(doc)
                self.metadatas.append(meta)

        n_docs = len(self.documents)
        df = Counter()
        for doc in self.documents:
            unique_terms = set(self._tokenize(doc))
            for term in unique_terms:
                df[term] += 1

        self.idf = {term: math.log((1 + n_docs) / (1 + count)) + 1.0 for term, count in df.items()}

        self.postings = PostingIndex(n_docs)
        for idx, doc in enumerate(self.documents):
            tokens = self._tokenize(doc)
            tf = Counter(tokens)
            vec = {}
            norm_sq = 0.0
            for term, count in tf.items():
                val = (1.0 + math.log(count)) * self.idf.get(term, 1.0)
                vec[term] = val
                norm_sq += val * val
            norm = math.sqrt(norm_sq) or 1.0
            for term, weight in vec.items():
                self.postings.add(term, idx, weight / norm)

    def query(self, query_text: str, top_k: int = 5) -> List[tuple]:
        if not self.doc_ids:
            return []
        q_tokens = self._tokenize(query_text)
        q_tf = Counter(q_tokens)
        q_vec = {}
        norm_sq = 0.0
        for term, count in q_tf.items():
            if term in self.idf:
                val = (1.0 + math.log(count)) * self.idf[term]
                q_vec[term] = val
                norm_sq += val * val
        norm = math.sqrt(norm_sq) or 1.0
        for term in q_vec:
            q_vec[term] /= norm

        # Accumulate in query order, keeping corpus order for ties and zero scores.
        ranked = self.postings.rank(q_vec.items(), top_k)
        return [(self.doc_ids[idx], score) for idx, score in ranked]


class HybridRAG:
    """Fuse TF-IDF and BM25 rankings using reciprocal rank fusion."""

    def __init__(
        self,
        collection_name: str = "academic_research",
        persist_directory: str = "chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        # Ultra-lightweight dense vector store
        self.vector_store = FastTFIDFVectorStore()

        # In-memory BM25 index components
        self.bm25_documents: List[str] = []
        self.bm25_metadatas: List[Dict[str, Any]] = []
        self.bm25_ids: List[str] = []
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_postings = PostingIndex(0)
        self.doc_positions = {}

    def _rebuild_bm25(self):
        # Use the same updated documents for both rankers, including replacements.
        self.bm25_ids = self.vector_store.doc_ids.copy()
        self.bm25_documents = self.vector_store.documents.copy()
        self.bm25_metadatas = self.vector_store.metadatas.copy()
        self.doc_positions = {doc_id: i for i, doc_id in enumerate(self.bm25_ids)}
        index = BM25Okapi([doc.lower().split() for doc in self.bm25_documents])
        self.bm25_index = index
        self.bm25_postings = PostingIndex(len(self.bm25_ids))
        # Cache the BM25Okapi contribution of each term at indexing time.
        # Rebuild after ingestion because IDF and average length change.
        for idx, freqs in enumerate(index.doc_freqs):
            norm = index.k1 * (1 - index.b + index.b * index.doc_len[idx] / index.avgdl)
            for term, freq in freqs.items():
                weight = index.idf[term] * (freq * (index.k1 + 1) / (freq + norm))
                self.bm25_postings.add(term, idx, weight)

    def _bm25_candidates(self, query: str, limit: int) -> List[str]:
        terms = ((term, 1.0) for term in query.lower().split())
        ranked = self.bm25_postings.rank(terms, limit, positive_only=True)
        return [self.bm25_ids[idx] for idx, _ in ranked]

    def chunk_pdf(
        self,
        pdf_path: str,
        chunk_size_words: int = 400,
        overlap_words: int = 60,
        max_pages: int = 6
    ) -> List[Dict[str, Any]]:
        """Parses a PDF using PyMuPDF lazily page-by-page."""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        try:
            import fitz  # PyMuPDF lazy loaded only when PDF binary parsing is requested
        except ImportError:
            raise RuntimeError("PyMuPDF (fitz) is required for binary PDF parsing.")

        doc = fitz.open(pdf_path)
        base_name = os.path.basename(pdf_path)
        clean_title = os.path.splitext(base_name)[0]

        chunks = []
        total_pages = min(len(doc), max_pages)

        for page_num in range(total_pages):
            page = doc[page_num]
            text = page.get_text("text")

            text = re.sub(r"-\n\s*", "", text)
            text = re.sub(r"\s+", " ", text).strip()

            if not text or len(text) < 50:
                continue

            words = text.split()
            step = max(1, chunk_size_words - overlap_words)

            for i in range(0, len(words), step):
                chunk_words = words[i : i + chunk_size_words]
                chunk_text = " ".join(chunk_words)

                if len(chunk_text.strip()) > 80:
                    chunk_id = f"{clean_title}_p{page_num + 1}_{i}"
                    chunks.append({
                        "id": chunk_id,
                        "text": chunk_text,
                        "metadata": {
                            "source_file": base_name,
                            "title": clean_title,
                            "page": page_num + 1,
                            "word_count": len(chunk_words)
                        }
                    })

        doc.close()
        del doc
        return chunks

    def ingest_pdf(self, pdf_path: str, title: Optional[str] = None) -> int:
        """Extracts, chunks, embeds, and indexes a PDF into Hybrid RAG."""
        chunks = self.chunk_pdf(pdf_path)
        if not chunks:
            return 0

        ids = [c["id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        if title:
            for m in metadatas:
                m["paper_title"] = title

        # Index dense vector store
        self.vector_store.add_documents(ids, documents, metadatas)

        self._rebuild_bm25()

        return len(chunks)

    def ingest_papers(self, papers: List[Dict[str, Any]]) -> int:
        """
        Ingests academic papers directly from structured literature metadata
        (title, abstract, authors, year, pdf_url).
        Creates high-fidelity semantic chunks and indexes into Dense Vector Store
        and BM25 with direct paper URLs for verified citations.
        Zero disk bloat, zero 50-page PDF download bottlenecks, instant indexing.
        """
        if not papers:
            return 0

        ids = []
        documents = []
        metadatas = []

        for idx, paper in enumerate(papers):
            title = paper.get("title", f"Paper_{idx+1}").strip()
            abstract = (paper.get("summary") or paper.get("abstract") or "").strip()
            authors = ", ".join(paper.get("authors", [])) if isinstance(paper.get("authors"), list) else str(paper.get("authors", "")).strip()
            year = str(paper.get("published_year") or paper.get("year", "")).strip()
            url = paper.get("pdf_url") or paper.get("url") or paper.get("source_url", "")

            full_text = f"Title: {title}\nAuthors: {authors} ({year})\nDirect Link: {url}\n\nAbstract & Core Findings:\n{abstract}"

            clean_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", title.lower())[:30]
            cid = f"doc_{idx+1}_{clean_slug}"
            ids.append(cid)
            documents.append(full_text)
            metadatas.append({
                "title": title,
                "paper_title": title,
                "authors": authors,
                "year": year,
                "url": url,
                "pdf_url": url,
                "page": 1
            })

        if not documents:
            return 0

        # Dense Vector indexing
        self.vector_store.add_documents(ids, documents, metadatas)

        self._rebuild_bm25()

        return len(documents)

    def search(
        self,
        query: str,
        top_k: int = 5,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
        rrf_k: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Executes Reciprocal Rank Fusion (RRF) between TF-IDF and Sparse (BM25) searches.
        """
        total_docs = len(self.bm25_documents)
        if total_docs == 0:
            return []

        fetch_k = min(top_k * 3, total_docs)

        # 1. TF-IDF Search
        dense_hits = self.vector_store.query(query, top_k=fetch_k)
        dense_ranked_ids = [doc_id for doc_id, score in dense_hits]

        # 2. Sparse BM25 Search
        sparse_ranked_ids = self._bm25_candidates(query, fetch_k)

        # 3. Reciprocal Rank Fusion
        rrf_scores: Dict[str, float] = {}
        for rank, doc_id in enumerate(dense_ranked_ids):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + dense_weight * (1.0 / (rrf_k + rank + 1))

        for rank, doc_id in enumerate(sparse_ranked_ids):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + sparse_weight * (1.0 / (rrf_k + rank + 1))

        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        final_chunks = []
        for doc_id, score in sorted_results:
            idx = self.doc_positions[doc_id]
            final_chunks.append({
                "id": doc_id,
                "text": self.bm25_documents[idx],
                "metadata": self.bm25_metadatas[idx],
                "rrf_score": score
            })

        return final_chunks

    def format_citation_context(self, search_results: List[Dict[str, Any]]) -> str:
        """Formats retrieved chunks with citations and direct links suitable for LLM grounding."""
        if not search_results:
            return "No relevant literature context found in vector knowledge base."

        formatted = []
        for i, item in enumerate(search_results, 1):
            meta = item.get("metadata", {})
            source = meta.get("paper_title") or meta.get("title") or meta.get("source_file", "Unknown")
            url = meta.get("pdf_url") or meta.get("url") or meta.get("source_url")
            link_str = f" | Direct Link: {url}" if url else ""
            raw_text = item.get("text", "").strip()
            words = raw_text.split()
            truncated_text = " ".join(words[:180]) + ("..." if len(words) > 180 else "")
            formatted.append(
                f"[Document {i}] - Source: {source}{link_str}\n"
                f"Context Excerpt:\n{truncated_text}\n"
            )

        return "\n------------------------------------\n".join(formatted)
