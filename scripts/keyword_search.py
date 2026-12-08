"""
Keyword search (BM25), to use next to the vector search.

Why both? Vector search finds chunks with a similar MEANING, but it is fuzzy about exact
words: "modelo 149" and "modelo 151" look almost the same to it. Keyword search is the
opposite: it only counts exact words, so "149" must really be in the chunk.
Combining them is called "hybrid search".

Frontend analogy: vector search is like a smart "related items" widget, keyword search is
like Ctrl+F with a ranking. We show results from both, merged into one list.

BM25 in one paragraph: a chunk scores higher when it contains the query's words, more so
for rare words ("149", "RETA") than common ones ("de", "la"), with diminishing returns if a
word repeats, and a small penalty for very long chunks. It is the classic search-engine
formula (Elasticsearch uses it by default). It needs no API calls: it's plain counting.
"""

import math
import re
import unicodedata
from collections import Counter

from langchain_core.documents import Document

# Very common Spanish/English words that carry no meaning for search.
STOPWORDS = {
    "a", "al", "con", "de", "del", "el", "en", "es", "la", "las", "lo", "los", "o", "para",
    "por", "que", "se", "su", "sus", "un", "una", "y", "the", "of", "and", "to", "in", "for",
    "is", "a", "an", "on", "or", "my", "i", "do", "can", "what", "how",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, remove accents (so "tributación" matches "tributacion"), split into words."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return [w for w in re.findall(r"\w+", text) if w not in STOPWORDS]


class KeywordIndex:
    """A tiny BM25 index over a list of chunks. Build once, search many times."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.by_id = {doc.metadata.get("chunk_id"): doc for doc in documents}  # for get()
        self.k1, self.b = k1, b  # standard BM25 settings
        self.doc_words = [Counter(tokenize(doc.page_content)) for doc in documents]
        self.doc_lengths = [sum(words.values()) for words in self.doc_words]
        self.avg_length = sum(self.doc_lengths) / max(len(documents), 1)
        # In how many chunks does each word appear? Rare words get a higher weight (idf).
        doc_freq = Counter(word for words in self.doc_words for word in words)
        n = len(documents)
        self.idf = {word: math.log(1 + (n - df + 0.5) / (df + 0.5)) for word, df in doc_freq.items()}

    def get(self, chunk_id: str) -> Document | None:
        """One chunk by its id, or None. Like a Map lookup, no searching."""
        return self.by_id.get(chunk_id)

    def score(self, query_words: list[str], i: int) -> float:
        words, length = self.doc_words[i], self.doc_lengths[i]
        total = 0.0
        for word in query_words:
            tf = words.get(word, 0)
            if tf:
                norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_length))
                total += self.idf[word] * norm
        return total

    def search(self, query: str, k: int | None) -> list[Document]:
        """The k best chunks for the query, best first (only chunks with a match; k=None means all)."""
        query_words = tokenize(query)
        scored = [(self.score(query_words, i), i) for i in range(len(self.documents))]
        scored = [(s, i) for s, i in scored if s > 0]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [self.documents[i] for _, i in scored[:k]]
