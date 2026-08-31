"""文本预处理与段落签名：spaCy → TFIDF50 + YAKE50 → KeyBERT top30。

TextPreprocessor（逐字迁自 wqrag/keywords/preprocessing.py）：
签名管线的 query/页面端共用底座。段落签名管线（TFIDF50+YAKE50→KeyBERT top30）
待 scripts/03_extract_keywords.py 逻辑迁入本文件。
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass
from typing import List

import spacy
from spacy.language import Language

logger = logging.getLogger(__name__)

# Allowed POS tags: content words only
ALLOWED_POS = {"NOUN", "PROPN", "VERB", "ADJ"}

MIN_TOKEN_LEN = 2
MAX_TOKEN_LEN = 30

# Only keep tokens with alphanumeric chars, hyphens, dots
_VALID_TOKEN_RE = re.compile(r'^[a-z0-9\-\.]+$')


@dataclass
class Token:
    """Preprocessed token with lemmatization.

    Parameters
    ----------
    text : str
        Original surface form.
    lemma : str
        Lemmatized form (used as keyword).
    pos : str
        Part-of-speech tag.
    """

    text: str
    lemma: str
    pos: str

    def __hash__(self) -> int:
        return hash(self.lemma)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Token) and self.lemma == other.lemma


class TextPreprocessor:
    """Text preprocessor (spaCy-based tokenize, lemmatize, filter).

    Parameters
    ----------
    model_name : str
        spaCy model name (default: ``"en_core_web_sm"``).
    """

    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        try:
            self.nlp: Language = spacy.load(model_name, disable=["parser", "ner"])
        except OSError:
            raise RuntimeError(
                f"spaCy model '{model_name}' not found. "
                f"Install with: python -m spacy download {model_name}"
            )

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------

    def tokenize(self, text: str) -> List[Token]:
        """Preprocess text, returning filtered Token list.

        Filtering rules:
        - Skip stop words, punctuation, whitespace
        - Skip tokens with POS not in :data:`ALLOWED_POS`
        - Skip tokens with lemma length outside [2, 30]
        - Skip purely numeric or purely alphabetic-less tokens
        """
        doc = self.nlp(text)
        tokens: List[Token] = []
        for tok in doc:
            if tok.is_stop or tok.is_punct or tok.is_space:
                continue
            if tok.pos_ not in ALLOWED_POS:
                continue
            lemma = tok.lemma_.lower().strip()
            if not (MIN_TOKEN_LEN <= len(lemma) <= MAX_TOKEN_LEN):
                continue
            if lemma.isdigit():
                continue
            if not any(c.isalpha() for c in lemma):
                continue
            tokens.append(Token(text=tok.text, lemma=lemma, pos=tok.pos_))
        return tokens

    def tokenize_batch(
        self, texts: List[str], batch_size: int = 200, n_process: int = 1
    ) -> List[List[Token]]:
        """Batch tokenize using spaCy's pipe.

        Parameters
        ----------
        texts : list[str]
            List of input texts.
        batch_size : int
            Internal batch size for ``nlp.pipe``.
        n_process : int
            Number of processes. Defaults to 1 (single process).

        Returns
        -------
        list[list[Token]]
            Filtered token lists, one per input text.
        """
        total = len(texts)
        logger.info("tokenize_batch: %d docs, batch_size=%d", total, batch_size)
        n_docs = 0
        results: List[List[Token]] = []
        for doc in self.nlp.pipe(
            texts, batch_size=batch_size, n_process=n_process
        ):
            tokens: List[Token] = []
            for tok in doc:
                if tok.is_stop or tok.is_punct or tok.is_space:
                    continue
                if tok.pos_ not in ALLOWED_POS:
                    continue
                lemma = tok.lemma_.lower().strip()
                if not (MIN_TOKEN_LEN <= len(lemma) <= MAX_TOKEN_LEN):
                    continue
                if lemma.isdigit():
                    continue
                if not any(c.isalpha() for c in lemma):
                    continue
                if not _VALID_TOKEN_RE.match(lemma):
                    continue
                tokens.append(Token(text=tok.text, lemma=lemma, pos=tok.pos_))
            results.append(tokens)
            n_docs += 1
            if n_docs % 5000 == 0:
                logger.info("tokenize_batch progress: %d/%d (%.1f%%)",
                            n_docs, total, n_docs / total * 100)
        logger.info("tokenize_batch done: %d docs", n_docs)
        return results

    def extract_lemmas_batch(
        self, texts: List[str], batch_size: int = 200, n_process: int = 1
    ) -> List[List[str]]:
        """Lightweight batch lemmatization — returns lemma lists only.

        Unlike ``tokenize_batch``, this does NOT create Token objects.
        Much faster and memory-efficient for TF-IDF fit on large corpora.

        Returns
        -------
        list[list[str]]
            Lemmatized tokens per document.
        """
        from tqdm import tqdm

        total = len(texts)
        logger.info("extract_lemmas_batch: %d docs", total)
        n_docs = 0
        results: List[List[str]] = []
        for doc in tqdm(
            self.nlp.pipe(texts, batch_size=batch_size, n_process=n_process),
            total=total,
            desc="Lemmatizing passages",
            unit="doc",
        ):
            lemmas: List[str] = []
            for tok in doc:
                if tok.is_stop or tok.is_punct or tok.is_space:
                    continue
                if tok.pos_ not in ALLOWED_POS:
                    continue
                lemma = tok.lemma_.lower().strip()
                if not (MIN_TOKEN_LEN <= len(lemma) <= MAX_TOKEN_LEN):
                    continue
                if lemma.isdigit():
                    continue
                if not any(c.isalpha() for c in lemma):
                    continue
                if not _VALID_TOKEN_RE.match(lemma):
                    continue
                lemmas.append(lemma)
            results.append(lemmas)
            n_docs += 1
        logger.info("extract_lemmas_batch done: %d docs", n_docs)
        return results
