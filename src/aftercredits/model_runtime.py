import math
from functools import lru_cache


class ModelUnavailableError(RuntimeError):
    """Raised when a required ML model cannot load or run."""


@lru_cache(maxsize=1)
def _zero_shot_classifier():
    try:
        from transformers import pipeline

        return pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
        )
    except Exception as error:
        raise ModelUnavailableError(
            "The zero-shot classification model could not be loaded."
        ) from error


@lru_cache(maxsize=1)
def _emotion_classifier():
    try:
        from transformers import pipeline

        return pipeline(
            "text-classification",
            model="SamLowe/roberta-base-go_emotions",
            top_k=None,
        )
    except Exception as error:
        raise ModelUnavailableError(
            "The emotion classification model could not be loaded."
        ) from error


@lru_cache(maxsize=1)
def _embedding_model():
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
    except Exception as error:
        raise ModelUnavailableError(
            "The semantic embedding model could not be loaded."
        ) from error


@lru_cache(maxsize=1)
def _cross_encoder_model():
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu",
        )
    except Exception as error:
        raise ModelUnavailableError(
            "The cross-encoder reranking model could not be loaded."
        ) from error


def classify_zero_shot(text, candidate_labels):
    try:
        return _zero_shot_classifier()(
            text,
            candidate_labels=candidate_labels,
            multi_label=True,
        )
    except ModelUnavailableError:
        raise
    except Exception as error:
        raise ModelUnavailableError(
            "The zero-shot classification model failed during inference."
        ) from error


def classify_emotions(text):
    try:
        return _emotion_classifier()(text, truncation=True)
    except ModelUnavailableError:
        raise
    except Exception as error:
        raise ModelUnavailableError(
            "The emotion classification model failed during inference."
        ) from error


def create_semantic_embedding(text):
    return create_semantic_embeddings([text])[0]


def create_semantic_embeddings(texts):
    if not texts:
        return []
    try:
        embeddings = _embedding_model().encode(
            texts,
            show_progress_bar=False,
        ).tolist()
        if len(embeddings) != len(texts) or any(
            not embedding
            or any(
                not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in embedding
            )
            for embedding in embeddings
        ):
            raise ModelUnavailableError(
                "The semantic embedding model returned invalid embeddings."
            )
        return embeddings
    except ModelUnavailableError:
        raise
    except Exception as error:
        raise ModelUnavailableError(
            "The semantic embedding model failed during inference."
        ) from error


def score_cross_encoder(pairs):
    try:
        scores = _cross_encoder_model().predict(pairs, show_progress_bar=False)
        scores = [float(score) for score in scores]
        if any(not math.isfinite(score) for score in scores):
            raise ModelUnavailableError(
                "The cross-encoder returned a non-finite score."
            )
        return scores
    except ModelUnavailableError:
        raise
    except Exception as error:
        raise ModelUnavailableError(
            "The cross-encoder reranking model failed during inference."
        ) from error
