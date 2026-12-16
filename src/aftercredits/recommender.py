import logging
import math

from .book_validation import log_book_issues, validate_books
from .embedding_similarity import cosine_similarity
from .lexical_similarity import (
    bm25_similarities,
    lexical_match_terms,
    lexical_similarities,
    title_similarity,
    token_coverage,
)
from .model_runtime import (
    ModelUnavailableError,
    create_semantic_embedding,
    create_semantic_embeddings,
    score_cross_encoder,
)
from .scorer import calculate_score_no_tone
from .similarity import dictionary_similarity
from .story_profile import (
    StoryProfile,
    create_story_profile,
    is_valid_story_profile,
)


logger = logging.getLogger(__name__)
MIN_LEXICAL_SCORE = 0.05
DEFAULT_CANDIDATE_POOL_SIZE = 20
DEFAULT_HYBRID_WEIGHTS = {
    "lexical": 0.20,
    "bi_encoder": 0.30,
    "cross_encoder": 0.50,
}


def calculate_book_score(movie_profile, book_profile):
    """Calculate the profile-based AfterCredits score for a movie and book."""
    theme_similarity = dictionary_similarity(
        movie_profile.themes,
        book_profile.themes,
    )
    character_similarity = dictionary_similarity(
        movie_profile.character_traits,
        book_profile.character_traits,
    )
    experience_similarity = dictionary_similarity(
        movie_profile.emotional_experiences,
        book_profile.emotional_experiences,
    )
    embedding_score = cosine_similarity(
        movie_profile.embedding,
        book_profile.embedding,
    )
    result = calculate_score_no_tone(
        theme_similarity,
        character_similarity,
        experience_similarity,
        embedding_score,
    )
    return {
        "score": result["score"],
        "contributions": result["contributions"],
        "similarities": {
            "themes": theme_similarity,
            "characters": character_similarity,
            "emotional_experience": experience_similarity,
            "embedding": embedding_score,
        },
    }


def _validate_request(movie_title, movie_description, books, top_k):
    if not isinstance(movie_title, str) or not movie_title.strip():
        raise ValueError("Movie title must be a non-empty string.")
    if not isinstance(movie_description, str) or not movie_description.strip():
        raise ValueError("Movie description must be a non-empty string.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    valid_books, issues = validate_books(books)
    log_book_issues(issues)
    if not valid_books:
        raise ValueError("At least one valid book record is required.")
    if issues:
        logger.warning(
            "Using %d valid books; skipped %d invalid records.",
            len(valid_books),
            len(issues),
        )
    return movie_title.strip(), movie_description.strip(), valid_books


def _unit_normalize(values):
    maximum = max(values, default=0.0)
    if maximum <= 0.0:
        return [0.0 for _ in values]
    return [max(0.0, min(1.0, value / maximum)) for value in values]


def _stage_one(movie_title, movie_description, books, query_expansion):
    plot_documents = [
        f"{book['title']} {book['description']}" for book in books
    ]
    metadata_documents = [
        f"{book['title']} {' '.join(book.get('search_terms', []))}"
        for book in books
    ]
    expanded_query = f"{movie_description} {query_expansion}".strip()
    bm25_scores = _unit_normalize(
        bm25_similarities(expanded_query, [
            f"{document} {' '.join(book.get('search_terms', []))}"
            for document, book in zip(plot_documents, books)
        ])
    )
    tfidf_scores = lexical_similarities(movie_description, plot_documents)
    metadata_scores = [
        token_coverage(expanded_query, document)
        for document in metadata_documents
    ]
    fuzzy_title_scores = [
        title_similarity(movie_title, book["title"]) for book in books
    ]
    candidates = []
    for book, bm25, tfidf, metadata, fuzzy in zip(
        books,
        bm25_scores,
        tfidf_scores,
        metadata_scores,
        fuzzy_title_scores,
    ):
        lexical_score = (
            0.45 * bm25
            + 0.30 * tfidf
            + 0.15 * metadata
            + 0.10 * fuzzy
        )
        candidates.append({
            "book": book,
            "score": lexical_score,
            "stage_scores": {
                "lexical": lexical_score,
                "bm25": bm25,
                "tfidf": tfidf,
                "metadata": metadata,
                "title": fuzzy,
            },
        })
    return sorted(candidates, key=lambda item: item["score"], reverse=True)


def _lexical_result(
    movie_title,
    movie_description,
    query_expansion,
    ranked,
    top_k,
    fallback_reason=None,
):
    movie_profile = StoryProfile(title=movie_title)
    recommendations = []
    for candidate in ranked:
        book = candidate["book"]
        score = candidate["score"]
        if score < MIN_LEXICAL_SCORE:
            continue
        searchable_text = (
            f"{book['title']} {book['description']} "
            f"{' '.join(book.get('search_terms', []))}"
        )
        recommendations.append({
            "title": book["title"],
            "author": book["author"],
            "description": book["description"],
            "score": score,
            "contributions": {"lexical": score},
            "similarities": {
                "themes": 0.0,
                "characters": 0.0,
                "emotional_experience": 0.0,
                "embedding": 0.0,
                "lexical": score,
            },
            "stage_scores": candidate["stage_scores"],
            "profile": StoryProfile(title=book["title"]),
            "method": "lexical_tfidf",
            "matched_terms": lexical_match_terms(
                f"{movie_description} {query_expansion}",
                searchable_text,
            ),
            "source": book.get("source", "Local catalog"),
            "source_url": book.get("source_url"),
        })
    return {
        "movie_profile": movie_profile,
        "recommendations": recommendations[:top_k],
        "method": "lexical_tfidf",
        "ranking_mode": "lexical",
        "fallback_reason": fallback_reason,
    }


def _neural_profile_result(movie_title, movie_description, candidates, top_k):
    movie_profile = create_story_profile(movie_title, movie_description)
    recommendations = []
    for candidate in candidates:
        book = candidate["book"]
        profile = book.get("profile")
        if not is_valid_story_profile(profile) or profile.title != book["title"]:
            profile = create_story_profile(book["title"], book["description"])
        if len(profile.embedding) != len(movie_profile.embedding):
            raise ModelUnavailableError(
                "Story profiles have inconsistent embedding dimensions."
            )
        result = calculate_book_score(movie_profile, profile)
        recommendations.append({
            **{key: book[key] for key in ("title", "author", "description")},
            "score": result["score"],
            "contributions": result["contributions"],
            "similarities": result["similarities"],
            "stage_scores": {
                "lexical": candidate["stage_scores"]["lexical"],
                "bi_encoder": max(
                    0.0,
                    min(1.0, (result["similarities"]["embedding"] + 1.0) / 2.0),
                ),
                "cross_encoder": None,
            },
            "profile": profile,
            "method": "model",
            "matched_terms": lexical_match_terms(
                movie_description,
                f"{book['title']} {book['description']}",
            ),
            "source": book.get("source", "Local catalog"),
            "source_url": book.get("source_url"),
        })
    recommendations.sort(key=lambda item: item["score"], reverse=True)
    return {
        "movie_profile": movie_profile,
        "recommendations": recommendations[:top_k],
        "method": "model",
        "ranking_mode": "neural_profile",
        "fallback_reason": None,
    }


def _sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def _hybrid_result(
    movie_title,
    movie_description,
    candidates,
    top_k,
    weights,
):
    normalized_weights = dict(weights or DEFAULT_HYBRID_WEIGHTS)
    if set(normalized_weights) != set(DEFAULT_HYBRID_WEIGHTS):
        raise ValueError("hybrid_weights must define lexical, bi_encoder, and cross_encoder.")
    if any(
        not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in normalized_weights.values()
    ) or sum(normalized_weights.values()) <= 0:
        raise ValueError("hybrid_weights must be finite, non-negative, and non-zero.")
    weight_total = sum(normalized_weights.values())
    normalized_weights = {
        key: value / weight_total
        for key, value in normalized_weights.items()
    }

    movie_embedding = create_semantic_embedding(movie_description)
    candidate_embeddings = [None] * len(candidates)
    pending_indices = []
    pending_descriptions = []
    for index, candidate in enumerate(candidates):
        book = candidate["book"]
        profile = book.get("profile")
        if is_valid_story_profile(profile) and profile.title == book["title"]:
            candidate_embeddings[index] = profile.embedding
        else:
            pending_indices.append(index)
            pending_descriptions.append(book["description"])
    pending_embeddings = create_semantic_embeddings(pending_descriptions)
    for index, embedding in zip(pending_indices, pending_embeddings):
        candidate_embeddings[index] = embedding
    if any(len(embedding) != len(movie_embedding) for embedding in candidate_embeddings):
        raise ModelUnavailableError(
            "Candidate embeddings have inconsistent dimensions."
        )

    bi_scores = [
        max(0.0, min(1.0, (cosine_similarity(movie_embedding, embedding) + 1.0) / 2.0))
        for embedding in candidate_embeddings
    ]
    pairs = [
        (movie_description, candidate["book"]["description"])
        for candidate in candidates
    ]
    cross_scores = [_sigmoid(score) for score in score_cross_encoder(pairs)]
    if len(cross_scores) != len(candidates):
        raise ModelUnavailableError(
            "The cross-encoder returned an unexpected number of scores."
        )

    recommendations = []
    for candidate, bi_score, cross_score in zip(
        candidates,
        bi_scores,
        cross_scores,
    ):
        if candidate["stage_scores"]["lexical"] < MIN_LEXICAL_SCORE:
            continue
        book = candidate["book"]
        stage_scores = {
            "lexical": candidate["stage_scores"]["lexical"],
            "bi_encoder": bi_score,
            "cross_encoder": cross_score,
        }
        score = sum(
            normalized_weights[key] * stage_scores[key]
            for key in normalized_weights
        )
        searchable_text = (
            f"{book['title']} {book['description']} "
            f"{' '.join(book.get('search_terms', []))}"
        )
        recommendations.append({
            "title": book["title"],
            "author": book["author"],
            "description": book["description"],
            "score": score,
            "contributions": {
                key: normalized_weights[key] * stage_scores[key]
                for key in normalized_weights
            },
            "similarities": {
                "themes": 0.0,
                "characters": 0.0,
                "emotional_experience": 0.0,
                "embedding": bi_score,
                **stage_scores,
            },
            "stage_scores": stage_scores,
            "profile": book.get("profile", StoryProfile(title=book["title"])),
            "method": "hybrid_rerank",
            "matched_terms": lexical_match_terms(
                movie_description,
                searchable_text,
            ),
            "source": book.get("source", "Local catalog"),
            "source_url": book.get("source_url"),
        })
    recommendations.sort(key=lambda item: item["score"], reverse=True)
    return {
        "movie_profile": StoryProfile(title=movie_title),
        "recommendations": recommendations[:top_k],
        "method": "hybrid_rerank",
        "ranking_mode": "hybrid",
        "fallback_reason": None,
    }


def recommend_books(
    movie_title,
    movie_description,
    books,
    top_k=5,
    model_unavailable_reason=None,
    query_expansion="",
    ranking_mode="hybrid",
    candidate_pool_size=DEFAULT_CANDIDATE_POOL_SIZE,
    hybrid_weights=None,
):
    """Retrieve lexical candidates, then apply the selected ranking stage."""
    if ranking_mode not in {"hybrid", "lexical", "neural_profile"}:
        raise ValueError("ranking_mode must be hybrid, lexical, or neural_profile.")
    if (
        isinstance(candidate_pool_size, bool)
        or not isinstance(candidate_pool_size, int)
        or candidate_pool_size < 1
    ):
        raise ValueError("candidate_pool_size must be a positive integer.")
    movie_title, movie_description, valid_books = _validate_request(
        movie_title,
        movie_description,
        books,
        top_k,
    )
    ranked = _stage_one(
        movie_title,
        movie_description,
        valid_books,
        query_expansion,
    )
    if ranking_mode == "lexical":
        return _lexical_result(
            movie_title,
            movie_description,
            query_expansion,
            ranked,
            top_k,
        )

    shortlist = ranked[:candidate_pool_size]
    if model_unavailable_reason is not None:
        return _lexical_result(
            movie_title,
            movie_description,
            query_expansion,
            ranked,
            top_k,
            str(model_unavailable_reason),
        )
    try:
        if ranking_mode == "neural_profile":
            result = _neural_profile_result(
                movie_title,
                movie_description,
                shortlist,
                top_k,
            )
        else:
            result = _hybrid_result(
                movie_title,
                movie_description,
                shortlist,
                top_k,
                hybrid_weights,
            )
        return result
    except ModelUnavailableError as error:
        logger.warning(
            "%s ranking unavailable; returning Stage 1 lexical results: %s",
            ranking_mode,
            error,
        )
        result = _lexical_result(
            movie_title,
            movie_description,
            query_expansion,
            ranked,
            top_k,
            str(error),
        )
        result["requested_ranking_mode"] = ranking_mode
        return result
