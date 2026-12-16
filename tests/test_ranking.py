import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aftercredits.lexical_similarity import bm25_similarities
from aftercredits.model_runtime import ModelUnavailableError
from aftercredits.recommender import recommend_books
from aftercredits import story_profile
from aftercredits.story_profile import StoryProfile


class BM25Tests(unittest.TestCase):
    def test_bm25_returns_document_length_normalized_scores(self):
        scores = bm25_similarities(
            "resilience",
            [
                "resilience and friendship",
                "resilience " + "unrelated " * 120,
                "unrelated story",
            ],
        )
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])


class HybridRerankerTests(unittest.TestCase):
    books = [
        {
            "title": "The Long Journey",
            "author": "A. Writer",
            "description": "A lonely traveler discovers friendship and hope.",
            "source": "Open Library",
            "source_url": "https://openlibrary.org/works/OL1W",
            "search_terms": ["friendship"],
            "profile": StoryProfile(
                title="The Long Journey",
                embedding=[1.0, 0.0],
            ),
        },
        {
            "title": "A Different Story",
            "author": "B. Writer",
            "description": "A detective investigates a technical mystery.",
        },
    ]

    def test_hybrid_combines_stages_and_preserves_catalog_evidence(self):
        with patch(
            "aftercredits.recommender.create_semantic_embedding",
            return_value=[1.0, 0.0],
        ), patch(
            "aftercredits.recommender.create_semantic_embeddings",
            return_value=[[0.0, 1.0]],
        ) as batch_encode, patch(
            "aftercredits.recommender.score_cross_encoder",
            return_value=[2.0, -2.0],
        ):
            result = recommend_books(
                "A movie",
                "A lonely traveler discovers friendship and hope.",
                self.books,
                top_k=2,
                ranking_mode="hybrid",
            )

        self.assertEqual(result["method"], "hybrid_rerank")
        batch_encode.assert_called_once_with([
            "A detective investigates a technical mystery.",
        ])
        first = result["recommendations"][0]
        self.assertEqual(first["source"], "Open Library")
        self.assertEqual(first["source_url"], "https://openlibrary.org/works/OL1W")
        self.assertIn("friendship", first["matched_terms"])
        self.assertEqual(
            set(first["stage_scores"]),
            {"lexical", "bi_encoder", "cross_encoder"},
        )
        self.assertAlmostEqual(
            first["score"],
            0.20 * first["stage_scores"]["lexical"]
            + 0.30 * first["stage_scores"]["bi_encoder"]
            + 0.50 * first["stage_scores"]["cross_encoder"],
        )

    def test_missing_ml_dependencies_degrade_to_lexical_ranker(self):
        with patch(
            "aftercredits.recommender.create_semantic_embedding",
            side_effect=ModelUnavailableError("ML stack unavailable"),
        ):
            result = recommend_books(
                "A movie",
                "A lonely traveler discovers friendship and hope.",
                self.books,
                ranking_mode="hybrid",
            )
        self.assertEqual(result["method"], "lexical_tfidf")
        self.assertEqual(result["ranking_mode"], "lexical")
        self.assertIn("ML stack unavailable", result["fallback_reason"])


class StoryProfileInferenceTests(unittest.TestCase):
    def test_optional_tone_and_emotion_inference_are_skipped_by_default(self):
        with patch.object(story_profile, "extract_themes", return_value={}), patch.object(
            story_profile,
            "extract_character_traits",
            return_value={},
        ), patch.object(
            story_profile,
            "extract_emotional_experiences",
            return_value={},
        ), patch.object(
            story_profile,
            "create_embedding",
            return_value=[1.0, 0.0],
        ), patch.object(story_profile, "extract_tone") as extract_tone, patch.object(
            story_profile,
            "extract_emotions",
        ) as extract_emotions:
            profile = story_profile.create_story_profile("A story", "Text.")

        self.assertEqual(profile.tone, {})
        self.assertEqual(profile.emotions, {})
        extract_tone.assert_not_called()
        extract_emotions.assert_not_called()


if __name__ == "__main__":
    unittest.main()
