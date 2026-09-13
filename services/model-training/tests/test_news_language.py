import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app import news_language
from app.news_language import NewsLanguageRow
from app.schemas import NewsLanguagePredictRequest, NewsLanguageTrainRequest


class NewsLanguageTests(unittest.TestCase):
    def test_independent_teacher_survives_newer_local_self_label(self):
        trusted = {"modelProvider": "ARVAN"}
        local = {"modelProvider": "LOCAL_RULES"}
        manual = {"modelProvider": "MANUAL"}
        self.assertFalse(news_language._prefer_news_analysis(trusted, local))
        self.assertTrue(news_language._prefer_news_analysis(local, trusted))
        self.assertTrue(news_language._prefer_news_analysis(trusted, manual))

    def test_bounded_analysis_candidate_pool_is_teacher_stratified(self):
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        analyses = [
            {
                "_id": index,
                "newsId": index,
                "jsonValid": True,
                "eventType": "other",
                "impactLevel": "low",
                "modelProvider": "ARVAN" if index < 3 else "LOCAL_RULES",
                "analyzedAt": start + timedelta(minutes=index),
            }
            for index in range(20)
        ]

        class Cursor(list):
            def sort(self, *_args, **_kwargs):
                return self

        class Collection:
            def find(self, *_args, **_kwargs):
                return Cursor(analyses)

        selected = news_language._latest_analyses(
            {"newsaianalyses": Collection()},
            5,
        )

        # The pre-raw candidate pool keeps up to N rows per stratum; the final
        # corpus cap is applied only after missing/duplicate raws are removed.
        self.assertEqual(len(selected), 8)
        self.assertEqual(
            sum(
                1
                for row in selected
                if row["modelProvider"] == "ARVAN"
            ),
            3,
        )
        self.assertEqual(
            [row["newsId"] for row in selected],
            [0, 1, 2, 15, 16, 17, 18, 19],
        )

    def test_point_in_time_load_retains_old_teachers_and_excludes_self_labels(
        self,
    ):
        now = datetime.now(timezone.utc)
        start = now - timedelta(days=3)
        analyses = [
            {
                "_id": index,
                "newsId": index,
                "jsonValid": True,
                "eventType": "other",
                "impactLevel": "low",
                "currency": "USD",
                "tone": "neutral",
                "modelProvider": (
                    "ARVAN" if index < 3 else "LOCAL_RULES"
                ),
                "analyzedAt": start + timedelta(hours=index),
            }
            for index in range(20)
        ]
        analyses.extend(
            [
                {
                    "_id": 20,
                    "newsId": 20,
                    "jsonValid": True,
                    "eventType": "other",
                    "impactLevel": "low",
                    "modelProvider": "LOCAL_LANGUAGE",
                    "analyzedAt": now - timedelta(minutes=1),
                },
                {
                    "_id": 21,
                    "newsId": 21,
                    "jsonValid": True,
                    "eventType": "other",
                    "impactLevel": "low",
                    "modelProvider": "MANUAL",
                    "analyzedAt": now + timedelta(days=1),
                },
            ]
        )
        raws = [
            {
                "_id": index,
                "title": f"Market news item {index}",
                "body": "body",
                "contentHash": f"hash-{index}",
                # Raw text existed before the label. The loaded row must use
                # label availability to prevent temporal leakage.
                "availableTime": (
                    analyses[index]["analyzedAt"] - timedelta(hours=1)
                ),
            }
            for index in range(22)
        ]

        class Cursor(list):
            def sort(self, *_args, **_kwargs):
                return self

        class Collection:
            def __init__(self, values):
                self.values = values

            def find(self, *_args, **_kwargs):
                return Cursor(self.values)

        database = {
            "newsaianalyses": Collection(analyses),
            "newsraws": Collection(raws),
        }

        class Client:
            def __getitem__(self, _name):
                return database

            def close(self):
                return None

        settings = SimpleNamespace(
            mongo_uri="mongodb://unused",
            mongo_db_name="unused",
        )
        with patch.object(news_language, "MongoClient", return_value=Client()):
            rows = news_language.load_news_language_rows(settings, 5)

        self.assertEqual(len(rows), 5)
        self.assertEqual(
            [row.news_id for row in rows],
            ["0", "1", "2", "18", "19"],
        )
        self.assertEqual(
            sum(row.provider in news_language.TRUSTED_TEACHERS for row in rows),
            3,
        )
        self.assertNotIn("LOCAL_LANGUAGE", {row.provider for row in rows})
        self.assertNotIn("21", {row.news_id for row in rows})
        self.assertEqual(rows[0].available_at, analyses[0]["analyzedAt"])

    def test_row_retention_prefers_teacher_for_duplicate_content(self):
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)

        def row(index, provider, content_hash):
            return NewsLanguageRow(
                news_id=str(index),
                available_at=start + timedelta(hours=index),
                raw_text=f"item {index}",
                farsi_text=None,
                labels={
                    "event_type": "other",
                    "impact_level": "low",
                    "currency": "NONE",
                    "tone": "neutral",
                },
                affected_symbols=(),
                provider=provider,
                lineage=str(index),
                content_hash=content_hash,
            )

        retained = news_language._retain_bounded_rows(
            [
                row(0, "ARVAN", "same"),
                row(1, "LOCAL_RULES", "same"),
                row(2, "LOCAL_LANGUAGE", "self"),
                row(3, "LOCAL_RULES", "weak-3"),
                row(4, "LOCAL_RULES", "weak-4"),
            ],
            3,
        )
        self.assertEqual([item.news_id for item in retained], ["0", "3", "4"])

    def rows(self):
        templates = [
            (
                "Federal Reserve central bank rate decision USD EURUSD",
                "سیاست بانک مرکزی آمریکا و دلار",
                {
                    "event_type": "central_bank",
                    "impact_level": "high",
                    "currency": "USD",
                    "tone": "positive",
                },
                ("EURUSD", "XAUUSD"),
            ),
            (
                "Euro area CPI inflation report EUR",
                "گزارش تورم منطقه یورو",
                {
                    "event_type": "inflation",
                    "impact_level": "high",
                    "currency": "EUR",
                    "tone": "negative",
                },
                ("EURUSD",),
            ),
            (
                "UK employment jobs labor market GBP",
                "گزارش اشتغال و بازار کار بریتانیا",
                {
                    "event_type": "labor_market",
                    "impact_level": "medium",
                    "currency": "GBP",
                    "tone": "neutral",
                },
                ("GBPUSD",),
            ),
            (
                "Gold bullion commodity update XAU",
                "خبر کالا و طلای جهانی",
                {
                    "event_type": "commodity",
                    "impact_level": "low",
                    "currency": "XAU",
                    "tone": "unknown",
                },
                ("XAUUSD",),
            ),
        ]
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        rows = []
        for index in range(400):
            raw, farsi, labels, symbols = templates[index % len(templates)]
            rows.append(
                NewsLanguageRow(
                    news_id=str(index),
                    available_at=start + timedelta(hours=index),
                    raw_text=f"{raw} item {index % 7}",
                    farsi_text=f"{farsi} نمونه {index % 7}",
                    labels=labels,
                    affected_symbols=symbols,
                    provider="ARVAN",
                    lineage=f"{index}|{raw}|{labels}",
                )
            )
        return rows

    def test_canonical_event_families_are_bounded(self):
        self.assertEqual(
            news_language._canonical_event_type(
                "central_bank_interest_rate_decision"
            ),
            "central_bank",
        )
        self.assertEqual(
            news_language._canonical_event_type("geopolitical_risk"),
            "geopolitical",
        )
        self.assertEqual(
            news_language._canonical_event_type("unseen free text"),
            "other",
        )

    def test_structured_understanding_separates_release_numbers(self):
        result = news_language._structured_understanding(
            "US CPI actual 3.2% vs 3.1% forecast; previous 3.0%",
            "The inflation data were released today.",
            "BLS",
        )
        self.assertEqual(result["event_family"], "inflation")
        self.assertIn("USD", result["currencies"])
        self.assertEqual(result["event_phase"], "released")
        by_role = {
            claim["role"]: claim
            for claim in result["numeric_claims"]
        }
        self.assertAlmostEqual(by_role["actual"]["value"], 3.2)
        self.assertAlmostEqual(by_role["forecast"]["value"], 3.1)
        self.assertAlmostEqual(by_role["previous"]["value"], 3.0)
        self.assertEqual(
            by_role["actual"]["comparison"],
            "above_forecast",
        )

    def test_structured_understanding_maps_explicit_dow_jones_news(self):
        result = news_language._structured_understanding(
            "Dow Jones falls as Wall Street volatility rises",
            "US stocks moved after the opening bell.",
            "Example",
        )
        self.assertIn("DJIUSD", result["affected_symbols"])

    def test_structured_understanding_accepts_value_before_role(self):
        result = news_language._structured_understanding(
            "United States CPI rose to 3.2% actual",
            "The release was versus 3.1% forecast and 3.0% previous.",
            "BLS",
        )
        by_role = {
            claim["role"]: claim
            for claim in result["numeric_claims"]
        }
        self.assertAlmostEqual(by_role["actual"]["value"], 3.2)
        self.assertAlmostEqual(by_role["forecast"]["value"], 3.1)
        self.assertAlmostEqual(by_role["previous"]["value"], 3.0)
        self.assertEqual(
            by_role["actual"]["comparison"],
            "above_forecast",
        )
        self.assertNotIn(
            "RELEASE_WITHOUT_EXTRACTED_NUMERIC_VALUE",
            result["quality_flags"],
        )

    def test_persian_central_bank_language_and_source_are_distinct(self):
        result = news_language._structured_understanding(
            (
                "\u0628\u0627\u0646\u06a9 \u0645\u0631\u06a9\u0632\u06cc "
                "\u0627\u0631\u0648\u067e\u0627 \u0646\u0631\u062e "
                "\u0628\u0647\u0631\u0647 \u0631\u0627 25 "
                "\u0648\u0627\u062d\u062f \u067e\u0627\u06cc\u0647 "
                "\u06a9\u0627\u0647\u0634 \u062f\u0627\u062f"
            ),
            (
                "\u0627\u06cc\u0646 \u062a\u0635\u0645\u06cc\u0645 "
                "\u0627\u0645\u0631\u0648\u0632 \u0627\u0639\u0644\u0627\u0645 "
                "\u0634\u062f."
            ),
            "ECB",
        )
        self.assertEqual(result["event_family"], "central_bank")
        self.assertEqual(result["currencies"], ["EUR"])
        self.assertEqual(result["central_banks"], ["ECB"])
        self.assertEqual(result["stance"], "dovish")
        self.assertEqual(result["numeric_claims"][0]["unit"], "basis_points")
        source_only = news_language._structured_understanding(
            "Company publishes a general update",
            "",
            "Federal Reserve",
        )
        self.assertNotIn("USD", source_only["currencies"])
        self.assertEqual(source_only["event_family"], "corporate_market")

    def test_rumor_forces_language_level_abstention_evidence(self):
        result = news_language._structured_understanding(
            "Rumor: ceasefire talks may ease tensions",
            "The report is unconfirmed.",
            "UNKNOWN",
        )
        self.assertEqual(result["event_family"], "geopolitical")
        self.assertEqual(result["risk_sentiment"], "risk_on")
        self.assertIn(
            "RUMOR_OR_UNCONFIRMED",
            result["uncertainty_flags"],
        )
        self.assertLessEqual(result["structured_confidence"], 0.55)

    def test_trains_with_chronological_holdout_and_predicts_research_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            settings = SimpleNamespace(
                artifacts_path=Path(temporary),
                mongo_uri="mongodb://unused",
                mongo_db_name="unused",
            )
            with (
                patch.object(
                    news_language,
                    "load_news_language_rows",
                    return_value=self.rows(),
                ),
                patch.object(news_language, "_save_registry"),
            ):
                result = news_language.train_news_language_model(
                    NewsLanguageTrainRequest(
                        minimum_samples=300,
                        max_samples=1_000,
                        force=True,
                        max_features=8_000,
                        validation_fraction=0.15,
                        test_fraction=0.15,
                    ),
                    settings,
                )
            self.assertEqual(result.status, "trained")
            self.assertEqual(result.train_samples, 280)
            self.assertEqual(result.validation_samples, 60)
            self.assertEqual(result.test_samples, 60)
            with (
                patch.object(
                    news_language,
                    "load_news_language_rows",
                    return_value=self.rows(),
                ),
                patch.object(news_language, "_save_registry"),
            ):
                unchanged = news_language.train_news_language_model(
                    NewsLanguageTrainRequest(
                        minimum_samples=300,
                        max_samples=1_000,
                        force=False,
                        max_features=8_000,
                        validation_fraction=0.15,
                        test_fraction=0.15,
                    ),
                    settings,
                )
            self.assertEqual(unchanged.status, "skipped")
            self.assertEqual(unchanged.validation_samples, 60)
            self.assertGreater(
                unchanged.metrics[
                    "locked_test_weak_label_raw_event_type_macro_f1"
                ],
                0,
            )
            prediction = news_language.predict_news_language(
                NewsLanguagePredictRequest(
                    title="Federal Reserve central bank rate decision",
                    body="USD policy announcement",
                    source="TEST",
                ),
                settings,
            )
            self.assertEqual(prediction.event_type, "central_bank")
            self.assertEqual(prediction.event_family, "central_bank")
            self.assertIn("USD", prediction.currencies)
            self.assertEqual(
                prediction.schema_version,
                "news-language-structured-v2",
            )
            self.assertTrue(prediction.research_only)
            self.assertFalse(prediction.execution_allowed)
            self.assertIn("معامله", prediction.market_impact_fa)


if __name__ == "__main__":
    unittest.main()
