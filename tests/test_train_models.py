import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from scripts import model_features, train_model, train_upset_model


class ConfidenceIntervalTests(unittest.TestCase):
    def test_odds_market_probability_falls_back_to_popularity_per_race(self):
        frame = pd.DataFrame(
            [
                {"race_id": 1, "odds": 2.0, "popularity": 1},
                {"race_id": 1, "odds": 3.0, "popularity": 2},
                {"race_id": 1, "odds": 5.0, "popularity": 3},
                {"race_id": 2, "odds": np.nan, "popularity": 1},
                {"race_id": 2, "odds": 4.0, "popularity": 2},
                {"race_id": 2, "odds": 6.0, "popularity": 3},
            ]
        )
        popularity = pd.DataFrame(
            {
                "market_win_probability": [0.4, 0.3, 0.3, 0.5, 0.3, 0.2],
                "market_top3_probability": [0.8, 0.7, 0.6, 0.9, 0.7, 0.5],
            }
        )

        result = train_model._hybrid_market_probabilities(
            frame,
            popularity,
        )

        self.assertEqual(
            result["source"].tolist(),
            [
                "odds",
                "odds",
                "odds",
                "popularity_implied",
                "popularity_implied",
                "popularity_implied",
            ],
        )

    def test_bootstrap_confidence_intervals_use_race_and_day_clusters(self):
        rows = []
        for race_number in range(1, 13):
            race_date = f"2026-01-{((race_number - 1) // 3) + 1:02d}"
            for horse_number in range(1, 6):
                finish = horse_number
                rows.append(
                    {
                        "race_id": race_number,
                        "race_date": race_date,
                        "horse_number": horse_number,
                        "finish": finish,
                        "popularity": horse_number,
                        "model_score": 6 - horse_number,
                        "baseline_score": -horse_number,
                        "model_probability": (
                            0.8 if horse_number == 1 else 0.1
                        ),
                        "market_probability": (
                            0.7 if horse_number == 1 else 0.125
                        ),
                    }
                )

        frame = pd.DataFrame(rows)
        result = train_model._bootstrap_confidence_intervals(
            frame,
            model_score_column="model_score",
            baseline_score_column="baseline_score",
            model_probability_column="model_probability",
            market_probability_column="market_probability",
            repetitions=100,
        )

        self.assertEqual(
            result["bootstrap"]["race"]["cluster_unit"],
            "race",
        )
        self.assertEqual(
            result["bootstrap"]["calendar_day"]["cluster_unit"],
            "calendar_day",
        )
        self.assertEqual(result["bootstrap"]["race"]["repetitions"], 100)
        self.assertEqual(
            result["multiple_comparison_correction"]["method"],
            "Holm",
        )

    def test_bootstrap_skips_races_with_missing_baseline_scores(self):
        rows = []
        for race_number in range(1, 4):
            for horse_number in range(1, 6):
                rows.append(
                    {
                        "race_id": race_number,
                        "race_date": f"2026-01-0{race_number}",
                        "horse_number": horse_number,
                        "finish": horse_number,
                        "model_score": 6 - horse_number,
                        "baseline_score": (
                            np.nan if race_number == 3 else -horse_number
                        ),
                        "model_probability": (
                            0.8 if horse_number == 1 else 0.1
                        ),
                        "market_probability": (
                            0.7 if horse_number == 1 else 0.125
                        ),
                    }
                )
        frame = pd.DataFrame(rows)
        valid_frame = frame.loc[frame["race_id"].ne(3)]

        result = train_model._bootstrap_confidence_intervals(
            frame,
            model_score_column="model_score",
            baseline_score_column="baseline_score",
            model_probability_column="model_probability",
            market_probability_column="market_probability",
            repetitions=100,
        )
        expected = train_model._bootstrap_confidence_intervals(
            valid_frame,
            model_score_column="model_score",
            baseline_score_column="baseline_score",
            model_probability_column="model_probability",
            market_probability_column="market_probability",
            repetitions=100,
        )

        self.assertEqual(
            result["bootstrap"]["race"]["ndcg_at_3"]["estimate"],
            expected["bootstrap"]["race"]["ndcg_at_3"]["estimate"],
        )
        self.assertEqual(
            result["bootstrap"]["race"]["log_loss"]["estimate"],
            expected["bootstrap"]["race"]["log_loss"]["estimate"],
        )


class BodyWeightCoverageTests(unittest.TestCase):
    def test_reports_annual_body_weight_and_numeric_change_coverage(self):
        frame = pd.DataFrame(
            {
                "race_id": [1, 1, 1, 2, 2, 3, 3],
                "race_date": [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-02",
                    "2025-01-01",
                    "2025-01-01",
                ],
                "body_weight": [450, 460, 470, 480, np.nan, 490, 500],
                "weight_change": ["0", "-2", "invalid", None, 1, 2, -1],
            }
        )

        result = train_model.body_weight_coverage_by_year(frame)

        self.assertEqual(
            result["2024"],
            {
                "horses": 5,
                "body_weight_nonnull": 4,
                "weight_change_numeric": 3,
                "races": 2,
                "body_weight_complete_races": 1,
            },
        )
        self.assertEqual(
            result["2025"]["body_weight_complete_races"],
            1,
        )


class HistoricalFeatureTests(unittest.TestCase):
    def test_pace_features_use_prior_five_runs_and_ignore_target_results(self):
        first_corner_by_horse = {
            "Horse A": [1, 2, 3, 4, 1],
            "Horse B": [1, 1, 1, 1, 1],
            "Horse C": [3, 3, 3, 3, 3],
            "Horse D": [4, 4, 4, 4, 4],
        }
        last_corner_by_horse = {
            "Horse A": [2, 3, 2, 1, 1],
            "Horse B": [1, 1, 1, 1, 1],
            "Horse C": [3, 3, 3, 3, 3],
            "Horse D": [4, 4, 4, 4, 4],
        }
        historical_rows = []
        for race_number in range(5):
            for horse_index, horse_name in enumerate(first_corner_by_horse):
                first_corner = first_corner_by_horse[horse_name][race_number]
                last_corner = last_corner_by_horse[horse_name][race_number]
                historical_rows.append(
                    {
                        "race_id": race_number + 1,
                        "race_date": f"2020-01-0{race_number + 1}",
                        "finish": horse_index + 1,
                        "horse_number": horse_index + 1,
                        "horse_name": horse_name,
                        "sex_age": "牡4",
                        "jockey": f"Jockey {horse_name}",
                        "trainer": f"Trainer {horse_name}",
                        "corner_order": (
                            f"{first_corner} {last_corner} {last_corner}"
                        ),
                        "last_3f": 35 - horse_index,
                        "surface": "芝",
                        "distance_m": 1600,
                    }
                )
        history = pd.DataFrame(historical_rows)
        upcoming_horses = pd.DataFrame(
            [
                {
                    "horse_number": horse_index + 1,
                    "horse_name": horse_name,
                    "sex_age": "牡4",
                    "jockey": f"Jockey {horse_name}",
                    "trainer": f"Trainer {horse_name}",
                    "corner_order": None,
                    "last_3f": np.nan,
                }
                for horse_index, horse_name in enumerate(first_corner_by_horse)
            ]
        )
        race = {
            "id": 6,
            "race_date": "2020-01-06",
            "race_name": "Pace Test",
            "venue": "Tokyo",
            "surface": "芝",
            "distance_m": 1600,
            "race_number": 1,
            "start_time": "10:00",
        }

        prediction_rows = model_features.make_prediction_feature_rows(
            race,
            upcoming_horses,
            history,
        )

        self.assertAlmostEqual(
            prediction_rows.loc[0, "horse_recent_early_position_percentile_5"],
            0.6,
        )
        self.assertAlmostEqual(
            prediction_rows.loc[
                0,
                "horse_recent_last_corner_position_percentile_5",
            ],
            11 / 15,
        )
        self.assertEqual(prediction_rows["race_early_speed_count"].tolist(), [1] * 4)
        self.assertTrue(
            prediction_rows["race_lone_front_runner"].eq(1).all()
        )
        self.assertAlmostEqual(
            prediction_rows.loc[0, "horse_early_position_x_pace_pressure"],
            0.6,
        )

        target_entries = upcoming_horses.copy()
        target_entries["race_id"] = 6
        target_entries["race_date"] = "2020-01-06"
        target_entries["finish"] = np.nan
        target_entries["surface"] = "芝"
        target_entries["distance_m"] = 1600
        baseline_features = model_features.add_historical_performance_features(
            pd.concat([history, target_entries], ignore_index=True)
        )
        corrupted_target = target_entries.copy()
        corrupted_target["finish"] = [1, 2, 3, 4]
        corrupted_target["corner_order"] = "4 4 4 4"
        corrupted_target["last_3f"] = 20
        corrupted_features = model_features.add_historical_performance_features(
            pd.concat([history, corrupted_target], ignore_index=True)
        )
        baseline_target = baseline_features.loc[
            baseline_features["race_id"].eq(6),
            model_features.PACE_FEATURE_COLUMNS,
        ].reset_index(drop=True)
        corrupted_target_features = corrupted_features.loc[
            corrupted_features["race_id"].eq(6),
            model_features.PACE_FEATURE_COLUMNS,
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            baseline_target,
            corrupted_target_features,
            check_dtype=False,
        )
        self.assertAlmostEqual(
            baseline_target.loc[0, "horse_recent_closing_kick_5"],
            -0.6,
        )

    def test_uses_only_results_from_earlier_dates(self):
        horses = pd.DataFrame(
            [
                {
                    "race_date": "2020-01-01",
                    "finish": 1,
                    "horse_name": "Horse A",
                    "jockey": "Jockey A",
                    "trainer": "Trainer A",
                },
                {
                    "race_date": "2020-01-01",
                    "finish": 4,
                    "horse_name": "Horse B",
                    "jockey": "Jockey A",
                    "trainer": "Trainer A",
                },
                {
                    "race_date": "2020-01-02",
                    "finish": 4,
                    "horse_name": "Horse A",
                    "jockey": "Jockey A",
                    "trainer": "Trainer A",
                },
                {
                    "race_date": "2020-01-03",
                    "finish": np.nan,
                    "horse_name": "Horse A",
                    "jockey": "Jockey A",
                    "trainer": "Trainer A",
                },
            ]
        )

        result = model_features.add_historical_performance_features(horses)

        self.assertEqual(result.loc[0, "jockey_prior_starts"], 0)
        self.assertEqual(result.loc[1, "jockey_prior_starts"], 0)
        self.assertEqual(result.loc[2, "jockey_prior_starts"], 2)
        self.assertEqual(result.loc[2, "jockey_prior_win_rate"], 0.5)
        self.assertEqual(result.loc[2, "horse_prior_top3_rate"], 1.0)
        self.assertEqual(result.loc[3, "horse_prior_starts"], 2)
        self.assertEqual(result.loc[3, "horse_prior_top3_rate"], 0.5)

    def test_parses_jra_combined_sex_and_age(self):
        result = model_features.add_sex_age_features(
            pd.DataFrame({"sex_age": ["牡4", "牝3", "セン5", None]})
        )

        self.assertEqual(result["sex"].tolist()[:3], ["牡", "牝", "セン"])
        self.assertEqual(result["age"].tolist()[:3], [4, 3, 5])
        self.assertTrue(pd.isna(result.loc[3, "age"]))

    def test_prediction_rows_include_only_prior_history(self):
        race = {
            "id": 2,
            "race_date": "2020-01-02",
            "venue": "Tokyo",
            "distance_m": 1600,
            "surface": "Turf",
            "race_number": 11,
            "start_time": "10:30",
            "weather": "晴",
            "turf_condition": "良",
            "race_conditions": "{\"category\":\"重賞\"}",
        }
        horses = pd.DataFrame(
            [
                {
                    "horse_number": 1,
                    "horse_name": "Horse A",
                    "sex_age": "牡4",
                    "weight": 56.0,
                    "body_weight": 470,
                    "weight_change": 2,
                    "jockey": "Jockey A",
                    "trainer": "Trainer A",
                    "horse_mark": "(父)",
                    "popularity": 2,
                    "horse_prior_starts": 999,
                }
            ]
        )
        historical = pd.DataFrame(
            [
                {
                    "race_id": 1,
                    "race_date": "2020-01-01",
                    "finish": 1,
                    "horse_name": "Horse A",
                    "jockey": "Jockey A",
                    "trainer": "Trainer A",
                },
                {
                    "race_id": 3,
                    "race_date": "2020-01-02",
                    "finish": 3,
                    "horse_name": "Horse A",
                    "jockey": "Jockey A",
                    "trainer": "Trainer A",
                },
            ]
        )

        result = model_features.make_prediction_feature_rows(
            race,
            horses,
            historical,
        )

        self.assertEqual(result.loc[0, "horse_prior_starts"], 1)
        self.assertEqual(result.loc[0, "horse_prior_win_rate"], 1)
        self.assertEqual(result.loc[0, "jockey_prior_starts"], 1)
        self.assertEqual(result.loc[0, "weight"], 56.0)
        self.assertEqual(result.loc[0, "distance_m"], 1600)
        self.assertEqual(result.loc[0, "race_number"], 11)
        self.assertEqual(result.loc[0, "start_minutes"], 630)
        self.assertEqual(result.loc[0, "weather"], "晴")
        self.assertEqual(result.loc[0, "horse_mark"], "(父)")

    def test_recent_form_and_body_weight_trend_use_only_prior_dates(self):
        horses = pd.DataFrame(
            [
                {
                    "race_id": day,
                    "race_date": f"2020-01-0{day}",
                    "finish": finish,
                    "horse_name": "Horse A",
                    "jockey": "Jockey A",
                    "trainer": "Trainer A",
                    "venue": "Tokyo",
                    "race_name": "Same Stakes",
                    "surface": "Turf",
                    "distance_m": 1600,
                    "body_weight": 468 + day,
                    "last_3f": 35.0 + day,
                    "time": f"1:{30 + day}.0",
                }
                for day, finish in enumerate([1, 4, 3, 4, 4, 4], start=1)
            ]
            + [
                {
                    "race_id": 7,
                    "race_date": "2020-01-07",
                    "finish": np.nan,
                    "horse_name": "Horse A",
                    "jockey": "Jockey A",
                    "trainer": "Trainer A",
                    "venue": "Tokyo",
                    "race_name": "Same Stakes",
                    "surface": "Turf",
                    "distance_m": 1600,
                    "body_weight": 475,
                    "last_3f": np.nan,
                    "time": None,
                }
            ]
        )

        result = model_features.add_historical_performance_features(horses)
        current = result.iloc[-1]

        self.assertAlmostEqual(
            current["horse_recent_top3_rate_5"],
            2 / 15,
        )
        self.assertEqual(current["horse_prior_days_since_last_start"], 1)
        self.assertEqual(current["horse_prior_time_seconds"], 96)
        self.assertEqual(current["horse_prior_last_3f"], 41.0)
        self.assertEqual(current["horse_prior_body_weight_change"], 1)
        self.assertEqual(current["horse_course_distance_prior_starts"], 6)
        self.assertEqual(current["jockey_horse_prior_starts"], 6)

    def test_body_weight_history_block_uses_only_prior_races(self):
        body_weights = [
            [460, 420, 480, 500],
            [470, 430, 490, 510],
            [480, 440, 500, 520],
            [470, 450, 490, 530],
            [490, 440, 510, 540],
            [500, 460, 480, 520],
            [490, 450, 500, 530],
        ]
        changes = [10, -4, 2, -6, 8, -2, 99]
        rows = []
        for day, weights in enumerate(body_weights, start=1):
            for horse_index, horse_name in enumerate(
                ("Horse A", "Horse B", "Horse C", "Horse D"),
            ):
                rows.append(
                    {
                        "race_id": day,
                        "race_date": f"2020-01-{day:02d}",
                        "finish": horse_index + 1,
                        "horse_number": horse_index + 1,
                        "horse_name": horse_name,
                        "jockey": f"Jockey {horse_name}",
                        "trainer": f"Trainer {horse_name}",
                        "body_weight": weights[horse_index],
                        "weight_change": changes[day - 1],
                    }
                )
        horses = pd.DataFrame(rows)

        result = model_features.add_historical_performance_features(horses)
        current = result.loc[
            result["race_id"].eq(7)
            & result["horse_name"].eq("Horse A")
        ].iloc[0]
        self.assertAlmostEqual(current["horse_prior_body_weight_mean_5"], 482)
        self.assertAlmostEqual(current["horse_prior_body_weight_trend"], 18)
        self.assertAlmostEqual(
            current["horse_prior_weight_change_abs_mean"],
            4.4,
        )
        self.assertAlmostEqual(
            current["horse_prior_last_body_weight_race_percentile"],
            0.75,
        )

        changed_target = horses.copy()
        target_mask = changed_target["race_id"].eq(7)
        changed_target.loc[target_mask, "body_weight"] = 1000
        changed_target.loc[target_mask, "weight_change"] = 2000
        changed_result = model_features.add_historical_performance_features(
            changed_target
        )
        changed_current = changed_result.loc[
            changed_result["race_id"].eq(7)
            & changed_result["horse_name"].eq("Horse A")
        ].iloc[0]
        for feature in model_features.BODY_WEIGHT_HISTORY_FEATURE_COLUMNS:
            self.assertEqual(current[feature], changed_current[feature])

    def test_race_name_encoding_uses_earlier_races_only(self):
        history = pd.DataFrame(
            [
                {
                    "race_id": race_id,
                    "race_date": race_date,
                    "race_name": "Same Stakes",
                    "finish": finish,
                }
                for race_id, race_date, finishes in (
                    (1, "2020-01-01", [1, 2, 3, 4]),
                    (2, "2020-01-02", [1, 2, 3, 4]),
                )
                for finish in finishes
            ]
        )

        result = model_features.add_race_name_history_features(history)

        self.assertTrue(result.loc[:3, "race_name_prior_starts"].eq(0).all())
        self.assertTrue(result.loc[4:, "race_name_prior_starts"].eq(4).all())
        self.assertTrue(
            result.loc[4:, "race_name_prior_top3_rate"].eq(0.75).all()
        )

    def test_relative_features_rank_entries_within_each_race(self):
        entries = pd.DataFrame(
            {
                "race_id": [1, 1, 2, 2],
                "odds": [2.0, 10.0, 3.0, 6.0],
            }
        )

        result = model_features.add_race_relative_features(entries, ["odds"])

        self.assertEqual(result["odds_race_percentile"].tolist(), [0.5, 1, 0.5, 1])


class WalkForwardEvaluationTests(unittest.TestCase):
    def test_walk_forward_log_loss_uses_chronological_calibration_and_masking(self):
        rows = []
        for year in (2020, 2021, 2022):
            for day in range(1, 9):
                for horse_number, (target, signal) in enumerate(
                    ((1, 2.0), (1, 1.0), (0, -1.0)),
                    start=1,
                ):
                    rows.append(
                        {
                            "race_id": f"{year}-{day}",
                            "race_date": f"{year}-01-{day:02d}",
                            "horse_number": horse_number,
                            "target_top3": target,
                            "signal": signal,
                            "body_weight": 450 + horse_number,
                        }
                    )
        frame = pd.DataFrame(rows)
        frame["race_date"] = pd.to_datetime(frame["race_date"])
        prediction_calls = []
        ranking_test_frames = []

        class FakeRanker:
            def predict(self, features):
                prediction_calls.append(features.copy())
                body_weight = pd.to_numeric(
                    features["body_weight"],
                    errors="coerce",
                ).fillna(0)
                return (
                    features["signal"].to_numpy()
                    + body_weight.to_numpy() / 1000
                )

        def fake_evaluate_model(model, test, feature_columns):
            ranking_test_frames.append(test.copy())
            return (
                {
                    "race_level_top3": {
                        "mean_correct_picks": 1.0,
                        "ndcg_at_3": 0.5,
                    }
                },
                pd.DataFrame(),
            )

        with (
            patch.object(
                train_model,
                "build_model",
                side_effect=lambda *args: FakeRanker(),
            ),
            patch.object(train_model, "_fit_ranker", side_effect=lambda *args: args[0]),
            patch.object(
                train_model,
                "evaluate_model",
                side_effect=fake_evaluate_model,
            ),
        ):
            results = train_model.walk_forward_evaluate(
                frame,
                [],
                ["signal", "body_weight"],
                test_features_to_null=("body_weight",),
            )

        self.assertEqual([row["test_year"] for row in results], [2021, 2022])
        self.assertTrue(all(row["log_loss_status"] == "computed" for row in results))
        self.assertTrue(all(row["log_loss"] is not None for row in results))
        self.assertTrue(
            all(
                row["log_loss_calibration"]["train_end"]
                < row["log_loss_calibration"]["calibration_start"]
                for row in results
            )
        )
        self.assertEqual(len(ranking_test_frames), 2)
        self.assertTrue(
            all(frame["body_weight"].isna().all() for frame in ranking_test_frames)
        )
        masked_predictions = [
            features
            for features in prediction_calls
            if features["body_weight"].isna().all()
        ]
        self.assertEqual(len(masked_predictions), 4)

    def test_walk_forward_ablation_requires_non_worsening_both_metrics(self):
        baseline = [
            {
                "test_year": 2025,
                "log_loss": 0.5,
                "ndcg_at_3": 0.4,
            },
            {
                "test_year": 2026,
                "log_loss": 0.6,
                "ndcg_at_3": 0.5,
            },
        ]
        candidate = [
            {
                "test_year": 2025,
                "log_loss": 0.49,
                "ndcg_at_3": 0.41,
            },
            {
                "test_year": 2026,
                "log_loss": 0.61,
                "ndcg_at_3": 0.51,
            },
        ]

        result = train_model._compare_walk_forward_results(
            baseline,
            candidate,
        )

        self.assertFalse(result["not_worse_on_all_folds"])
        self.assertFalse(result["adopt_candidate"])

    def test_current_body_weight_selection_uses_log_loss_priority(self):
        comparison = {
            "metrics_complete": True,
            "same_folds": True,
            "comparison_by_year": [
                {"log_loss_delta": 0.003, "ndcg_at_3_delta": 0.005},
                {"log_loss_delta": 0.001, "ndcg_at_3_delta": -0.001},
            ],
        }

        exclude, status = (
            train_model._select_current_race_body_weight_features(
                comparison
            )
        )

        self.assertFalse(exclude)
        self.assertEqual(
            status,
            "kept_current_race_body_weight_features_log_loss_priority",
        )


class TopThreeModelTests(unittest.TestCase):
    def test_loads_optional_fields_and_excludes_result_leakage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "races.sqlite"
            with sqlite3.connect(database_path) as conn:
                conn.executescript(
                    """
                    CREATE TABLE races (
                        id INTEGER PRIMARY KEY, race_date TEXT, venue TEXT,
                        distance_m INTEGER, surface TEXT, direction TEXT,
                        race_name TEXT, race_number INTEGER, weather TEXT
                    );
                    CREATE TABLE horses (
                        id INTEGER PRIMARY KEY, race_id INTEGER, finish INTEGER,
                        frame INTEGER, horse_number INTEGER, horse_name TEXT,
                        sex_age TEXT, weight REAL, jockey TEXT, trainer TEXT,
                        body_weight INTEGER, weight_change INTEGER,
                        popularity INTEGER, odds REAL, time TEXT, margin TEXT,
                        last_3f REAL
                    );
                    """
                )
                for race_id, date in enumerate(
                    ("2020-01-01", "2020-01-02", "2020-01-03"), start=1
                ):
                    conn.execute(
                        "INSERT INTO races VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            race_id,
                            date,
                            "Tokyo",
                            1600,
                            "Turf",
                            "Left",
                            "Test Stakes",
                            11,
                            "Sunny",
                        ),
                    )
                    for number in range(1, 5):
                        conn.execute(
                            """
                            INSERT INTO horses VALUES (
                                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                                ?, ?, ?
                            )
                            """,
                            (
                                race_id * 10 + number,
                                race_id,
                                number,
                                1,
                                number,
                                f"Horse {number}",
                                f"牡{number + 2}",
                                56.0,
                                f"Jockey {number}",
                                f"Trainer {number}",
                                470 + number,
                                number - 2,
                                number,
                                None,
                                "1:30.0",
                                None,
                                34.0,
                            ),
                        )
            conn.close()

            original_db_path = train_model.DB_PATH
            train_model.DB_PATH = database_path
            try:
                data, features, categorical, numeric = train_model.load_data()
            finally:
                train_model.DB_PATH = original_db_path

        self.assertEqual(data["race_id"].nunique(), 3)
        self.assertIn("popularity", numeric)
        self.assertIn("body_weight", numeric)
        self.assertIn("weather", categorical)
        self.assertNotIn("finish", features)
        self.assertNotIn("time", features)
        self.assertNotIn("margin", features)
        self.assertNotIn("last_3f", features)
        self.assertTrue(data["horse_prior_starts"].ge(0).all())

    def test_top_three_metrics_rank_each_race_separately(self):
        predictions = pd.DataFrame(
            {
                "race_id": [1, 1, 1, 1, 2, 2, 2, 2],
                "horse_number": [1, 2, 3, 4, 1, 2, 3, 4],
                "finish": [4, 1, 2, 3, 3, 2, 1, 4],
                "score": [0.1, 0.9, 0.8, 0.7, 0.7, 0.8, 0.9, 0.1],
            }
        )

        metrics = train_model._top_three_metrics(predictions, "score")

        self.assertEqual(metrics["races"], 2)
        self.assertEqual(metrics["mean_correct_picks"], 3)
        self.assertEqual(metrics["winner_hit_rate"], 1)
        self.assertEqual(metrics["exact_top3_set_rate"], 1)
        self.assertEqual(metrics["excluded_races"], 0)

    def test_top_three_metrics_excludes_races_without_complete_top_three(self):
        predictions = pd.DataFrame(
            {
                "race_id": [1, 1, 1, 1, 2, 2, 2],
                "horse_number": [1, 2, 3, 4, 1, 2, 3],
                "finish": [4, 1, 2, 3, 2, 3, 4],
                "score": [0.1, 0.9, 0.8, 0.7, 0.9, 0.8, 0.7],
            }
        )

        metrics = train_model._top_three_metrics(predictions, "score")

        self.assertEqual(metrics["races"], 1)
        self.assertEqual(metrics["excluded_races"], 1)
        self.assertEqual(metrics["winner_hit_rate"], 1)

    def test_top_three_metrics_excludes_races_with_nan_scores(self):
        predictions = pd.DataFrame(
            {
                "race_id": [1] * 4 + [2] * 4,
                "horse_number": [1, 2, 3, 4] * 2,
                "finish": [1, 2, 3, 4] * 2,
                "score": [0.9, 0.8, np.nan, 0.1, 0.9, 0.8, 0.7, 0.1],
            }
        )

        metrics = train_model._top_three_metrics(predictions, "score")

        self.assertEqual(metrics["races"], 1)
        self.assertEqual(metrics["excluded_races"], 1)

    def test_popularity_baseline_excludes_whole_races_with_missing_popularity(self):
        class EqualProbabilityModel:
            def predict_proba(self, features):
                return np.full((len(features), 2), 0.5)

        test_data = pd.DataFrame(
            {
                "race_id": [1] * 4 + [2] * 4,
                "race_date": pd.to_datetime(
                    ["2025-01-01"] * 4 + ["2025-01-02"] * 4
                ),
                "venue": ["Tokyo"] * 8,
                "race_name": ["Test"] * 8,
                "horse_number": [1, 2, 3, 4] * 2,
                "finish": [1, 2, 3, 4] * 2,
                "target_top3": [1, 1, 1, 0] * 2,
                "popularity": [1, 2, 3, 4, np.nan, 1, 2, 3],
                "feature": range(8),
            }
        )

        metrics, _ = train_model.evaluate_model(
            EqualProbabilityModel(),
            test_data,
            ["feature"],
        )

        baseline = metrics["popularity_baseline"]
        self.assertEqual(baseline["races"], 1)
        self.assertEqual(baseline["excluded_races"], 0)
        self.assertEqual(baseline["excluded_incomplete_market_races"], 1)
        self.assertEqual(
            metrics["race_level_top3_on_market_coverage"]["races"],
            baseline["races"],
        )

    def test_prediction_output_breaks_score_ties_by_horse_number(self):
        class EqualProbabilityModel:
            def predict_proba(self, features):
                return np.full((len(features), 2), 0.5)

        test_data = pd.DataFrame(
            {
                "race_id": [1, 1, 1, 1],
                "race_date": pd.to_datetime(["2024-01-01"] * 4),
                "venue": ["Tokyo"] * 4,
                "race_name": ["Test"] * 4,
                "horse_number": [4, 2, 1, 3],
                "finish": [4, 2, 1, 3],
                "target_top3": [0, 1, 1, 1],
                "feature": [1, 2, 3, 4],
            }
        )

        _, predictions = train_model.evaluate_model(
            EqualProbabilityModel(),
            test_data,
            ["feature"],
        )
        ordered = predictions.sort_values("predicted_rank_in_race")

        self.assertEqual(
            ordered["horse_number"].tolist(),
            [1, 2, 3, 4],
        )

    def test_load_payouts_binds_numpy_race_ids_as_sqlite_integers(self):
        connection = sqlite3.connect(":memory:")
        try:
            connection.execute(
                """
                CREATE TABLE payouts (
                    race_id INTEGER, bet_type TEXT,
                    combination TEXT, amount INTEGER
                )
                """
            )
            connection.execute(
                "INSERT INTO payouts VALUES (101, '単勝', '1', 250)"
            )
            with patch.object(
                train_model,
                "_connect_database",
                return_value=connection,
            ):
                payouts = train_model.load_payouts_for_races(
                    pd.Series(np.array([101], dtype=np.int64))
                )
        finally:
            connection.close()

        self.assertEqual(payouts["race_id"].tolist(), [101])
        self.assertEqual(payouts["amount"].tolist(), [250])

    def test_payout_simulation_reports_return_rate_for_win_quinella_and_trio(self):
        predictions = pd.DataFrame(
            {
                "race_id": [1, 1, 1, 1, 2, 2, 2, 2],
                "horse_number": [3, 1, 2, 4, 3, 1, 2, 4],
                "predicted_rank_in_race": [1, 2, 3, 4, 1, 2, 3, 4],
            }
        )
        payouts = pd.DataFrame(
            {
                "race_id": [1, 1, 1],
                "bet_type": ["単勝", "馬連", "3連複"],
                "combination": ["3", "1-3", "1-2-3"],
                "amount": [150, 400, 1200],
            }
        )

        result = train_model.simulate_payout_returns(predictions, payouts)

        self.assertEqual(result["単勝"]["return_rate"], 1.5)
        self.assertEqual(result["馬連"]["return_rate"], 4.0)
        self.assertEqual(result["3連複"]["return_rate"], 12.0)
        self.assertEqual(result["単勝"]["stake_yen"], 100)
        self.assertEqual(result["単勝"]["coverage"], 0.5)

    def test_evaluates_ranker_scores_and_reports_ndcg(self):
        class RankingModel:
            def predict(self, features):
                return features["feature"].to_numpy()

        test_data = pd.DataFrame(
            {
                "race_id": [1, 1, 1, 1],
                "race_date": pd.to_datetime(["2024-01-01"] * 4),
                "venue": ["Tokyo"] * 4,
                "race_name": ["Test"] * 4,
                "horse_number": [1, 2, 3, 4],
                "finish": [1, 2, 3, 4],
                "target_top3": [1, 1, 1, 0],
                "feature": [4, 3, 2, 1],
            }
        )

        metrics, _ = train_model.evaluate_model(
            RankingModel(),
            test_data,
            ["feature"],
        )

        self.assertEqual(metrics["race_level_top3"]["mean_correct_picks"], 3)
        self.assertEqual(metrics["race_level_top3"]["ndcg_at_3"], 1)

    def test_popularity_market_model_normalizes_win_and_top3_probabilities(self):
        training_rows = []
        for race_id, winner_rank in enumerate([1, 1, 2, 1, 2, 1], start=1):
            for rank in range(1, 5):
                training_rows.append(
                    {
                        "race_id": race_id,
                        "popularity": rank,
                        "finish": (
                            1
                            if rank == winner_rank
                            else rank + 1
                            if rank < winner_rank
                            else rank
                        ),
                    }
                )
        market_model = train_model.PopularityMarketProbabilityModel.fit(
            pd.DataFrame(training_rows)
        )
        frame = pd.DataFrame(
            {
                "race_id": [10, 10, 10, 10, 11, 11, 11],
                "popularity": [1, 2, 3, 4, 1, 2, None],
            }
        )

        probabilities = market_model.predict_probabilities(frame)

        self.assertAlmostEqual(
            probabilities.loc[:3, "market_win_probability"].sum(),
            1,
        )
        self.assertAlmostEqual(
            probabilities.loc[:3, "market_top3_probability"].sum(),
            3,
        )
        self.assertTrue(
            probabilities.loc[:3, "market_win_probability"].is_monotonic_decreasing
        )
        self.assertTrue(
            probabilities.loc[4:, "market_top3_probability"].isna().all()
        )

    def test_segment_analysis_uses_common_popularity_race_coverage(self):
        test_data = pd.DataFrame(
            {
                "distance_m": [1200] * 4 + [2000] * 4,
                "surface": ["芝"] * 4 + ["ダート"] * 4,
                "turf_condition": ["良"] * 4 + [None] * 4,
                "dirt_condition": [None] * 4 + ["稍重"] * 4,
            }
        )
        predictions = pd.DataFrame(
            {
                "race_id": [1] * 4 + [2] * 4,
                "venue": ["中山"] * 4 + ["東京"] * 4,
                "horse_number": [1, 2, 3, 4] * 2,
                "finish": [1, 2, 3, 4] * 2,
                "popularity": [1, 2, 3, 4] * 2,
                "ranking_score": [4, 3, 2, 1] * 2,
                "predicted_rank_in_race": [1, 2, 3, 4] * 2,
            }
        )
        market_probabilities = pd.DataFrame(
            {
                "market_win_probability": [0.4, 0.3, 0.2, 0.1] * 2,
                "market_top3_probability": [0.8, 0.75, 0.7, 0.75] * 2,
            }
        )
        payouts = pd.DataFrame(
            columns=["race_id", "bet_type", "combination", "amount"]
        )

        result = train_model.segment_analysis(
            test_data,
            predictions,
            payouts,
            market_probabilities,
        )

        segment = result["venue"]["中山"]
        self.assertEqual(segment["races"], 1)
        self.assertEqual(segment["compared_races"], 1)
        self.assertEqual(segment["model_mean_correct_picks"], 3)
        self.assertEqual(
            segment["popularity_baseline_mean_correct_picks"],
            3,
        )
        self.assertTrue(segment["reference_only"])

    def test_segment_analysis_keeps_model_market_coverage_when_popularity_missing(self):
        test_data = pd.DataFrame(
            {
                "distance_m": [1600] * 8,
                "surface": ["芝"] * 8,
                "turf_condition": ["良"] * 8,
                "dirt_condition": [None] * 8,
            }
        )
        predictions = pd.DataFrame(
            {
                "race_id": [1] * 4 + [2] * 4,
                "venue": ["中山"] * 8,
                "horse_number": [1, 2, 3, 4] * 2,
                "finish": [1, 2, 3, 4] * 2,
                "popularity": [1, 2, 3, np.nan, 1, 2, 3, 4],
                "ranking_score": [4, 3, 2, 1] * 2,
                "predicted_rank_in_race": [1, 2, 3, 4] * 2,
            }
        )
        market_probabilities = pd.DataFrame(
            {
                "market_win_probability": [0.4, 0.3, 0.2, 0.1] * 2,
                "market_top3_probability": [0.8, 0.75, 0.7, 0.75] * 2,
            }
        )
        payouts = pd.DataFrame(
            columns=["race_id", "bet_type", "combination", "amount"]
        )

        result = train_model.segment_analysis(
            test_data,
            predictions,
            payouts,
            market_probabilities,
        )

        segment = result["venue"]["中山"]
        self.assertEqual(segment["compared_races"], 2)
        self.assertEqual(segment["popularity_compared_races"], 1)
        self.assertEqual(segment["excluded_incomplete_popularity_races"], 1)
        self.assertEqual(segment["model_mean_correct_picks"], 3)
        self.assertEqual(
            segment["popularity_baseline_mean_correct_picks"],
            3,
        )

    def test_filtered_returns_apply_validation_thresholds_without_retuning(self):
        predictions = pd.DataFrame(
            {
                "race_id": [1] * 4 + [2] * 4,
                "horse_number": [1, 2, 3, 4] * 2,
                "predicted_rank_in_race": [1, 2, 3, 4] * 2,
                "market_win_probability": [
                    0.4, 0.3, 0.2, 0.1, 0.5, 0.25, 0.15, 0.1
                ],
                "market_top3_probability": [
                    0.6, 0.6, 0.6, 0.6, 0.7, 0.6, 0.5, 0.2
                ],
                "blended_probability": [
                    0.9, 0.8, 0.7, 0.1, 0.5, 0.4, 0.3, 0.2
                ],
            }
        )
        payouts = pd.DataFrame(
            {
                "race_id": [1, 1, 1],
                "bet_type": ["単勝", "馬連", "3連複"],
                "combination": ["1", "1-2", "1-2-3"],
                "amount": [200, 500, 800],
            }
        )
        thresholds = {
            "単勝": {"threshold": 2.0, "selected_on": "validation"},
            "馬連": {"threshold": 0.2, "selected_on": "validation"},
            "3連複": {"threshold": 0.1, "selected_on": "validation"},
        }

        result = train_model.simulate_filtered_payout_returns(
            predictions,
            payouts,
            thresholds,
        )

        self.assertEqual(result["単勝"]["threshold"], 2.0)
        self.assertEqual(result["単勝"]["test_purchase_races"], 1)
        self.assertEqual(result["単勝"]["filtered_return_rate"], 2.0)
        self.assertEqual(result["馬連"]["test_purchase_races"], 1)
        self.assertEqual(result["3連複"]["test_purchase_races"], 1)

    def test_blend_alpha_uses_validation_log_loss(self):
        labels = pd.Series([1, 1, 0, 0])
        model_probabilities = pd.Series([0.85, 0.75, 0.15, 0.20])
        market_probabilities = pd.Series([0.20, 0.30, 0.70, 0.80])

        alpha, loss = train_model._choose_blend_alpha(
            labels,
            model_probabilities,
            market_probabilities,
        )

        self.assertEqual(alpha, 1)
        self.assertAlmostEqual(
            loss,
            train_model._binary_probability_metrics(
                labels,
                model_probabilities,
            )["log_loss"],
        )

    def test_sigmoid_calibration_accepts_ranker_scores(self):
        class RankingModel:
            def predict(self, features):
                return features["score"].to_numpy()

        features = pd.DataFrame({"score": [-2.0, -1.0, 1.0, 2.0]})
        labels = pd.Series([0, 0, 1, 1])
        estimator = RankingModel()
        calibrator = train_model._fit_score_calibrator(
            labels,
            estimator.predict(features),
        )
        calibrated = train_model.SigmoidCalibratedModel(
            estimator,
            calibrator,
            input_is_probability=False,
        )

        probabilities = calibrated.predict_proba(features)

        self.assertEqual(probabilities.shape, (4, 2))
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1))
        self.assertTrue(np.all(np.diff(probabilities[:, 1]) > 0))
        self.assertEqual(calibrated.predict(features).tolist(), [-2, -1, 1, 2])

    def test_metric_merge_preserves_old_keys_recursively(self):
        merged = train_model._merge_metrics_preserving_keys(
            {
                "existing": {"keep": 1, "replace": 2},
                "unchanged": 3,
            },
            {
                "existing": {"replace": 4},
                "added": 5,
            },
        )

        self.assertEqual(
            merged,
            {
                "existing": {"keep": 1, "replace": 4},
                "unchanged": 3,
                "added": 5,
            },
        )


class UpsetFeatureTests(unittest.TestCase):
    def test_chronological_split_falls_back_when_configured_train_period_is_empty(self):
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        data = pd.DataFrame(
            {
                "race_date": list(dates),
                "target_race_upset": [0, 1] * 10,
            }
        )

        train, validation, test, split = (
            train_upset_model.chronological_split(data)
        )

        self.assertEqual(
            split["strategy"],
            "chronological_date_proportions",
        )
        self.assertGreater(len(train), 0)
        self.assertGreater(len(validation), 0)
        self.assertGreater(len(test), 0)
        self.assertLess(train["race_date"].max(), validation["race_date"].min())
        self.assertLess(
            validation["race_date"].max(),
            test["race_date"].min(),
        )
        self.assertEqual(
            len(train) + len(validation) + len(test),
            len(data),
        )

    def test_chronological_split_keeps_configured_periods_when_available(self):
        dates = pd.to_datetime(
            ["2020-06-01", "2023-06-01", "2025-06-01"]
        )
        data = pd.DataFrame(
            {
                "race_date": dates,
                "target_race_upset": [0, 1, 0],
            }
        )

        train, validation, test, split = (
            train_upset_model.chronological_split(data)
        )

        self.assertEqual(split["strategy"], "configured_date_ranges")
        self.assertEqual(len(train), 1)
        self.assertEqual(len(validation), 1)
        self.assertEqual(len(test), 1)

    def test_selects_threshold_by_validation_balanced_accuracy(self):
        labels = pd.Series([0, 0, 1, 1, 0, 1])
        probabilities = np.array([0.1, 0.4, 0.35, 0.8, 0.45, 0.7])

        threshold = train_upset_model.choose_balanced_accuracy_threshold(
            labels,
            probabilities,
        )
        predictions = (probabilities >= threshold).astype(int)

        self.assertGreaterEqual(
            balanced_accuracy_score(labels, predictions),
            balanced_accuracy_score(labels, probabilities >= 0.5),
        )

    def test_upset_model_sigmoid_calibration_preserves_probability_contract(self):
        features = pd.DataFrame({"signal": np.linspace(-2, 2, 20)})
        labels = pd.Series([0] * 10 + [1] * 10)
        estimator = train_upset_model.make_pipeline([], ["signal"])
        estimator.fit(features, labels)
        raw_probability = estimator.predict_proba(features)[:, 1]
        calibrator = train_upset_model.fit_probability_calibrator(
            labels,
            raw_probability,
        )

        model = train_upset_model.SigmoidCalibratedModel(
            estimator,
            calibrator,
        )
        probabilities = model.predict_proba(features)

        self.assertEqual(probabilities.shape, (20, 2))
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
        self.assertIs(
            model.named_steps["classifier"],
            estimator.named_steps["classifier"],
        )
        self.assertEqual(
            type(model).__module__,
            "scripts.model_calibration",
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "upset_model.joblib"
            joblib.dump(model, model_path)
            scripts_directory = (
                Path(__file__).resolve().parents[1] / "scripts"
            )
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import joblib, sys; "
                        "import train_upset_model; "
                        "joblib.load(sys.argv[1])"
                    ),
                    str(model_path),
                ],
                cwd=scripts_directory,
                check=True,
                capture_output=True,
                text=True,
            )

    def test_aggregates_pre_race_field_without_using_current_popularity(self):
        races = pd.DataFrame(
            [
                {
                    "id": "1",
                    "race_id": "1",
                    "race_date": pd.Timestamp("2020-01-01"),
                    "venue": "Tokyo",
                    "race_name": "Same Stakes",
                    "surface": "Turf",
                    "distance_m": 1600,
                    "field_size": 3,
                    "target_race_upset": 1,
                },
                {
                    "id": "2",
                    "race_id": "2",
                    "race_date": pd.Timestamp("2020-01-02"),
                    "venue": "Tokyo",
                    "race_name": "Same Stakes",
                    "surface": "Turf",
                    "distance_m": 1600,
                    "field_size": 3,
                    "target_race_upset": 0,
                },
            ]
        )
        horses = pd.DataFrame(
            [
                {
                    "race_id": race_id,
                    "finish": finish,
                    "horse_number": number,
                    "horse_name": f"Horse {number}",
                    "sex_age": "牡4",
                    "frame": number,
                    "weight": 56.0,
                    "body_weight": 470 + number,
                    "weight_change": number - 2,
                    "jockey": f"Jockey {number}",
                    "trainer": f"Trainer {number}",
                    "popularity": number + 5,
                    "odds": None,
                }
                for race_id, finishes in (("1", (1, 2, 3)), ("2", (1, 2, 3)))
                for number, finish in enumerate(finishes, start=1)
            ]
        )
        horses["race_date"] = horses["race_id"].map(
            {"1": pd.Timestamp("2020-01-01"), "2": pd.Timestamp("2020-01-02")}
        )

        featured, categorical, numeric = train_upset_model.add_race_features(
            races,
            races[["id", "race_date"]].rename(columns={"id": "id"}),
            horses,
        )

        self.assertIn("field_body_weight_mean", numeric)
        self.assertIn("field_jockey_prior_top3_rate_mean", numeric)
        self.assertIn("race_name_prior_upset_rate", numeric)
        self.assertIn("venue", categorical)
        self.assertNotIn("race_name", categorical)
        self.assertNotIn("popularity", categorical + numeric)
        self.assertNotIn("odds", categorical + numeric)
        self.assertNotIn("finish", categorical + numeric)
        self.assertAlmostEqual(featured.loc[0, "field_body_weight_mean"], 472)
        self.assertEqual(featured.loc[0, "field_horse_prior_starts_mean"], 0)
        self.assertGreater(featured.loc[1, "field_horse_prior_starts_mean"], 0)
        self.assertEqual(featured.loc[0, "race_name_prior_races"], 0)
        self.assertEqual(featured.loc[1, "race_name_prior_races"], 1)
        self.assertEqual(featured.loc[1, "race_name_prior_upset_rate"], 1)


if __name__ == "__main__":
    unittest.main()
