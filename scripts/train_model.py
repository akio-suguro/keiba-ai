from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sqlalchemy.engine import Connection
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, ndcg_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

if __package__:
    from .model_calibration import (
        PopularityMarketProbabilityModel,
        OddsMarketProbabilityModel,
        IsotonicProbabilityCalibrator,
        TemperatureScalingCalibrator,
        SigmoidCalibratedModel,
    )
    from .model_features import (
        BODY_WEIGHT_HISTORY_FEATURE_COLUMNS,
        HISTORICAL_FEATURE_COLUMNS,
        PACE_FEATURE_COLUMNS,
        add_race_name_history_features,
        add_race_relative_features,
        add_historical_performance_features,
        add_sex_age_features,
    )
else:
    from model_calibration import (
        PopularityMarketProbabilityModel,
        OddsMarketProbabilityModel,
        IsotonicProbabilityCalibrator,
        TemperatureScalingCalibrator,
        SigmoidCalibratedModel,
    )
    from model_features import (
        BODY_WEIGHT_HISTORY_FEATURE_COLUMNS,
        HISTORICAL_FEATURE_COLUMNS,
        PACE_FEATURE_COLUMNS,
        add_race_name_history_features,
        add_race_relative_features,
        add_historical_performance_features,
        add_sex_age_features,
    )

if __package__:
    from .database import (
        connect_db,
        read_sql_query,
        table_columns,
    )
else:
    from database import (
        connect_db,
        read_sql_query,
        table_columns,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "keiba.db"
OUTPUT_DIR = PROJECT_ROOT / "data" / "model"

RANDOM_STATE = 42
TRAINING_WINDOW_YEARS = 5
FEATURE_HISTORY_YEARS = 10
WALK_FORWARD_FOLDS = 3
CURRENT_RACE_BODY_WEIGHT_FEATURE_COLUMNS = [
    "body_weight",
    "weight_change",
    "horse_prior_body_weight_change",
]

RACE_FEATURES = (
    "race_date",
    "venue",
    "distance_m",
    "surface",
    "direction",
    "race_name",
    "race_number",
    "start_time",
    "weather",
    "turf_condition",
    "dirt_condition",
    "race_grade",
    "race_conditions",
)
HORSE_FEATURES = (
    "finish",
    "frame",
    "horse_number",
    "horse_name",
    "sex_age",
    "weight",
    "time",
    "last_3f",
    "jockey",
    "trainer",
    "body_weight",
    "weight_change",
    "popularity",
    "odds",
    "horse_mark",
    "corner_order",
)


def _table_columns(
    conn: Connection | sqlite3.Connection,
    table: str,
) -> set[str]:
    return table_columns(conn, table)


def _connect_database() -> Connection | sqlite3.Connection:
    if os.environ.get("DATABASE_URL", "").strip():
        return connect_db()
    return sqlite3.connect(DB_PATH)


def load_data():
    """Load race entries and use only information available before the start."""
    if not os.environ.get("DATABASE_URL", "").strip() and not DB_PATH.exists():
        raise FileNotFoundError(f"DBが見つかりません: {DB_PATH}")

    conn = _connect_database()
    try:
        race_columns = _table_columns(conn, "races")
        horse_columns = _table_columns(conn, "horses")
        required_races = {"id", "race_date"}
        required_horses = {
            "race_id",
            "finish",
            "horse_number",
            "horse_name",
        }
        missing_races = required_races - race_columns
        missing_horses = required_horses - horse_columns
        if missing_races or missing_horses:
            raise ValueError(
                "DB schema is missing required columns: "
                f"races={sorted(missing_races)}, "
                f"horses={sorted(missing_horses)}"
            )
        latest_date_frame = read_sql_query(
            "SELECT MAX(race_date) AS latest_date FROM races",
            conn,
        )
        latest_date = pd.to_datetime(
            latest_date_frame.loc[0, "latest_date"],
            errors="coerce",
        )
        if pd.isna(latest_date):
            raise ValueError("レース日が有効な学習データがありません。")
        history_start = (
            latest_date - pd.DateOffset(years=FEATURE_HISTORY_YEARS)
        ).date().isoformat()

        race_select = [
            f'r."{column}" AS "{column}"'
            if column in race_columns
            else f'NULL AS "{column}"'
            for column in RACE_FEATURES
        ]
        horse_select = [
            f'h."{column}" AS "{column}"'
            if column in horse_columns
            else f'NULL AS "{column}"'
            for column in HORSE_FEATURES
        ]
        query = f"""
            SELECT
                r.id AS race_id,
                {", ".join(race_select)},
                {", ".join(horse_select)}
            FROM horses h
            JOIN races r ON r.id = h.race_id
            WHERE h.finish IS NOT NULL
              AND r.race_date IS NOT NULL
              AND r.race_date >= ?
        """
        df = read_sql_query(query, conn, params=(history_start,))
    finally:
        conn.close()

    if df.empty:
        raise ValueError("学習対象のデータがありません。")

    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df["finish"] = pd.to_numeric(df["finish"], errors="coerce")
    df["horse_number"] = pd.to_numeric(
        df["horse_number"],
        errors="coerce",
    )
    df = df.dropna(
        subset=["race_date", "finish", "horse_number", "horse_name"]
    ).copy()
    df = df[
        df["finish"].ge(1)
        & df["finish"].mod(1).eq(0)
        & df["horse_number"].ge(1)
    ].copy()

    if df.empty:
        raise ValueError("有効な着順・馬番データがありません。")

    # Train only on races with one unambiguous first, second and third place.
    valid_races = []
    for race_id, group in df.groupby("race_id", sort=False):
        placed = group.loc[group["finish"].isin([1, 2, 3])]
        if (
            placed["finish"].value_counts().reindex([1, 2, 3], fill_value=0).eq(1).all()
            and group["horse_number"].is_unique
        ):
            valid_races.append(race_id)
    df = df[df["race_id"].isin(valid_races)].copy()
    if df.empty:
        raise ValueError("1〜3着が確定した有効なレースがありません。")

    for column in (
        "distance_m",
        "race_number",
        "frame",
        "weight",
        "body_weight",
        "weight_change",
        "popularity",
        "odds",
    ):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if "start_time" in df.columns:
        time_parts = df["start_time"].astype("string").str.extract(
            r"(\d{1,2})[:：](\d{2})"
        )
        df["start_minutes"] = (
            pd.to_numeric(time_parts[0], errors="coerce") * 60
            + pd.to_numeric(time_parts[1], errors="coerce")
        )

    field_size = df.groupby("race_id")["horse_number"].transform("size")
    invalid_popularity = (
        df["popularity"].notna()
        & (
            df["popularity"].lt(1)
            | df["popularity"].gt(field_size)
            | df["popularity"].mod(1).ne(0)
        )
    )
    df.loc[invalid_popularity, "popularity"] = pd.NA
    df.loc[df["odds"].le(0), "odds"] = pd.NA

    df = add_sex_age_features(df)
    df = add_historical_performance_features(df)
    df = add_race_name_history_features(df)
    df = add_race_relative_features(
        df,
        [
            "popularity",
            "odds",
            "horse_prior_starts",
            "horse_prior_win_rate",
            "horse_prior_top3_rate",
            "horse_recent_win_rate_5",
            "horse_recent_top3_rate_5",
            "horse_surface_prior_top3_rate",
            "horse_course_distance_prior_top3_rate",
            "jockey_horse_prior_top3_rate",
        ],
    )
    df["target_top3"] = df["finish"].le(3).astype(int)

    categorical_candidates = [
        "venue",
        "surface",
        "direction",
        "weather",
        "turf_condition",
        "dirt_condition",
        "race_grade",
        "race_conditions",
        "sex",
        "jockey",
        "trainer",
        "horse_mark",
    ]
    numeric_candidates = [
        "distance_m",
        "race_number",
        "start_minutes",
        "frame",
        "horse_number",
        "age",
        "weight",
        "body_weight",
        "weight_change",
        "popularity",
        "odds",
        *HISTORICAL_FEATURE_COLUMNS,
        *[
            f"{column}_race_percentile"
            for column in (
                "popularity",
                "odds",
                "horse_prior_starts",
                "horse_prior_win_rate",
                "horse_prior_top3_rate",
                "horse_recent_win_rate_5",
                "horse_recent_top3_rate_5",
                "horse_surface_prior_top3_rate",
                "horse_course_distance_prior_top3_rate",
                "jockey_horse_prior_top3_rate",
            )
        ],
    ]
    categorical_features = [
        column
        for column in categorical_candidates
        if column in df.columns and df[column].notna().any()
    ]
    numeric_features = [
        column
        for column in numeric_candidates
        if column in df.columns and pd.to_numeric(
            df[column], errors="coerce"
        ).notna().any()
    ]

    for column in categorical_features:
        df[column] = (
            df[column]
            .fillna("不明")
            .astype(str)
            .replace("", "不明")
        )
    for column in numeric_features:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    feature_columns = categorical_features + numeric_features
    if not feature_columns:
        raise ValueError("使用可能な特徴量がありません。")

    return df, feature_columns, categorical_features, numeric_features


def chronological_split(df):
    """Create chronological train/validation/test sets by whole race dates."""
    dates = sorted(df["race_date"].dt.normalize().dropna().unique())
    if len(dates) < 3:
        raise ValueError(
            "時系列の学習・検証・テストには異なる開催日が3日以上必要です。"
        )

    train_cutoff = max(1, min(int(len(dates) * 0.70), len(dates) - 2))
    validation_cutoff = max(
        train_cutoff + 1,
        min(int(len(dates) * 0.85), len(dates) - 1),
    )
    validation_start = pd.Timestamp(dates[train_cutoff])
    test_start = pd.Timestamp(dates[validation_cutoff])

    train_df = df[df["race_date"] < validation_start].copy()
    validation_df = df[
        (df["race_date"] >= validation_start)
        & (df["race_date"] < test_start)
    ].copy()
    test_df = df[df["race_date"] >= test_start].copy()
    if train_df.empty or validation_df.empty or test_df.empty:
        raise ValueError(
            "学習・検証・テストのいずれかが空です。"
        )
    if (
        set(train_df["race_id"]) & set(validation_df["race_id"])
        or set(train_df["race_id"]) & set(test_df["race_id"])
        or set(validation_df["race_id"]) & set(test_df["race_id"])
    ):
        raise ValueError("同一レースが複数のデータ区分に含まれています。")
    if train_df["target_top3"].nunique() < 2:
        raise ValueError("学習データの正解ラベルが1種類しかありません。")

    return train_df, validation_df, test_df, validation_start, test_start


def build_model(
    categorical_features,
    numeric_features,
):
    """Build a race-grouped LambdaRank model."""
    transformers = []
    if numeric_features:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="不明",
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=10,
                                sparse_output=True,
                            ),
                        ),
                    ]
                ),
                categorical_features,
            )
        )
    if not transformers:
        raise ValueError("モデルに使用できる特徴量がありません。")

    return Pipeline(
        steps=[
            (
                "preprocessor",
                ColumnTransformer(
                    transformers=transformers,
                    sparse_threshold=1.0,
                ),
            ),
            (
                "ranker",
                lgb.LGBMRanker(
                    objective="lambdarank",
                    metric="ndcg",
                    n_estimators=180,
                    learning_rate=0.05,
                    num_leaves=20,
                    min_child_samples=30,
                    lambdarank_truncation_level=3,
                    random_state=RANDOM_STATE,
                    verbosity=-1,
                ),
            ),
        ]
    )


def _fit_ranker(model, data: pd.DataFrame, feature_columns: list[str]):
    """Sort rows by race before passing LightGBM's contiguous group sizes."""
    ordered = data.sort_values(
        ["race_id", "horse_number"],
        kind="stable",
    )
    group_sizes = ordered.groupby("race_id", sort=False).size().tolist()
    model.fit(
        ordered[feature_columns],
        ordered["target_top3"].astype(int),
        ranker__group=group_sizes,
        ranker__eval_at=(3,),
    )
    return model


def _fit_score_calibrator(
    labels: pd.Series,
    scores,
) -> LogisticRegression:
    """Fit Platt scaling directly on ranking scores from validation."""
    y = np.asarray(labels, dtype=int)
    values = np.asarray(scores, dtype=float).reshape(-1, 1)
    if len(y) != len(values) or len(np.unique(y)) != 2:
        raise ValueError(
            "確率校正には両クラスを含む時系列検証データが必要です。"
        )
    if not np.isfinite(values).all():
        raise ValueError("確率校正用のランキングスコアが有限値ではありません。")
    calibrator = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    calibrator.fit(values, y)
    return calibrator


def _plackett_luce_top3_probabilities(
    win_probabilities: np.ndarray,
) -> np.ndarray:
    """Convert win probabilities to top-three probabilities via Plackett-Luce."""
    weights = np.asarray(win_probabilities, dtype=float)
    if (
        weights.ndim != 1
        or len(weights) < 3
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("市場の勝率は3頭以上の有限な非負値が必要です。")

    weights = weights / weights.sum()
    field_size = len(weights)
    top3_probabilities = np.zeros(field_size, dtype=float)
    for first, first_probability in enumerate(weights):
        top3_probabilities[first] += first_probability
        remaining_after_first = 1 - first_probability
        for second, second_weight in enumerate(weights):
            if second == first:
                continue
            second_probability = (
                first_probability * second_weight / remaining_after_first
            )
            top3_probabilities[second] += second_probability
            remaining_after_second = (
                remaining_after_first - second_weight
            )
            for third, third_weight in enumerate(weights):
                if third == first or third == second:
                    continue
                top3_probabilities[third] += (
                    second_probability
                    * third_weight
                    / remaining_after_second
                )
    return np.clip(top3_probabilities, 0, 1)


def market_top3_probabilities(
    frame: pd.DataFrame,
    market_model: PopularityMarketProbabilityModel,
) -> pd.Series:
    """Return popularity-derived top-three probabilities for complete races."""
    return market_model.predict_probabilities(frame)[
        "market_top3_probability"
    ]


def market_coverage_by_year(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Count odds and popularity coverage, including complete race coverage."""
    required = {"race_id", "race_date", "odds", "popularity"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"市場カバレッジに必要な列がありません: {sorted(missing)}")
    rows = frame[list(required)].copy()
    rows["year"] = pd.to_datetime(
        rows["race_date"],
        errors="coerce",
    ).dt.year
    rows["odds"] = pd.to_numeric(rows["odds"], errors="coerce")
    rows["popularity"] = pd.to_numeric(
        rows["popularity"],
        errors="coerce",
    )
    race_coverage = rows.groupby(
        ["year", "race_id"],
        sort=True,
        dropna=False,
    ).agg(
        horses=("race_id", "size"),
        odds_nonnull=("odds", "count"),
        popularity_nonnull=("popularity", "count"),
        popularity_unique=("popularity", "nunique"),
    )
    race_coverage["odds_complete"] = (
        race_coverage["odds_nonnull"].eq(race_coverage["horses"])
    )
    race_coverage["popularity_complete"] = (
        race_coverage["popularity_nonnull"].eq(race_coverage["horses"])
    )
    race_coverage["popularity_valid"] = (
        race_coverage["popularity_complete"]
        & race_coverage["popularity_unique"].eq(race_coverage["horses"])
        & race_coverage["horses"].ge(3)
    )
    yearly = race_coverage.groupby("year", sort=True).agg(
        horses=("horses", "sum"),
        races=("horses", "size"),
        odds_nonnull=("odds_nonnull", "sum"),
        popularity_nonnull=("popularity_nonnull", "sum"),
        odds_complete_races=("odds_complete", "sum"),
        popularity_complete_races=("popularity_complete", "sum"),
        popularity_valid_races=("popularity_valid", "sum"),
    )
    return {
        str(int(year)): {
            key: int(value)
            for key, value in row.items()
        }
        for year, row in yearly.iterrows()
    }


def body_weight_coverage_by_year(
    frame: pd.DataFrame,
) -> dict[str, dict[str, int]]:
    """Count body-weight and numeric weight-change coverage by race year."""
    required = {
        "race_id",
        "race_date",
        "body_weight",
        "weight_change",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"馬体重カバレッジに必要な列がありません: {sorted(missing)}"
        )
    rows = frame[list(required)].copy()
    rows["year"] = pd.to_datetime(
        rows["race_date"],
        errors="coerce",
    ).dt.year
    rows["weight_change"] = pd.to_numeric(
        rows["weight_change"],
        errors="coerce",
    )
    rows["weight_change_valid"] = (
        rows["weight_change"].notna()
        & np.isfinite(rows["weight_change"])
    )
    race_coverage = rows.groupby(
        ["year", "race_id"],
        sort=True,
        dropna=False,
    ).agg(
        horses=("race_id", "size"),
        body_weight_nonnull=("body_weight", "count"),
        weight_change_numeric=("weight_change_valid", "sum"),
    )
    race_coverage["body_weight_complete"] = (
        race_coverage["body_weight_nonnull"].eq(race_coverage["horses"])
    )
    yearly = race_coverage.groupby("year", sort=True).agg(
        horses=("horses", "sum"),
        body_weight_nonnull=("body_weight_nonnull", "sum"),
        weight_change_numeric=("weight_change_numeric", "sum"),
        races=("horses", "size"),
        body_weight_complete_races=("body_weight_complete", "sum"),
    )
    return {
        str(int(year)): {
            key: int(value)
            for key, value in row.items()
        }
        for year, row in yearly.iterrows()
    }


def _hybrid_market_probabilities(
    frame: pd.DataFrame,
    popularity_probabilities: pd.DataFrame,
) -> pd.DataFrame:
    """Use odds probabilities for complete races; otherwise keep popularity."""
    odds_probabilities = OddsMarketProbabilityModel.predict_probabilities(frame)
    result = popularity_probabilities.copy()
    odds_valid = odds_probabilities["market_top3_probability"].notna()
    result.loc[odds_valid, "market_win_probability"] = (
        odds_probabilities.loc[
            odds_valid,
            "market_win_probability",
        ].to_numpy()
    )
    result.loc[odds_valid, "market_top3_probability"] = (
        odds_probabilities.loc[
            odds_valid,
            "market_top3_probability",
        ].to_numpy()
    )
    result["source"] = np.where(
        odds_valid,
        "odds",
        "popularity_implied",
    )
    return result


def _choose_blend_alpha(
    labels: pd.Series,
    model_probabilities: pd.Series,
    market_probabilities: pd.Series,
) -> tuple[float, float]:
    """Choose the model/market blend minimizing validation log loss."""
    y = np.asarray(labels, dtype=int)
    model_values = np.asarray(model_probabilities, dtype=float)
    market_values = np.asarray(market_probabilities, dtype=float)
    if (
        len(y) != len(model_values)
        or len(y) != len(market_values)
        or not np.isfinite(model_values).all()
        or not np.isfinite(market_values).all()
    ):
        raise ValueError("ブレンド検証データに欠損または不正な確率があります。")
    if len(np.unique(y)) != 2:
        raise ValueError("ブレンド検証には両クラスのラベルが必要です。")

    candidates = []
    for alpha in np.linspace(0, 1, 101):
        blended = alpha * model_values + (1 - alpha) * market_values
        loss = float(log_loss(y, blended, labels=[0, 1]))
        candidates.append((loss, -float(alpha), float(alpha)))
    loss, _, alpha = min(candidates)
    return alpha, loss


def _binary_probability_metrics(
    labels: pd.Series,
    probabilities: pd.Series,
) -> dict[str, float | int]:
    y = np.asarray(labels, dtype=int)
    values = np.asarray(probabilities, dtype=float)
    if (
        len(y) != len(values)
        or not len(y)
        or not np.isfinite(values).all()
        or ((values < 0) | (values > 1)).any()
    ):
        raise ValueError("確率評価に無効な入力があります。")
    return {
        "horses": int(len(y)),
        "log_loss": float(log_loss(y, values, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, values)),
    }


def _merge_metrics_preserving_keys(
    existing: dict,
    updates: dict,
) -> dict:
    """Update metric values without deleting existing keys at any depth."""
    merged = dict(existing)
    for key, value in updates.items():
        old_value = existing.get(key)
        if isinstance(old_value, dict) and isinstance(value, dict):
            merged[key] = _merge_metrics_preserving_keys(old_value, value)
        else:
            merged[key] = value
    return merged


def _bootstrap_confidence_intervals(
    frame: pd.DataFrame,
    *,
    model_score_column: str,
    baseline_score_column: str,
    model_probability_column: str,
    market_probability_column: str,
    repetitions: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict:
    """Race-cluster and calendar-day bootstrap paired differences."""
    frame = frame.copy()
    frame["race_date"] = pd.to_datetime(frame["race_date"], errors="coerce")
    race_diffs = []
    for _, group in frame.groupby("race_id", sort=False):
        actual = pd.to_numeric(group["finish"], errors="coerce").isin([1, 2, 3])
        model_scores = pd.to_numeric(
            group[model_score_column],
            errors="coerce",
        )
        baseline_scores = pd.to_numeric(
            group[baseline_score_column],
            errors="coerce",
        )
        if (
            len(group) < 3
            or not model_scores.notna().all()
            or not baseline_scores.notna().all()
        ):
            continue
        model_ndcg = float(
            ndcg_score(
                [actual.astype(int).to_numpy()],
                [model_scores.to_numpy()],
                k=3,
            )
        )
        baseline_ndcg = float(
            ndcg_score(
                [actual.astype(int).to_numpy()],
                [baseline_scores.to_numpy()],
                k=3,
            )
        )
        y = actual.astype(int).to_numpy()
        model_probability = pd.to_numeric(
            group[model_probability_column],
            errors="coerce",
        )
        market_probability = pd.to_numeric(
            group[market_probability_column],
            errors="coerce",
        )
        if (
            y.min() != y.max()
            and model_probability.notna().all()
            and market_probability.notna().all()
        ):
            model_loss = float(
                log_loss(y, model_probability, labels=[0, 1])
            )
            market_loss = float(
                log_loss(y, market_probability, labels=[0, 1])
            )
        else:
            model_loss = market_loss = float("nan")
        race_diffs.append(
            {
                "race_id": group["race_id"].iloc[0],
                "race_date": group["race_date"].iloc[0],
                "model_vs_popularity_ndcg": model_ndcg - baseline_ndcg,
                "model_vs_market_log_loss": model_loss - market_loss,
            }
        )

    race_frame = pd.DataFrame(race_diffs)
    if race_frame.empty:
        raise ValueError("信頼区間を計算できるレースペアがありません。")

    def bootstrap(unit_frame: pd.DataFrame) -> dict:
        rng = np.random.default_rng(seed)
        ndcg_deltas = []
        loss_deltas = []
        units = unit_frame.index.to_numpy()
        for _ in range(repetitions):
            sample = unit_frame.loc[
                rng.choice(units, size=len(units), replace=True)
            ]
            ndcg_deltas.append(
                float(sample["model_vs_popularity_ndcg"].mean())
            )
            valid_loss = sample["model_vs_market_log_loss"].dropna()
            if len(valid_loss):
                loss_deltas.append(float(valid_loss.mean()))
        return {
            "ndcg_at_3": {
                "estimate": float(
                    unit_frame["model_vs_popularity_ndcg"].mean()
                ),
                "ci95": [
                    float(np.quantile(ndcg_deltas, 0.025)),
                    float(np.quantile(ndcg_deltas, 0.975)),
                ],
            },
            "log_loss": {
                "estimate": (
                    float(
                        unit_frame["model_vs_market_log_loss"].mean()
                    )
                    if unit_frame["model_vs_market_log_loss"].notna().any()
                    else None
                ),
                "ci95": (
                    [
                        float(np.quantile(loss_deltas, 0.025)),
                        float(np.quantile(loss_deltas, 0.975)),
                    ]
                    if loss_deltas
                    else None
                ),
            },
            "repetitions": repetitions,
            "seed": seed,
        }

    race_units = race_frame.set_index("race_id")
    race_result = bootstrap(race_units)
    race_result["cluster_unit"] = "race"
    day_units = race_frame.dropna(subset=["race_date"]).copy()
    day_units["day"] = day_units["race_date"].dt.strftime("%Y-%m-%d")
    day_units = day_units.groupby("day", sort=False).agg(
        model_vs_popularity_ndcg=("model_vs_popularity_ndcg", "mean"),
        model_vs_market_log_loss=("model_vs_market_log_loss", "mean"),
    )
    day_result = bootstrap(day_units)
    day_result["cluster_unit"] = "calendar_day"
    return {
        "bootstrap": {
            "race": race_result,
            "calendar_day": day_result,
        },
        "multiple_comparison_correction": {
            "method": "Holm",
            "applied": False,
        },
    }


def _top_three_metrics(
    frame: pd.DataFrame,
    score_column: str,
) -> dict[str, float | int]:
    race_results = []
    excluded_races = 0
    for _, group in frame.groupby("race_id", sort=False):
        finish = pd.to_numeric(group["finish"], errors="coerce")
        placed = finish.isin([1, 2, 3])
        scores = pd.to_numeric(group[score_column], errors="coerce")
        if (
            group["horse_number"].isna().any()
            or not scores.notna().all()
            or not finish.eq(1).sum() == 1
            or not finish.eq(2).sum() == 1
            or not finish.eq(3).sum() == 1
            or int(placed.sum()) != 3
        ):
            excluded_races += 1
            continue

        ordered = group.sort_values(
            [score_column, "horse_number"],
            ascending=[False, True],
            kind="stable",
        )
        predicted = set(ordered.head(3)["horse_number"])
        actual = set(group.loc[placed, "horse_number"])
        hits = len(predicted & actual)
        race_results.append(
            {
                "hits": hits,
                "winner_hit": int(
                    group.loc[finish.eq(1), "horse_number"].iloc[0]
                    in predicted
                ),
                "exact_top3": int(predicted == actual),
                "ndcg_at_3": float(
                    ndcg_score(
                        [ordered["finish"].isin([1, 2, 3]).astype(int).to_numpy()],
                        [ordered[score_column].to_numpy()],
                        k=3,
                    )
                ),
            }
        )

    if not race_results:
        raise ValueError("上位3頭を評価できる有効なレースがありません。")

    results = pd.DataFrame(race_results)
    return {
        "races": int(len(results)),
        "excluded_races": excluded_races,
        "mean_correct_picks": float(results["hits"].mean()),
        "precision_at_3": float(results["hits"].sum() / (3 * len(results))),
        "recall_at_3": float(results["hits"].sum() / (3 * len(results))),
        "race_with_any_top3_hit_rate": float(results["hits"].gt(0).mean()),
        "winner_hit_rate": float(results["winner_hit"].mean()),
        "exact_top3_set_rate": float(results["exact_top3"].mean()),
        "ndcg_at_3": float(results["ndcg_at_3"].mean()),
    }


def _race_ranking_scores(
    frame: pd.DataFrame,
    probabilities,
) -> pd.DataFrame:
    scores = frame[["race_id", "horse_number", "finish"]].copy()
    scores["model_score"] = pd.Series(
        probabilities,
        index=frame.index,
    ).groupby(frame["race_id"]).rank(pct=True)
    scores["ranking_score"] = scores["model_score"]
    return scores


def evaluate_model(
    model,
    test_df,
    feature_columns,
    payouts: pd.DataFrame | None = None,
    *,
    score_values=None,
):
    """Report race-ranking quality, market baselines and payout returns."""
    if score_values is not None:
        scores = np.asarray(score_values, dtype=float).reshape(-1)
    elif hasattr(model, "predict_proba"):
        scores = model.predict_proba(test_df[feature_columns])[:, 1]
    else:
        scores = np.asarray(model.predict(test_df[feature_columns])).reshape(-1)
    if len(scores) != len(test_df) or not np.isfinite(scores).all():
        raise ValueError("評価用ランキングスコアに欠損または不正な値があります。")
    y_test = test_df["target_top3"].astype(int)

    metrics = {
        "model": "LightGBM LambdaRank",
        "objective": "race-grouped NDCG@3",
        "sklearn_version": sklearn.__version__,
        "test_horses": int(len(test_df)),
        "test_races": int(test_df["race_id"].nunique()),
        "test_start_date": str(test_df["race_date"].min().date()),
        "test_end_date": str(test_df["race_date"].max().date()),
        "features": feature_columns,
    }

    prediction_columns = [
        "race_id",
        "race_date",
        "venue",
        "race_name",
        "horse_number",
        "finish",
        "target_top3",
        "popularity",
        "odds",
    ]
    predictions_df = test_df[
        [column for column in prediction_columns if column in test_df.columns]
    ].copy()
    rank_scores = _race_ranking_scores(
        test_df,
        scores,
    )
    predictions_df["predicted_score"] = scores
    predictions_df["model_rank_score"] = rank_scores["model_score"].to_numpy()
    predictions_df["ranking_score"] = rank_scores["ranking_score"].to_numpy()
    ordered_predictions = predictions_df.sort_values(
        ["race_id", "ranking_score", "horse_number"],
        ascending=[True, False, True],
        kind="stable",
    )
    ordered_predictions["predicted_rank_in_race"] = (
        ordered_predictions.groupby("race_id").cumcount() + 1
    )
    predictions_df["predicted_rank_in_race"] = (
        ordered_predictions["predicted_rank_in_race"]
        .reindex(predictions_df.index)
        .astype(int)
    )
    predictions_df["predicted_top3"] = (
        predictions_df["predicted_rank_in_race"].le(3).astype(int)
    )
    metrics["race_level_top3"] = _top_three_metrics(
        predictions_df,
        "ranking_score",
    )
    metrics["target_top3_prevalence"] = float(y_test.mean())
    if "popularity" in test_df.columns:
        market = test_df.copy()
        market["popularity"] = pd.to_numeric(
            market["popularity"],
            errors="coerce",
        )
        complete_market_races = market.groupby(
            "race_id",
            sort=False,
        ).filter(
            lambda group: group["popularity"].notna().all()
            and group["popularity"].is_unique
        )
        if not complete_market_races.empty:
            market_race_ids = complete_market_races["race_id"].unique()
            complete_market_races["_market_score"] = (
                -complete_market_races["popularity"]
            )
            metrics["race_level_top3_on_market_coverage"] = (
                _top_three_metrics(
                    predictions_df[
                        predictions_df["race_id"].isin(market_race_ids)
                    ],
                    "ranking_score",
                )
            )
            popularity_metrics = _top_three_metrics(
                complete_market_races,
                "_market_score",
            )
            popularity_metrics["excluded_incomplete_market_races"] = int(
                test_df["race_id"].nunique()
                - complete_market_races["race_id"].nunique()
            )
            metrics["popularity_baseline"] = popularity_metrics
    if payouts is not None:
        metrics["payout_simulation"] = simulate_payout_returns(
            predictions_df,
            payouts,
        )

    return metrics, predictions_df


def _normalize_combination(value: str, *, ordered: bool) -> str | None:
    parts = str(value).strip().split("-")
    if not parts or any(not part.isdigit() for part in parts):
        return None
    parts = [str(int(part)) for part in parts]
    if not ordered:
        parts.sort(key=int)
    return "-".join(parts)


def simulate_payout_returns(
    predictions: pd.DataFrame,
    payouts: pd.DataFrame,
    stake_per_bet: int = 100,
) -> dict[str, dict[str, float | int | str]]:
    """Simulate one win, quinella and trio bet per complete test race."""
    bet_specs = {
        "単勝": ("単勝", 1, False),
        "馬連": ("馬連", 2, False),
        "3連複": ("3連複", 3, False),
    }
    prediction_race_count = predictions["race_id"].nunique()
    outcomes = _race_payout_outcomes(predictions, payouts)
    results = {}
    for label, (bet_type, _, _) in bet_specs.items():
        covered = [
            outcome[bet_type]
            for outcome in outcomes.values()
            if bet_type in outcome
        ]
        race_count = len(covered)
        returns = sum(covered)
        stake = race_count * stake_per_bet
        results[label] = {
            "races": race_count,
            "stake_yen": stake,
            "return_yen": returns,
            "net_yen": returns - stake,
            "return_rate": float(returns / stake) if stake else 0.0,
            "coverage": (
                float(race_count / prediction_race_count)
                if prediction_race_count
                else 0.0
            ),
            "status": "computed" if race_count else "no_payout_coverage",
        }
    return results


def _race_payout_outcomes(
    predictions: pd.DataFrame,
    payouts: pd.DataFrame,
) -> dict[object, dict[str, int]]:
    bet_specs = {
        "単勝": ("単勝", 1, False),
        "馬連": ("馬連", 2, False),
        "3連複": ("3連複", 3, False),
    }
    payout_lookup = {}
    covered_races_by_type = {}
    for payout in payouts.itertuples(index=False):
        bet_type = payout.bet_type
        matching_spec = next(
            (spec for spec in bet_specs.values() if spec[0] == bet_type),
            None,
        )
        if matching_spec is None:
            continue
        race_key = str(payout.race_id)
        covered_races_by_type.setdefault(bet_type, set()).add(race_key)
        _, _, ordered = matching_spec
        combination = _normalize_combination(
            payout.combination,
            ordered=ordered,
        )
        if combination is None:
            continue
        key = (race_key, bet_type, combination)
        amount = pd.to_numeric(payout.amount, errors="coerce")
        payout_lookup[key] = payout_lookup.get(key, 0) + (
            0 if pd.isna(amount) else int(amount)
        )

    outcomes = {}
    for race_id, group in predictions.groupby("race_id", sort=False):
        race_key = str(race_id)
        race_outcomes = {}
        for bet_type, (payout_type, selection_count, ordered) in bet_specs.items():
            if race_key not in covered_races_by_type.get(payout_type, set()):
                continue
            selected = (
                group.sort_values(
                    ["predicted_rank_in_race", "horse_number"],
                    kind="stable",
                )
                .head(selection_count)["horse_number"]
                .dropna()
                .astype(int)
                .tolist()
            )
            if len(selected) != selection_count:
                continue
            if not ordered:
                selected.sort()
            combination = "-".join(str(number) for number in selected)
            race_outcomes[bet_type] = payout_lookup.get(
                (race_key, payout_type, combination),
                0,
            )
        if race_outcomes:
            outcomes[race_id] = race_outcomes
    return outcomes


def _probability_prediction_rows(
    data: pd.DataFrame,
    model_probabilities: pd.Series,
    market_probabilities: pd.DataFrame,
    alpha: float,
) -> pd.DataFrame:
    columns = [
        column
        for column in (
            "race_id",
            "race_date",
            "venue",
            "race_name",
            "horse_number",
            "finish",
            "target_top3",
            "popularity",
            "odds",
        )
        if column in data.columns
    ]
    rows = data[columns].copy()
    rows["model_probability"] = model_probabilities.to_numpy()
    rows["market_win_probability"] = (
        market_probabilities["market_win_probability"].to_numpy()
    )
    rows["market_top3_probability"] = (
        market_probabilities["market_top3_probability"].to_numpy()
    )
    rows["blended_probability"] = np.nan
    covered = rows["market_top3_probability"].notna()
    if alpha == 1:
        rows["blended_probability"] = rows["model_probability"]
    else:
        rows.loc[covered, "blended_probability"] = (
            alpha * rows.loc[covered, "model_probability"]
            + (1 - alpha)
            * rows.loc[covered, "market_top3_probability"]
        )
    ranked = rows.sort_values(
        ["race_id", "blended_probability", "horse_number"],
        ascending=[True, False, True],
        kind="stable",
        na_position="last",
    )
    ranked["predicted_rank_in_race"] = (
        ranked.groupby("race_id").cumcount() + 1
    )
    rows["predicted_rank_in_race"] = (
        ranked["predicted_rank_in_race"].reindex(rows.index).astype(int)
    )
    return rows


def _filtered_purchase_races(
    predictions: pd.DataFrame,
    bet_type: str,
    threshold: float,
    *,
    race_values: pd.DataFrame | None = None,
) -> set:
    values = (
        race_values
        if race_values is not None
        else _filtered_race_values(predictions)
    )
    score_column = {
        "単勝": "single_win_value",
        "馬連": "quinella_probability_edge",
        "3連複": "trio_probability_edge",
    }[bet_type]
    return set(values.index[values[score_column].ge(threshold)])


def _filtered_race_values(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for race_id, group in predictions.groupby("race_id", sort=False):
        if (
            group["market_win_probability"].isna().any()
            or group["market_top3_probability"].isna().any()
            or group["blended_probability"].isna().any()
        ):
            continue
        ordered = group.sort_values(
            ["predicted_rank_in_race", "horse_number"],
            kind="stable",
        )
        values = {}
        top_one = ordered.iloc[0]
        market_win = float(top_one["market_win_probability"])
        values["single_win_value"] = (
            float(top_one["blended_probability"]) / market_win
            if market_win > 0
            else -np.inf
        )
        for label, selection_count in (("quinella", 2), ("trio", 3)):
            selected = ordered.head(selection_count)
            if len(selected) != selection_count:
                values[f"{label}_probability_edge"] = -np.inf
            else:
                values[f"{label}_probability_edge"] = float(
                    (
                        selected["blended_probability"]
                        - selected["market_top3_probability"]
                    ).mean()
                )
        rows.append({"race_id": race_id, **values})
    if not rows:
        return pd.DataFrame(
            columns=[
                "single_win_value",
                "quinella_probability_edge",
                "trio_probability_edge",
            ],
            index=pd.Index([], name="race_id"),
        )
    return pd.DataFrame(rows).set_index("race_id")


def _select_filtered_thresholds(
    validation_predictions: pd.DataFrame,
    validation_payouts: pd.DataFrame,
) -> dict[str, dict[str, object]]:
    threshold_grids = {
        "単勝": np.round(np.arange(0.75, 2.51, 0.05), 2),
        "馬連": np.round(np.arange(-0.10, 0.101, 0.01), 2),
        "3連複": np.round(np.arange(-0.10, 0.101, 0.01), 2),
    }
    race_values = _filtered_race_values(validation_predictions)
    validation_outcomes = _race_payout_outcomes(
        validation_predictions,
        validation_payouts,
    )
    available_races = len(race_values)
    minimum_purchases = min(
        available_races,
        max(30, int(np.ceil(available_races * 0.10))),
    )
    selected = {}
    for bet_type, thresholds in threshold_grids.items():
        candidates = []
        for threshold in thresholds:
            race_ids = _filtered_purchase_races(
                validation_predictions,
                bet_type,
                float(threshold),
                race_values=race_values,
            )
            if len(race_ids) < minimum_purchases:
                continue
            payout_values = [
                validation_outcomes[race_id][bet_type]
                for race_id in race_ids
                if race_id in validation_outcomes
                and bet_type in validation_outcomes[race_id]
            ]
            if not payout_values:
                continue
            return_rate = sum(payout_values) / (100 * len(payout_values))
            candidates.append(
                (
                    float(return_rate),
                    len(race_ids),
                    -float(threshold),
                    float(threshold),
                )
            )
        if candidates:
            _, purchase_count, _, threshold = max(candidates)
            status = "selected_on_validation_return_rate"
        else:
            threshold = float(threshold_grids[bet_type][0])
            purchase_count = len(
                _filtered_purchase_races(
                    validation_predictions,
                    bet_type,
                    threshold,
                    race_values=race_values,
                )
            )
            status = "no_threshold_met_minimum_purchase_and_payout_coverage"
        selected[bet_type] = {
            "threshold": threshold,
            "selected_on": "chronological_validation_return_rate",
            "validation_purchase_races": int(purchase_count),
            "minimum_validation_purchase_races": minimum_purchases,
            "validation_status": status,
        }
    return selected


def simulate_filtered_payout_returns(
    predictions: pd.DataFrame,
    payouts: pd.DataFrame,
    threshold_selection: dict[str, dict[str, object]],
    *,
    full_purchase_predictions: pd.DataFrame | None = None,
) -> dict[str, dict[str, object]]:
    all_race_returns = simulate_payout_returns(
        full_purchase_predictions
        if full_purchase_predictions is not None
        else predictions,
        payouts,
    )
    race_values = _filtered_race_values(predictions)
    results = {}
    for bet_type, selection in threshold_selection.items():
        threshold = float(selection["threshold"])
        race_ids = _filtered_purchase_races(
            predictions,
            bet_type,
            threshold,
            race_values=race_values,
        )
        filtered = predictions.loc[predictions["race_id"].isin(race_ids)]
        filtered_returns = simulate_payout_returns(filtered, payouts)[bet_type]
        results[bet_type] = {
            **selection,
            "test_purchase_races": int(len(race_ids)),
            "full_purchase_return_rate": all_race_returns[bet_type][
                "return_rate"
            ],
            "full_purchase_net_yen": all_race_returns[bet_type]["net_yen"],
            "filtered_return_rate": filtered_returns["return_rate"],
            "filtered_net_yen": filtered_returns["net_yen"],
            "payout_coverage_races": filtered_returns["races"],
            "filtered_status": filtered_returns["status"],
        }
    return results


def _distance_band(value) -> str:
    distance = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(distance):
        return "不明"
    if distance <= 1400:
        return "〜1400"
    if 1500 <= distance <= 1800:
        return "1500〜1800"
    if 1900 <= distance <= 2200:
        return "1900〜2200"
    if distance >= 2300:
        return "2300〜"
    return "境界外"


def _surface_condition(surface, turf_condition, dirt_condition) -> str:
    surface_value = str(surface or "")
    if "芝" in surface_value:
        surface_name = "芝"
        condition = turf_condition
    elif "ダ" in surface_value:
        surface_name = "ダート"
        condition = dirt_condition
    else:
        surface_name = "その他"
        condition = None
    condition_value = str(condition or "不明").strip()
    if condition_value not in {"良", "稍重", "重", "不良"}:
        condition_value = "不明"
    return f"{surface_name}_{condition_value}"


def _favorite_implied_odds_band(probability) -> str:
    value = pd.to_numeric(pd.Series([probability]), errors="coerce").iloc[0]
    if pd.isna(value) or value <= 0:
        return "不明"
    implied_odds = 1 / value
    if implied_odds <= 1.9:
        return "〜1.9"
    if implied_odds < 4:
        return "2.0〜3.9"
    return "4.0〜"


def segment_analysis(
    test_data: pd.DataFrame,
    predictions: pd.DataFrame,
    payouts: pd.DataFrame,
    market_probabilities: pd.DataFrame,
) -> dict[str, object]:
    """Compare model/popularity rankings and payout returns by race segment."""
    prediction_rows = predictions.copy()
    for column in (
        "distance_m",
        "surface",
        "turf_condition",
        "dirt_condition",
    ):
        prediction_rows[column] = test_data[column].to_numpy()
    prediction_rows["market_win_probability"] = (
        market_probabilities["market_win_probability"].to_numpy()
    )
    prediction_rows["market_top3_probability"] = (
        market_probabilities["market_top3_probability"].to_numpy()
    )

    race_metadata = prediction_rows.groupby(
        "race_id",
        sort=False,
        as_index=False,
    ).agg(
        venue=("venue", "first"),
        distance_m=("distance_m", "first"),
        surface=("surface", "first"),
        turf_condition=("turf_condition", "first"),
        dirt_condition=("dirt_condition", "first"),
        field_size=("horse_number", "size"),
        market_coverage=("market_top3_probability", "count"),
        popularity_coverage=("popularity", "count"),
    )
    favorite_probabilities = prediction_rows.loc[
        pd.to_numeric(prediction_rows["popularity"], errors="coerce").eq(1)
    ].groupby("race_id")["market_win_probability"].first()
    race_metadata["favorite_implied_odds_band"] = (
        race_metadata["race_id"]
        .map(favorite_probabilities)
        .map(_favorite_implied_odds_band)
    )
    race_metadata["distance_band"] = race_metadata["distance_m"].map(
        _distance_band
    )
    race_metadata["surface_condition"] = race_metadata.apply(
        lambda row: _surface_condition(
            row["surface"],
            row["turf_condition"],
            row["dirt_condition"],
        ),
        axis=1,
    )
    race_metadata["field_size_band"] = pd.cut(
        race_metadata["field_size"],
        bins=[0, 9, 13, np.inf],
        labels=["〜9", "10〜13", "14〜"],
    ).astype("string").fillna("不明")
    race_metadata["has_market_coverage"] = (
        race_metadata["market_coverage"].eq(race_metadata["field_size"])
    )
    race_metadata["has_popularity_coverage"] = (
        race_metadata["popularity_coverage"].eq(race_metadata["field_size"])
    )

    segment_columns = {
        "venue": "venue",
        "distance_band": "distance_band",
        "surface_condition": "surface_condition",
        "favorite_implied_odds_band": "favorite_implied_odds_band",
        "field_size_band": "field_size_band",
    }
    results = {}
    for segment_name, column in segment_columns.items():
        segment_results = {}
        for value, segment_races in race_metadata.groupby(
            column,
            sort=True,
            dropna=False,
            observed=True,
        ):
            race_ids = segment_races["race_id"]
            segment_predictions = prediction_rows.loc[
                prediction_rows["race_id"].isin(race_ids)
            ].copy()
            covered_race_ids = segment_races.loc[
                segment_races["has_market_coverage"],
                "race_id",
            ]
            covered_rows = segment_predictions.loc[
                segment_predictions["race_id"].isin(covered_race_ids)
            ].copy()
            popularity_race_ids = segment_races.loc[
                segment_races["has_popularity_coverage"],
                "race_id",
            ]
            popularity_rows = segment_predictions.loc[
                segment_predictions["race_id"].isin(popularity_race_ids)
            ].copy()
            if covered_rows.empty:
                model_metrics = None
            else:
                model_metrics = _top_three_metrics(
                    covered_rows,
                    "ranking_score",
                )
            if popularity_rows.empty:
                popularity_metrics = None
            else:
                popularity_rows["_popularity_score"] = -pd.to_numeric(
                    popularity_rows["popularity"],
                    errors="coerce",
                )
                popularity_metrics = _top_three_metrics(
                    popularity_rows,
                    "_popularity_score",
                )
            payout_metrics = simulate_payout_returns(
                segment_predictions,
                payouts,
            )
            races = int(segment_races["race_id"].nunique())
            segment_results[str(value)] = {
                "races": races,
                "compared_races": int(covered_race_ids.nunique()),
                "popularity_compared_races": int(
                    popularity_race_ids.nunique()
                ),
                "excluded_incomplete_popularity_races": (
                    races - int(popularity_race_ids.nunique())
                ),
                "excluded_incomplete_market_races": (
                    races - int(covered_race_ids.nunique())
                ),
                "reference_only": races < 30,
                "model_mean_correct_picks": (
                    model_metrics["mean_correct_picks"]
                    if model_metrics
                    else None
                ),
                "model_ndcg_at_3": (
                    model_metrics["ndcg_at_3"]
                    if model_metrics
                    else None
                ),
                "popularity_baseline_mean_correct_picks": (
                    popularity_metrics["mean_correct_picks"]
                    if popularity_metrics
                    else None
                ),
                "popularity_baseline_ndcg_at_3": (
                    popularity_metrics["ndcg_at_3"]
                    if popularity_metrics
                    else None
                ),
                "payout_simulation": payout_metrics,
            }
        results[segment_name] = segment_results
    results["comparison_race_scope"] = (
            "model uses complete-market-coverage races; popularity baseline uses "
            "complete-popularity races; payout simulation uses every segment "
            "race with payout coverage"
    )
    return results


def load_payouts_for_races(race_ids) -> pd.DataFrame:
    race_ids = [
        int(race_id)
        for race_id in pd.unique(race_ids)
        if pd.notna(race_id)
    ]
    if not race_ids:
        return pd.DataFrame(columns=["race_id", "bet_type", "combination", "amount"])
    placeholders = ", ".join("?" for _ in race_ids)
    with _connect_database() as conn:
        return read_sql_query(
            f"""
            SELECT race_id, bet_type, combination, amount
            FROM payouts
            WHERE race_id IN ({placeholders})
            """,
            conn,
            params=race_ids,
        )


def walk_forward_evaluate(
    data: pd.DataFrame,
    categorical_features: list[str],
    numeric_features: list[str],
    folds: int = WALK_FORWARD_FOLDS,
    test_features_to_null: tuple[str, ...] = (),
) -> list[dict]:
    """Evaluate held-out years and calibrated log loss without temporal leakage."""
    years = sorted(data["race_date"].dt.year.dropna().unique())
    test_years = years[-folds:]
    feature_columns = categorical_features + numeric_features
    results = []
    for year in test_years:
        test = data.loc[data["race_date"].dt.year.eq(year)].copy()
        if test.empty:
            continue
        start = pd.Timestamp(year=year, month=1, day=1)
        train = data.loc[
            data["race_date"].lt(start)
            & data["race_date"].ge(
                start - pd.DateOffset(years=TRAINING_WINDOW_YEARS)
            )
        ].copy()
        if train.empty or train["target_top3"].nunique() < 2:
            continue
        model = build_model(categorical_features, numeric_features)
        _fit_ranker(model, train, feature_columns)
        ranking_test, _ = _mask_feature_values(
            test,
            feature_columns,
            test_features_to_null,
        )
        metrics, _ = evaluate_model(model, ranking_test, feature_columns)
        result = {
            "train_until": str(train["race_date"].max().date()),
            "test_year": int(year),
            **metrics["race_level_top3"],
        }

        training_dates = np.sort(
            train["race_date"].dt.normalize().dropna().unique()
        )
        if len(training_dates) < 2:
            result["log_loss"] = None
            result["log_loss_status"] = "insufficient_training_dates"
            results.append(result)
            continue

        calibration_start_index = max(
            1,
            int(len(training_dates) * 0.8),
        )
        if calibration_start_index >= len(training_dates):
            result["log_loss"] = None
            result["log_loss_status"] = "no_temporal_calibration_holdout"
            results.append(result)
            continue
        calibration_start = pd.Timestamp(
            training_dates[calibration_start_index]
        )
        calibration_train = train.loc[
            train["race_date"].dt.normalize().lt(calibration_start)
        ].copy()
        calibration = train.loc[
            train["race_date"].dt.normalize().ge(calibration_start)
        ].copy()
        if (
            calibration_train["target_top3"].nunique() < 2
            or calibration["target_top3"].nunique() < 2
        ):
            result["log_loss"] = None
            result["log_loss_status"] = "calibration_holdout_missing_class"
            results.append(result)
            continue

        calibration_model = build_model(
            categorical_features,
            numeric_features,
        )
        _fit_ranker(calibration_model, calibration_train, feature_columns)
        calibration_features, _ = _mask_feature_values(
            calibration,
            feature_columns,
            test_features_to_null,
        )
        calibration_scores = calibration_model.predict(
            calibration_features[feature_columns]
        )
        calibrator = _fit_score_calibrator(
            calibration["target_top3"],
            calibration_scores,
        )
        calibration_test, available_masked_features = (
            _mask_feature_values(
                test,
                feature_columns,
                test_features_to_null,
            )
        )
        test_scores = calibration_model.predict(
            calibration_test[feature_columns]
        )
        test_probabilities = calibrator.predict_proba(
            np.asarray(test_scores).reshape(-1, 1)
        )[:, 1]
        result["log_loss"] = float(
            log_loss(
                test["target_top3"],
                test_probabilities,
                labels=[0, 1],
            )
        )
        result["log_loss_status"] = "computed"
        result["log_loss_calibration"] = {
            "method": "Platt scaling on chronological holdout scores",
            "train_end": str(calibration_train["race_date"].max().date()),
            "calibration_start": str(
                calibration["race_date"].min().date()
            ),
            "calibration_end": str(calibration["race_date"].max().date()),
            "test_features_masked": available_masked_features,
        }
        results.append(result)
    return results


def _mask_feature_values(
    frame: pd.DataFrame,
    feature_columns: list[str],
    features_to_null: tuple[str, ...],
) -> tuple[pd.DataFrame, list[str]]:
    masked = frame.copy()
    available = [
        column
        for column in features_to_null
        if column in feature_columns
    ]
    for column in available:
        if pd.api.types.is_numeric_dtype(masked[column]):
            masked[column] = masked[column].astype(float)
        else:
            masked[column] = masked[column].astype(object)
        masked[column] = np.nan
    return masked, available


def _compare_walk_forward_results(
    baseline: list[dict],
    candidate: list[dict],
) -> dict:
    baseline_by_year = {
        row["test_year"]: row
        for row in baseline
        if "test_year" in row
    }
    candidate_by_year = {
        row["test_year"]: row
        for row in candidate
        if "test_year" in row
    }
    years = sorted(set(baseline_by_year) & set(candidate_by_year))
    comparisons = []
    for year in years:
        baseline_row = baseline_by_year[year]
        candidate_row = candidate_by_year[year]
        baseline_loss = baseline_row.get("log_loss")
        candidate_loss = candidate_row.get("log_loss")
        baseline_ndcg = baseline_row.get("ndcg_at_3")
        candidate_ndcg = candidate_row.get("ndcg_at_3")
        comparisons.append(
            {
                "test_year": int(year),
                "baseline_log_loss": baseline_loss,
                "candidate_log_loss": candidate_loss,
                "log_loss_delta": (
                    candidate_loss - baseline_loss
                    if baseline_loss is not None
                    and candidate_loss is not None
                    else None
                ),
                "baseline_ndcg_at_3": baseline_ndcg,
                "candidate_ndcg_at_3": candidate_ndcg,
                "ndcg_at_3_delta": (
                    candidate_ndcg - baseline_ndcg
                    if baseline_ndcg is not None
                    and candidate_ndcg is not None
                    else None
                ),
            }
        )

    metrics_complete = bool(comparisons) and all(
        row["baseline_log_loss"] is not None
        and row["candidate_log_loss"] is not None
        and row["baseline_ndcg_at_3"] is not None
        and row["candidate_ndcg_at_3"] is not None
        for row in comparisons
    )
    same_folds = set(baseline_by_year) == set(candidate_by_year)
    non_worse = (
        metrics_complete
        and same_folds
        and len(comparisons) >= 2
        and all(
            row["log_loss_delta"] <= 0
            and row["ndcg_at_3_delta"] >= 0
            for row in comparisons
        )
    )
    improved = metrics_complete and any(
        row["log_loss_delta"] < 0
        or row["ndcg_at_3_delta"] > 0
        for row in comparisons
    )
    return {
        "comparison_by_year": comparisons,
        "same_folds": same_folds,
        "metrics_complete": metrics_complete,
        "not_worse_on_all_folds": bool(non_worse),
        "improved_on_at_least_one_fold": bool(improved),
        "adopt_candidate": bool(non_worse and improved),
    }


def _select_current_race_body_weight_features(
    comparison: dict,
) -> tuple[bool, str]:
    log_loss_deltas = [
        row["log_loss_delta"]
        for row in comparison["comparison_by_year"]
    ]
    enough_comparable_folds = (
        comparison["metrics_complete"]
        and comparison["same_folds"]
        and len(log_loss_deltas) >= 2
    )
    if not enough_comparable_folds:
        return (
            False,
            "kept_existing_configuration_insufficient_comparison",
        )
    if all(delta <= 0 for delta in log_loss_deltas) and any(
        delta < 0 for delta in log_loss_deltas
    ):
        return (
            True,
            "excluded_current_race_body_weight_features_lower_log_loss",
        )
    return (
        False,
        "kept_current_race_body_weight_features_log_loss_priority",
    )


def _body_weight_feature_experiments(
    data: pd.DataFrame,
    categorical_features: list[str],
    numeric_features: list[str],
) -> dict:
    baseline_numeric = [
        column
        for column in numeric_features
        if column not in BODY_WEIGHT_HISTORY_FEATURE_COLUMNS
    ]
    history_features_available = all(
        column in data.columns and column in numeric_features
        for column in BODY_WEIGHT_HISTORY_FEATURE_COLUMNS
    )
    if history_features_available:
        history_numeric = [
            *baseline_numeric,
            *BODY_WEIGHT_HISTORY_FEATURE_COLUMNS,
        ]
        without_history = walk_forward_evaluate(
            data,
            categorical_features,
            baseline_numeric,
        )
        with_history = walk_forward_evaluate(
            data,
            categorical_features,
            history_numeric,
        )
        history_comparison = _compare_walk_forward_results(
            without_history,
            with_history,
        )
        history_adopted = history_comparison["adopt_candidate"]
        history_status = "evaluated"
    else:
        history_numeric = baseline_numeric
        without_history = []
        with_history = []
        history_comparison = {
            "status": "required_features_unavailable",
            "missing_features": [
                column
                for column in BODY_WEIGHT_HISTORY_FEATURE_COLUMNS
                if column not in data.columns or column not in numeric_features
            ],
        }
        history_adopted = False
        history_status = "required_features_unavailable"

    selected_numeric = (
        history_numeric if history_adopted else baseline_numeric
    )
    normal_walk_forward = (
        with_history if history_adopted else without_history
    )
    serve_with_current = walk_forward_evaluate(
        data,
        categorical_features,
        selected_numeric,
        test_features_to_null=tuple(
            CURRENT_RACE_BODY_WEIGHT_FEATURE_COLUMNS
        ),
    )
    without_current_numeric = [
        column
        for column in selected_numeric
        if column not in CURRENT_RACE_BODY_WEIGHT_FEATURE_COLUMNS
    ]
    serve_without_current = walk_forward_evaluate(
        data,
        categorical_features,
        without_current_numeric,
        test_features_to_null=tuple(
            CURRENT_RACE_BODY_WEIGHT_FEATURE_COLUMNS
        ),
    )
    current_comparison = _compare_walk_forward_results(
        serve_with_current,
        serve_without_current,
    )
    normal_with_current = normal_walk_forward
    exclude_current_features, current_selection_status = (
        _select_current_race_body_weight_features(current_comparison)
    )
    current_comparison.pop("adopt_candidate", None)
    current_comparison["excluded_by_log_loss_priority"] = (
        exclude_current_features
    )
    if exclude_current_features:
        selected_numeric = without_current_numeric
        selected_walk_forward = walk_forward_evaluate(
            data,
            categorical_features,
            selected_numeric,
        )
    else:
        selected_walk_forward = normal_walk_forward

    return {
        "selected_numeric_features": selected_numeric,
        "walk_forward": selected_walk_forward,
        "body_weight_history": {
            "status": history_status,
            "features": BODY_WEIGHT_HISTORY_FEATURE_COLUMNS,
            "adoption_rule": (
                "adopt only when log loss and NDCG@3 are non-worse on every "
                "shared fold and at least one improves across at least two "
                "folds"
            ),
            "without_block": without_history,
            "with_block": with_history,
            "comparison": history_comparison,
            "adopted": history_adopted,
        },
        "current_race_ablation": {
            "features": [
                column
                for column in CURRENT_RACE_BODY_WEIGHT_FEATURE_COLUMNS
                if column in numeric_features
            ],
            "adoption_rule": (
                "log loss is primary: exclude only when log loss is "
                "non-worse on every shared fold and improves on at least "
                "one across at least two folds; otherwise retain existing "
                "features; NDCG@3 remains reported"
            ),
            "normal_actual_values": normal_with_current,
            "serve_missing_with_features": serve_with_current,
            "serve_missing_without_features": serve_without_current,
            "comparison_excluded_vs_included": current_comparison,
            "selected_configuration": current_selection_status,
        },
    }


def main():
    metrics_path = OUTPUT_DIR / "metrics.json"
    existing_metrics = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else {}
    )
    if not isinstance(existing_metrics, dict):
        raise ValueError(
            "既存metrics.jsonのトップレベルはJSON objectである必要があります。"
        )

    print("===== データ読み込み =====")
    df, feature_columns, categorical_features, numeric_features = load_data()
    latest_date = df["race_date"].max().normalize()
    training_start = latest_date - pd.DateOffset(
        years=TRAINING_WINDOW_YEARS
    )
    df = df.loc[df["race_date"].ge(training_start)].copy()
    body_weight_experiments = _body_weight_feature_experiments(
        df,
        categorical_features,
        numeric_features,
    )
    numeric_features = body_weight_experiments["selected_numeric_features"]
    feature_columns = categorical_features + numeric_features
    (
        train_df,
        validation_df,
        test_df,
        validation_start,
        test_start,
    ) = chronological_split(df)

    print(f"全データ: {len(df):,}頭 / {df['race_id'].nunique():,}レース")
    print(
        f"学習: {len(train_df):,}頭 / "
        f"{train_df['race_id'].nunique():,}レース"
    )
    print(
        f"検証: {len(validation_df):,}頭 / "
        f"{validation_df['race_id'].nunique():,}レース"
    )
    print(
        f"テスト: {len(test_df):,}頭 / "
        f"{test_df['race_id'].nunique():,}レース"
    )
    print(f"検証開始日: {validation_start.date()}")
    print(f"テスト開始日: {test_start.date()}")
    print(
        "馬体重履歴ブロック採否: "
        f"{body_weight_experiments['body_weight_history']['adopted']}"
    )
    print(
        "当該レース馬体重特徴量: "
        f"{body_weight_experiments['current_race_ablation']['selected_configuration']}"
    )
    print(f"特徴量: {feature_columns}")
    print(
        "予測時点: 馬体重・市場人気が確定したレース発走前。"
        "着順や走破内容などの事後情報は特徴量から除外。"
    )

    model = build_model(categorical_features, numeric_features)
    _fit_ranker(model, train_df, feature_columns)
    market_feature_names = {"popularity", "odds"}
    marketless_categorical = [
        name for name in categorical_features
        if name not in market_feature_names
    ]
    marketless_numeric = [
        name for name in numeric_features
        if name not in market_feature_names
        and not name.startswith(("popularity_", "odds_"))
    ]
    marketless_features = marketless_categorical + marketless_numeric
    marketless_model = build_model(
        marketless_categorical,
        marketless_numeric,
    )
    _fit_ranker(marketless_model, train_df, marketless_features)

    market_probability_model = PopularityMarketProbabilityModel.fit(
        train_df
    )
    validation_metrics, _ = evaluate_model(
        model,
        validation_df,
        feature_columns,
    )
    market_calibrator = _fit_score_calibrator(
        validation_df["target_top3"],
        model.predict(validation_df[feature_columns]),
    )
    marketless_calibrator = _fit_score_calibrator(
        validation_df["target_top3"],
        marketless_model.predict(
            validation_df[marketless_features]
        ),
    )
    calibrated_market_model = SigmoidCalibratedModel(
        model,
        market_calibrator,
        input_is_probability=False,
    )
    calibrated_marketless_model = SigmoidCalibratedModel(
        marketless_model,
        marketless_calibrator,
        input_is_probability=False,
    )
    validation_popularity_probabilities = (
        market_probability_model.predict_probabilities(validation_df)
    )
    validation_market_probabilities = _hybrid_market_probabilities(
        validation_df,
        validation_popularity_probabilities,
    )
    validation_market_mask = validation_market_probabilities[
        "market_top3_probability"
    ].notna()
    validation_model_probabilities = pd.Series(
        calibrated_market_model.predict_proba(
            validation_df[feature_columns]
        )[:, 1],
        index=validation_df.index,
    )
    validation_marketless_probabilities = pd.Series(
        calibrated_marketless_model.predict_proba(
            validation_df[marketless_features]
        )[:, 1],
        index=validation_df.index,
    )
    if validation_market_mask.any():
        blend_alpha, validation_blend_log_loss = _choose_blend_alpha(
            validation_df.loc[validation_market_mask, "target_top3"],
            validation_model_probabilities.loc[validation_market_mask],
            validation_market_probabilities.loc[
                validation_market_mask,
                "market_top3_probability",
            ],
        )
        validation_market_probability_metrics = {
            "market_model": _binary_probability_metrics(
                validation_df.loc[validation_market_mask, "target_top3"],
                validation_model_probabilities.loc[validation_market_mask],
            ),
            "market_only": _binary_probability_metrics(
                validation_df.loc[validation_market_mask, "target_top3"],
                validation_market_probabilities.loc[
                    validation_market_mask,
                    "market_top3_probability",
                ],
            ),
            "market_blend": {
                **_binary_probability_metrics(
                    validation_df.loc[
                        validation_market_mask,
                        "target_top3",
                    ],
                    blend_alpha
                    * validation_model_probabilities.loc[
                        validation_market_mask
                    ]
                    + (1 - blend_alpha)
                    * validation_market_probabilities.loc[
                        validation_market_mask,
                        "market_top3_probability",
                    ],
                ),
                "alpha": blend_alpha,
            },
        }
    else:
        blend_alpha = 1.0
        validation_blend_log_loss = None
        validation_market_probability_metrics = {
            "status": "no_complete_popularity_coverage",
        }

    test_payouts = load_payouts_for_races(test_df["race_id"])
    metrics, predictions_df = evaluate_model(
        model,
        test_df,
        feature_columns,
        test_payouts,
    )
    marketless_metrics, marketless_predictions_df = evaluate_model(
        marketless_model,
        test_df,
        marketless_features,
        test_payouts,
    )
    test_popularity_probabilities = (
        market_probability_model.predict_probabilities(test_df)
    )
    test_market_probabilities = _hybrid_market_probabilities(
        test_df,
        test_popularity_probabilities,
    )
    test_market_mask = test_market_probabilities[
        "market_top3_probability"
    ].notna()
    test_model_probabilities = pd.Series(
        calibrated_market_model.predict_proba(
            test_df[feature_columns]
        )[:, 1],
        index=test_df.index,
    )
    test_marketless_probabilities = pd.Series(
        calibrated_marketless_model.predict_proba(
            test_df[marketless_features]
        )[:, 1],
        index=test_df.index,
    )
    test_blended_probabilities = pd.Series(
        np.nan,
        index=test_df.index,
        name="blended_probability",
    )
    if blend_alpha == 1:
        test_blended_probabilities.loc[:] = test_model_probabilities
    else:
        test_blended_probabilities.loc[test_market_mask] = (
            blend_alpha * test_model_probabilities.loc[test_market_mask]
            + (1 - blend_alpha)
            * test_market_probabilities.loc[
                test_market_mask,
                "market_top3_probability",
            ]
        )
    test_labels = test_df["target_top3"]
    test_probability_metrics = {
        "races_total": int(test_df["race_id"].nunique()),
        "market_coverage_races": int(
            test_df.loc[test_market_mask, "race_id"].nunique()
        ),
        "excluded_races": int(
            test_df["race_id"].nunique()
            - test_df.loc[test_market_mask, "race_id"].nunique()
        ),
        "horses_total": int(len(test_df)),
        "market_coverage_horses": int(test_market_mask.sum()),
        "excluded_horses": int((~test_market_mask).sum()),
        "marketless_model_no_market": {
            **_binary_probability_metrics(
                test_labels,
                test_marketless_probabilities,
            ),
            "alpha": 1.0,
        },
    }
    if test_market_mask.any():
        market_coverage_labels = test_labels.loc[test_market_mask]
        test_probability_metrics.update(
            {
                "market_model": _binary_probability_metrics(
                    market_coverage_labels,
                    test_model_probabilities.loc[test_market_mask],
                ),
                "market_only": _binary_probability_metrics(
                    market_coverage_labels,
                    test_market_probabilities.loc[
                        test_market_mask,
                        "market_top3_probability",
                    ],
                ),
                "market_blend": {
                    **_binary_probability_metrics(
                        market_coverage_labels,
                        test_blended_probabilities.loc[test_market_mask],
                    ),
                    "alpha": blend_alpha,
                },
                "marketless_model_on_market_coverage": (
                    _binary_probability_metrics(
                        market_coverage_labels,
                        test_marketless_probabilities.loc[
                            test_market_mask
                        ],
                    )
                ),
            }
        )
        confidence_frame = test_df[
            ["race_id", "race_date", "horse_number", "finish", "popularity"]
        ].copy()
        confidence_frame["model_score"] = test_model_probabilities.to_numpy()
        confidence_frame["baseline_score"] = -pd.to_numeric(
            confidence_frame["popularity"],
            errors="coerce",
        )
        confidence_frame["model_probability"] = (
            test_model_probabilities.to_numpy()
        )
        confidence_frame["market_probability"] = (
            test_market_probabilities[
                "market_top3_probability"
            ].to_numpy()
        )
        test_probability_metrics["confidence_intervals"] = (
            _bootstrap_confidence_intervals(
                confidence_frame,
                model_score_column="model_score",
                baseline_score_column="baseline_score",
                model_probability_column="model_probability",
                market_probability_column="market_probability",
            )
        )
        blend_metrics, blend_predictions_df = evaluate_model(
            model,
            test_df.loc[test_market_mask],
            feature_columns,
            test_payouts,
            score_values=test_blended_probabilities.loc[
                test_market_mask
            ].to_numpy(),
        )
    else:
        test_probability_metrics["status"] = (
            "no_complete_popularity_coverage"
        )
        blend_metrics = None
        blend_predictions_df = pd.DataFrame()
    predictions_df["calibrated_probability"] = (
        test_model_probabilities.to_numpy()
    )
    predictions_df["market_win_probability"] = (
        test_market_probabilities["market_win_probability"].to_numpy()
    )
    predictions_df["market_probability"] = (
        test_market_probabilities["market_top3_probability"].to_numpy()
    )
    predictions_df["blended_probability"] = (
        test_blended_probabilities.to_numpy()
    )
    predictions_df["marketless_probability"] = (
        test_marketless_probabilities.to_numpy()
    )
    validation_probability_predictions = _probability_prediction_rows(
        validation_df,
        validation_model_probabilities,
        validation_market_probabilities,
        blend_alpha,
    )
    validation_payouts = load_payouts_for_races(validation_df["race_id"])
    filtered_thresholds = _select_filtered_thresholds(
        validation_probability_predictions,
        validation_payouts,
    )
    test_probability_predictions = _probability_prediction_rows(
        test_df,
        test_model_probabilities,
        test_market_probabilities,
        blend_alpha,
    )
    filtered_payout_metrics = simulate_filtered_payout_returns(
        test_probability_predictions,
        test_payouts,
        filtered_thresholds,
        full_purchase_predictions=predictions_df,
    )
    validation_variant_predictions = {
        "market_model": _probability_prediction_rows(
            validation_df,
            validation_model_probabilities,
            validation_market_probabilities,
            1.0,
        ),
        "marketless_model": _probability_prediction_rows(
            validation_df,
            validation_marketless_probabilities,
            validation_market_probabilities,
            1.0,
        ),
        "market_blend": validation_probability_predictions,
    }
    test_variant_predictions = {
        "market_model": _probability_prediction_rows(
            test_df,
            test_model_probabilities,
            test_market_probabilities,
            1.0,
        ),
        "marketless_model": _probability_prediction_rows(
            test_df,
            test_marketless_probabilities,
            test_market_probabilities,
            1.0,
        ),
        "market_blend": test_probability_predictions,
    }
    variant_thresholds = {
        name: (
            filtered_thresholds
            if name == "market_blend"
            else _select_filtered_thresholds(
                validation_predictions,
                validation_payouts,
            )
        )
        for name, validation_predictions in validation_variant_predictions.items()
    }
    variant_filtered_payout_metrics = {
        name: simulate_filtered_payout_returns(
            variant_predictions,
            test_payouts,
            variant_thresholds[name],
            full_purchase_predictions=variant_predictions.loc[
                test_market_mask
            ],
        )
        for name, variant_predictions in test_variant_predictions.items()
    }
    has_market_coverage = bool(test_market_mask.any())
    comparison_mask = (
        test_market_mask
        if has_market_coverage
        else pd.Series(True, index=test_df.index)
    )
    candidate_prediction_frames = {
        "marketless_model": marketless_predictions_df.loc[
            comparison_mask
        ].copy(),
    }
    candidate_probability_metrics = {
        "marketless_model": (
            test_probability_metrics["marketless_model_on_market_coverage"]
            if has_market_coverage
            else test_probability_metrics["marketless_model_no_market"]
        ),
    }
    if has_market_coverage:
        candidate_prediction_frames.update(
            {
                "market_model": predictions_df.loc[
                    comparison_mask
                ].copy(),
                "market_blend": blend_predictions_df.copy(),
            }
        )
        candidate_probability_metrics.update(
            {
                "market_model": test_probability_metrics["market_model"],
                "market_blend": test_probability_metrics["market_blend"],
            }
        )
    production_candidates = {}
    for candidate_name, candidate_predictions in (
        candidate_prediction_frames.items()
    ):
        production_candidates[candidate_name] = {
            "ranking": _top_three_metrics(
                candidate_predictions,
                "ranking_score",
            ),
            "probability_metrics": candidate_probability_metrics[
                candidate_name
            ],
            "full_purchase_return": simulate_payout_returns(
                candidate_predictions,
                test_payouts,
            ),
            "filtered_thresholds_from_validation": variant_thresholds.get(
                candidate_name,
                {},
            ),
            "filtered_payout_test": variant_filtered_payout_metrics.get(
                candidate_name,
                {},
            ),
        }
    popularity_baseline = (
        metrics.get("popularity_baseline")
        if has_market_coverage
        else None
    )
    selection_order = [
        candidate_name
        for candidate_name in (
            "market_blend",
            "market_model",
            "marketless_model",
        )
        if candidate_name in production_candidates
    ]
    validation_selection_metrics = {
        candidate_name: {
            "probability": (
                validation_market_probability_metrics[
                    "market_blend"
                    if candidate_name == "market_blend"
                    else candidate_name
                ]
                if candidate_name in (
                    "market_blend",
                    "market_model",
                )
                else {
                    "log_loss": float(
                        log_loss(
                            validation_df["target_top3"],
                            validation_marketless_probabilities,
                            labels=[0, 1],
                        )
                    )
                }
            )
        }
        for candidate_name in selection_order
    }
    selected_production_model = min(
        selection_order,
        key=lambda candidate_name: (
            validation_selection_metrics[candidate_name]["probability"][
                "log_loss"
            ],
        ),
    )
    selected_candidate_metrics = production_candidates[
        selected_production_model
    ]
    selected_blend_alpha = (
        blend_alpha
        if selected_production_model == "market_blend"
        else 1.0
    )
    selection_scope = (
        "complete-popularity test races; all candidates use the same races"
        if has_market_coverage
        else "all test races; popularity market unavailable"
    )
    selected_ranking_metrics = selected_candidate_metrics["ranking"]
    selected_probability_metrics = selected_candidate_metrics[
        "probability_metrics"
    ]
    popularity_baseline_deltas = (
        {
            "mean_correct_picks": (
                selected_ranking_metrics["mean_correct_picks"]
                - popularity_baseline["mean_correct_picks"]
            ),
            "ndcg_at_3": (
                selected_ranking_metrics["ndcg_at_3"]
                - popularity_baseline["ndcg_at_3"]
            ),
        }
        if popularity_baseline is not None
        else None
    )
    metrics["production_model_selection"] = {
        "selected_model": selected_production_model,
        "selected_artifact": "data/model/top3_model.joblib",
        "selected_blend_alpha": selected_blend_alpha,
        "selection_reason": (
            f"{selected_production_model} had the lowest chronological "
            f"validation log loss; test NDCG@3 "
            f"{selected_ranking_metrics['ndcg_at_3']:.6f} and log loss "
            f"{selected_probability_metrics['log_loss']:.6f} are report-only; "
            f"popularity-baseline deltas are "
            f"{popularity_baseline_deltas}; candidate return comparisons "
            "are recorded below."
        ),
        "selection_method": (
            "minimum chronological validation log loss; test metrics are "
            "report-only; payout returns are not optimized"
        ),
        "comparison_race_scope": selection_scope,
        "comparison_races": int(
            test_df.loc[comparison_mask, "race_id"].nunique()
        ),
        "excluded_test_races": int(
            test_df["race_id"].nunique()
            - test_df.loc[comparison_mask, "race_id"].nunique()
        ),
        "popularity_baseline": popularity_baseline,
        "selected_ranking_vs_popularity_baseline": (
            popularity_baseline_deltas
        ),
        "selected_ranking": selected_ranking_metrics,
        "selected_probability_metrics": selected_probability_metrics,
        "selected_full_purchase_return": (
            selected_candidate_metrics["full_purchase_return"]
        ),
        "selected_filtered_payout_test": (
            selected_candidate_metrics["filtered_payout_test"]
        ),
        "candidates": production_candidates,
    }
    if selected_production_model == "marketless_model":
        production_test_probabilities = test_marketless_probabilities.copy()
        production_test_calibrated_probabilities = (
            test_marketless_probabilities
        )
    else:
        production_test_probabilities = test_model_probabilities.copy()
        production_test_calibrated_probabilities = test_model_probabilities
        if selected_production_model == "market_blend":
            production_test_probabilities.loc[test_market_mask] = (
                test_blended_probabilities.loc[test_market_mask]
            )
    production_test_metrics, production_predictions_df = evaluate_model(
        None,
        test_df,
        [],
        test_payouts,
        score_values=production_test_probabilities.to_numpy(),
    )
    production_predictions_df["production_model_name"] = (
        selected_production_model
    )
    production_predictions_df["production_probability"] = (
        production_test_probabilities.to_numpy()
    )
    production_predictions_df["calibrated_probability"] = (
        production_test_calibrated_probabilities.to_numpy()
    )
    production_predictions_df["market_win_probability"] = (
        test_market_probabilities["market_win_probability"].to_numpy()
    )
    production_predictions_df["market_probability"] = (
        test_market_probabilities["market_top3_probability"].to_numpy()
    )
    production_predictions_df["blended_probability"] = (
        test_blended_probabilities.to_numpy()
    )
    production_predictions_df["marketless_probability"] = (
        test_marketless_probabilities.to_numpy()
    )
    metrics["production_model_selection"]["selected_full_test_evaluation"] = {
        "ranking": production_test_metrics["race_level_top3"],
        "full_purchase_return": production_test_metrics.get(
            "payout_simulation",
            {},
        ),
    }
    metrics["probability_metrics"] = {
        "calibration": {
            "method": "Platt scaling on raw LambdaRank scores",
            "trained_on": "chronological validation predictions only",
        },
        "market_probability": {
            "source": "odds_if_complete_else_popularity_implied",
            "method": (
                "training-only logistic regression on popularity "
                "percentile and log field size; normalized P(win), then "
                "exact Plackett-Luce top-three inclusion probabilities"
            ),
            "coverage_scope": (
                "valid finished races within the configured training window"
            ),
            "training_period": {
                "start": str(train_df["race_date"].min().date()),
                "end": str(train_df["race_date"].max().date()),
            },
            "coverage_by_year": market_coverage_by_year(df),
        },
        "body_weight_coverage_by_year": body_weight_coverage_by_year(df),
        "blend_alpha_selected_on_validation": blend_alpha,
        "validation": {
            "races_total": int(validation_df["race_id"].nunique()),
            "races": int(
                validation_df.loc[
                    validation_market_mask,
                    "race_id",
                ].nunique()
            ),
            "excluded_races": int(
                validation_df["race_id"].nunique()
                - validation_df.loc[
                    validation_market_mask,
                    "race_id",
                ].nunique()
            ),
            **validation_market_probability_metrics,
            "blended_log_loss": validation_blend_log_loss,
        },
        "test": test_probability_metrics,
    }
    metrics["market_probability"] = metrics["probability_metrics"][
        "market_probability"
    ]
    metrics["market_blend_ranking"] = (
        {
            "race_level_top3": blend_metrics["race_level_top3"],
            "popularity_baseline": blend_metrics.get("popularity_baseline"),
        }
        if blend_metrics is not None
        else {"status": "no_complete_popularity_coverage"}
    )
    metrics["segment_analysis"] = segment_analysis(
        test_df,
        predictions_df,
        test_payouts,
        test_market_probabilities,
    )
    metrics["payout_simulation_filtered"] = {
        "threshold_selection_source": (
            "chronological_validation_return_rate"
        ),
        "threshold_selection_constraints": (
            "minimum max(30, 10% of market-covered validation races) "
            "and available payout coverage"
        ),
        "single_win_approximation": (
            "blended P(top3) multiplied by implied odds 1/P_market(win); "
            "this is a proxy, not a calibrated win expected value"
        ),
        "quinella_trio_approximation": (
            "mean blended P(top3) minus popularity-market P(top3) over "
            "the model's top two or three runners"
        ),
        "validation": filtered_thresholds,
        "test": filtered_payout_metrics,
    }
    walk_forward = body_weight_experiments["walk_forward"]
    baseline_walk_forward = existing_metrics.get(
        "walk_forward_without_pace"
    )
    if not isinstance(baseline_walk_forward, list):
        baseline_walk_forward = existing_metrics.get("walk_forward")
    if not isinstance(baseline_walk_forward, list):
        baseline_numeric = [
            name
            for name in marketless_numeric
            if name not in PACE_FEATURE_COLUMNS
        ]
        baseline_walk_forward = walk_forward_evaluate(
            df,
            marketless_categorical,
            baseline_numeric,
        )
        baseline_source = "computed_with_pace_features_excluded"
    else:
        baseline_source = "metrics.json_before_pace_feature_evaluation"
    baseline_by_year = {
        row["test_year"]: row
        for row in baseline_walk_forward
        if isinstance(row, dict) and "test_year" in row
    }
    pace_comparison = []
    for row in walk_forward:
        baseline = baseline_by_year.get(row["test_year"])
        if baseline is None:
            continue
        pace_comparison.append(
            {
                "test_year": row["test_year"],
                "baseline_mean_correct_picks": baseline.get(
                    "mean_correct_picks"
                ),
                "pace_mean_correct_picks": row["mean_correct_picks"],
                "mean_correct_picks_delta": (
                    row["mean_correct_picks"]
                    - baseline["mean_correct_picks"]
                ),
                "baseline_ndcg_at_3": baseline.get("ndcg_at_3"),
                "pace_ndcg_at_3": row["ndcg_at_3"],
                "ndcg_at_3_delta": (
                    row["ndcg_at_3"] - baseline["ndcg_at_3"]
                ),
            }
        )
    deployment_start = df["race_date"].max().normalize() - pd.DateOffset(
        years=TRAINING_WINDOW_YEARS
    )
    deployment_df = df.loc[df["race_date"].ge(deployment_start)].copy()
    deployment_market_model = build_model(
        categorical_features,
        numeric_features,
    )
    _fit_ranker(deployment_market_model, deployment_df, feature_columns)
    deployment_marketless_model = build_model(
        marketless_categorical,
        marketless_numeric,
    )
    _fit_ranker(
        deployment_marketless_model,
        deployment_df,
        marketless_features,
    )
    deployment_market_calibrated_model = SigmoidCalibratedModel(
        deployment_market_model,
        market_calibrator,
        input_is_probability=False,
    )
    deployment_marketless_calibrated_model = SigmoidCalibratedModel(
        deployment_marketless_model,
        marketless_calibrator,
        input_is_probability=False,
    )
    metrics["validation"] = validation_metrics
    metrics["marketless_model"] = marketless_metrics
    metrics["walk_forward"] = walk_forward
    metrics["walk_forward_without_pace"] = baseline_walk_forward
    metrics["body_weight_history_feature_evaluation"] = (
        body_weight_experiments["body_weight_history"]
    )
    metrics["current_race_body_weight_ablation"] = (
        body_weight_experiments["current_race_ablation"]
    )
    metrics["pace_feature_evaluation"] = {
        "features": PACE_FEATURE_COLUMNS,
        "baseline_source": baseline_source,
        "design": {
            "corner_order": (
                "parse whitespace-separated placements; use first and last "
                "placement"
            ),
            "position_percentile": (
                "(field_size - placement) / (field_size - 1), where 1 is "
                "the front"
            ),
            "closing_kick": (
                "last-3f speed percentile minus first-corner position "
                "percentile; positive indicates late improvement"
            ),
            "recent_form": (
                "simple mean across up to five prior race dates only"
            ),
            "pace_pressure": (
                "count runners with recent first-corner percentile >= 0.75"
            ),
            "lone_front_runner": (
                "top early-position percentile >= 0.75 and gap to second "
                "runner >= 0.20"
            ),
        },
        "walk_forward_comparison": pace_comparison,
        "not_worse_on_all_folds": (
            bool(pace_comparison)
            and all(
                row["mean_correct_picks_delta"] >= 0
                and row["ndcg_at_3_delta"] >= 0
                for row in pace_comparison
            )
        ),
    }
    metrics["split"] = {
        "train_end": str(train_df["race_date"].max().date()),
        "validation_start": str(validation_start.date()),
        "validation_end": str(validation_df["race_date"].max().date()),
        "test_start": str(test_start.date()),
    }
    metrics["training_window"] = {
        "years": TRAINING_WINDOW_YEARS,
        "start": str(training_start.date()),
        "end": str(latest_date.date()),
    }
    metrics["deployment_model_trained_through"] = str(latest_date.date())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT_DIR / "top3_model.joblib"
    predictions_path = OUTPUT_DIR / "test_predictions.csv"
    if selected_production_model == "marketless_model":
        production_model = deployment_marketless_calibrated_model
        production_feature_columns = marketless_features
        production_categorical_features = marketless_categorical
        production_numeric_features = marketless_numeric
        production_market_features_excluded = True
    else:
        production_model = deployment_market_calibrated_model
        production_feature_columns = feature_columns
        production_categorical_features = categorical_features
        production_numeric_features = numeric_features
        production_market_features_excluded = False
    joblib.dump(
        {
            "model": production_model,
            "feature_columns": production_feature_columns,
            "categorical_features": production_categorical_features,
            "numeric_features": production_numeric_features,
            "target": "race-grouped top-three LambdaRank",
            "prediction_time": "before race start after weigh-in and market ranking",
            "production_model_name": selected_production_model,
            "market_features_excluded": production_market_features_excluded,
            "market_probability_estimator": (
                market_probability_model.estimator
            ),
            "market_blend_alpha": selected_blend_alpha,
            "calibration": {
                "method": "Platt scaling on raw LambdaRank scores",
                "trained_on": "chronological validation predictions",
                "input_is_probability": False,
            },
            "excluded_post_event_features": [
                "finish",
                "time",
                "margin",
                "last_3f",
                "payouts",
            ],
        },
        model_path,
    )
    joblib.dump(
        {
            "model": deployment_market_calibrated_model,
            "feature_columns": feature_columns,
            "categorical_features": categorical_features,
            "numeric_features": numeric_features,
            "target": "race-grouped top-three LambdaRank",
            "market_features_excluded": False,
            "market_probability_estimator": (
                market_probability_model.estimator
            ),
            "calibration": {
                "method": "Platt scaling on raw LambdaRank scores",
                "trained_on": "chronological validation predictions",
                "input_is_probability": False,
            },
            "market_blend_alpha": 1.0,
        },
        OUTPUT_DIR / "top3_market_model.joblib",
    )
    metrics = _merge_metrics_preserving_keys(existing_metrics, metrics)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    production_predictions_df.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n===== レース単位の3頭選出評価 =====")
    print(
        json.dumps(
            metrics["race_level_top3"],
            ensure_ascii=False,
            indent=2,
        )
    )
    if "popularity_baseline" in metrics:
        print("\n===== 市場人気が揃ったレースでのモデル評価 =====")
        print(
            json.dumps(
                metrics["race_level_top3_on_market_coverage"],
                ensure_ascii=False,
                indent=2,
            )
        )
        print("\n===== 人気順ベースライン =====")
        print(
            json.dumps(
                metrics["popularity_baseline"],
                ensure_ascii=False,
                indent=2,
            )
        )
    print(f"\n学習済みモデル: {model_path}")
    print(f"評価結果: {metrics_path}")
    print(f"テスト予測: {predictions_path}")
    print("学習完了")


if __name__ == "__main__":
    main()
