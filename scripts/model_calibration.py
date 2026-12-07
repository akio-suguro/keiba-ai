from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize_scalar


class PopularityMarketProbabilityModel:
    """Map pre-race popularity rank and field size to win/top-three chances."""

    def __init__(self, estimator):
        self.estimator = estimator

    @staticmethod
    def _features(frame):
        if not {"race_id", "popularity"}.issubset(frame.columns):
            raise ValueError(
                "人気由来の市場確率には race_id と popularity が必要です。"
            )
        field_size = frame.groupby(
            "race_id",
            sort=False,
            dropna=False,
        )["race_id"].transform("size")
        popularity = pd.to_numeric(
            frame["popularity"],
            errors="coerce",
        )
        valid = (
            popularity.notna()
            & popularity.mod(1).eq(0)
            & popularity.ge(1)
            & popularity.le(field_size)
            & field_size.ge(3)
        )
        result = pd.DataFrame(
            {
                "popularity_percentile": (
                    (popularity - 1) / (field_size - 1)
                ),
                "log_field_size": np.log(field_size),
            },
            index=frame.index,
        )
        return result.where(valid, np.nan)

    @classmethod
    def fit(cls, frame):
        if "finish" not in frame.columns:
            raise ValueError(
                "人気由来の市場確率の学習には finish が必要です。"
            )
        features = cls._features(frame)
        labels = pd.to_numeric(
            frame["finish"],
            errors="coerce",
        ).eq(1).astype(int)
        eligible = features.notna().all(axis=1)
        if labels.loc[eligible].nunique() != 2:
            raise ValueError(
                "人気由来の市場確率の学習には勝者・非勝者の両方が必要です。"
            )
        estimator = LogisticRegression(
            max_iter=1000,
            random_state=42,
        )
        estimator.fit(features.loc[eligible], labels.loc[eligible])
        return cls(estimator)

    @staticmethod
    def _top_three_probabilities(win_probabilities):
        probabilities = np.asarray(win_probabilities, dtype=float)
        probabilities = probabilities / probabilities.sum()
        top_three = np.zeros(len(probabilities), dtype=float)
        for first, first_probability in enumerate(probabilities):
            top_three[first] += first_probability
            remaining_after_first = 1 - first_probability
            for second, second_weight in enumerate(probabilities):
                if second == first:
                    continue
                second_probability = (
                    first_probability
                    * second_weight
                    / remaining_after_first
                )
                top_three[second] += second_probability
                remaining_after_second = remaining_after_first - second_weight
                for third, third_weight in enumerate(probabilities):
                    if third == first or third == second:
                        continue
                    top_three[third] += (
                        second_probability
                        * third_weight
                        / remaining_after_second
                    )
        return np.clip(top_three, 0, 1)

    def predict_probabilities(self, frame):
        features = self._features(frame)
        valid_rows = features.notna().all(axis=1).to_numpy()
        raw_win = np.full(len(frame), np.nan, dtype=float)
        if valid_rows.any():
            raw_win[valid_rows] = self.estimator.predict_proba(
                features.iloc[np.flatnonzero(valid_rows)]
            )[:, 1]

        market_win = np.full(len(frame), np.nan, dtype=float)
        market_top_three = np.full(len(frame), np.nan, dtype=float)
        groups = pd.DataFrame(
            {
                "race_id": frame["race_id"].to_numpy(),
                "popularity": pd.to_numeric(
                    frame["popularity"],
                    errors="coerce",
                ).to_numpy(),
                "position": np.arange(len(frame)),
                "valid": valid_rows,
            }
        ).groupby("race_id", sort=False, dropna=False)
        for _, group in groups:
            positions = group["position"].to_numpy(dtype=int)
            field_size = len(positions)
            ranks = group["popularity"].to_numpy(dtype=float)
            if (
                field_size < 3
                or not group["valid"].all()
                or not np.isfinite(ranks).all()
                or not np.equal(ranks, np.floor(ranks)).all()
                or (ranks < 1).any()
                or (ranks > field_size).any()
                or len(np.unique(ranks)) != field_size
            ):
                continue
            probabilities = raw_win[positions]
            probability_total = probabilities.sum()
            if not np.isfinite(probability_total) or probability_total <= 0:
                raise ValueError("人気由来の勝率を正規化できません。")
            probabilities = probabilities / probability_total
            market_win[positions] = probabilities
            market_top_three[positions] = self._top_three_probabilities(
                probabilities
            )

        return pd.DataFrame(
            {
                "market_win_probability": market_win,
                "market_top3_probability": market_top_three,
            },
            index=frame.index,
        )


class OddsMarketProbabilityModel:
    """Convert complete in-race win odds to normalized market probabilities."""

    @staticmethod
    def predict_probabilities(frame):
        odds = pd.to_numeric(frame["odds"], errors="coerce")
        market_win = np.full(len(frame), np.nan, dtype=float)
        market_top_three = np.full(len(frame), np.nan, dtype=float)
        groups = pd.DataFrame(
            {
                "race_id": frame["race_id"].to_numpy(),
                "odds": odds.to_numpy(),
                "position": np.arange(len(frame)),
            }
        ).groupby("race_id", sort=False, dropna=False)
        for _, group in groups:
            positions = group["position"].to_numpy(dtype=int)
            values = group["odds"].to_numpy(dtype=float)
            if len(values) < 3 or not np.isfinite(values).all():
                continue
            if (values <= 0).any():
                continue
            probabilities = 1 / values
            probabilities = probabilities / probabilities.sum()
            market_win[positions] = probabilities
            market_top_three[positions] = (
                PopularityMarketProbabilityModel._top_three_probabilities(
                    probabilities
                )
            )
        return pd.DataFrame(
            {
                "market_win_probability": market_win,
                "market_top3_probability": market_top_three,
            },
            index=frame.index,
        )


class SigmoidCalibratedModel:
    """Apply chronological Platt calibration to a fitted estimator."""

    def __init__(
        self,
        estimator,
        calibrator,
        *,
        input_is_probability: bool = True,
    ):
        self.estimator = estimator
        self.calibrator = calibrator
        self.input_is_probability = input_is_probability

    @property
    def named_steps(self):
        return self.estimator.named_steps

    @property
    def feature_names_in_(self):
        return self.estimator.feature_names_in_

    @property
    def classes_(self):
        return self.estimator.classes_

    def predict(self, features):
        return self.estimator.predict(features)

    def predict_proba(self, features):
        if self.input_is_probability:
            raw_probability = self.estimator.predict_proba(features)[:, 1]
            raw_probability = np.clip(raw_probability, 1e-6, 1 - 1e-6)
            calibration_input = np.log(
                raw_probability / (1 - raw_probability)
            ).reshape(-1, 1)
        else:
            calibration_input = np.asarray(
                self.estimator.predict(features),
                dtype=float,
            ).reshape(-1, 1)
        calibrated = self.calibrator.predict_proba(calibration_input)[:, 1]
        return np.column_stack((1 - calibrated, calibrated))


class IsotonicProbabilityCalibrator:
    """Isotonic regression with a predict_proba-compatible interface."""

    def __init__(self):
        self.calibrator = IsotonicRegression(out_of_bounds="clip")

    def fit(self, calibration_input, labels):
        values = np.asarray(calibration_input, dtype=float).reshape(-1)
        self.calibrator.fit(values, np.asarray(labels, dtype=int))
        return self

    def predict_proba(self, calibration_input):
        values = np.asarray(calibration_input, dtype=float).reshape(-1)
        calibrated = np.clip(
            self.calibrator.predict(values),
            1e-6,
            1 - 1e-6,
        )
        return np.column_stack((1 - calibrated, calibrated))


class TemperatureScalingCalibrator:
    """Scalar temperature scaling for logits or ranking scores."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    def fit(self, calibration_input, labels):
        values = np.asarray(calibration_input, dtype=float).reshape(-1)
        y = np.asarray(labels, dtype=int)

        def objective(temperature):
            logits = np.clip(
                values / temperature,
                -709,
                709,
            )
            probability = 1 / (1 + np.exp(-logits))
            probability = np.clip(probability, 1e-12, 1 - 1e-12)
            return float(
                -np.mean(
                    y * np.log(probability)
                    + (1 - y) * np.log(1 - probability)
                )
            )

        fitted = minimize_scalar(
            objective,
            bounds=(0.05, 20.0),
            method="bounded",
        )
        if not fitted.success:
            raise ValueError("温度スケーリングの学習に失敗しました。")
        self.temperature = float(fitted.x)
        return self

    def predict_proba(self, calibration_input):
        values = np.asarray(calibration_input, dtype=float).reshape(-1)
        logits = np.clip(values / self.temperature, -709, 709)
        calibrated = 1 / (1 + np.exp(-logits))
        calibrated = np.clip(calibrated, 1e-6, 1 - 1e-6)
        return np.column_stack((1 - calibrated, calibrated))
