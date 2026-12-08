from __future__ import annotations

import numpy as np
import pandas as pd


PACE_FEATURE_COLUMNS = [
    "horse_recent_early_position_percentile_5",
    "horse_recent_last_corner_position_percentile_5",
    "horse_recent_closing_kick_5",
    "race_early_speed_count",
    "race_front_runner_gap",
    "race_lone_front_runner",
    "horse_early_position_x_pace_pressure",
]

BODY_WEIGHT_HISTORY_FEATURE_COLUMNS = [
    "horse_prior_body_weight_mean_5",
    "horse_prior_body_weight_trend",
    "horse_prior_weight_change_abs_mean",
    "horse_prior_last_body_weight_race_percentile",
]

HISTORICAL_FEATURE_COLUMNS = [
    f"{entity}_prior_{metric}"
    for entity in ("horse", "jockey", "trainer")
    for metric in ("starts", "win_rate", "top3_rate")
] + [
    f"{entity}_recent_{metric}_5"
    for entity in ("horse", "jockey", "trainer")
    for metric in ("win_rate", "top3_rate")
] + [
    "horse_prior_days_since_last_start",
    "horse_prior_time_seconds",
    "horse_prior_last_3f",
    "horse_prior_last_body_weight",
    "horse_prior_body_weight_change",
    *BODY_WEIGHT_HISTORY_FEATURE_COLUMNS,
    "horse_surface_prior_top3_rate",
    "horse_course_distance_prior_top3_rate",
    "horse_course_distance_prior_starts",
    "jockey_horse_prior_top3_rate",
    "jockey_horse_prior_starts",
    "race_name_prior_top3_rate",
    "race_name_prior_starts",
    *PACE_FEATURE_COLUMNS,
]


def _parse_corner_order(value) -> tuple[int, ...] | None:
    if value is None or pd.isna(value):
        return None
    parts = str(value).strip().split()
    if not parts or any(not part.isascii() or not part.isdigit() for part in parts):
        return None
    positions = tuple(int(part) for part in parts)
    if any(position < 1 for position in positions):
        return None
    return positions


def _add_race_pace_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    early_column = "horse_recent_early_position_percentile_5"
    if early_column not in result.columns:
        result[early_column] = np.nan
    early = pd.to_numeric(result[early_column], errors="coerce")

    result["race_early_speed_count"] = 0.0
    result["race_front_runner_gap"] = np.nan
    result["race_lone_front_runner"] = 0.0
    result["horse_early_position_x_pace_pressure"] = np.nan
    if "race_id" not in result.columns:
        return result

    race_pressure = {}
    race_gap = {}
    race_lone_front = {}
    race_ids = result["race_id"]
    for race_id, positions in result.loc[race_ids.notna()].groupby(
        "race_id",
        sort=False,
    ):
        scores = pd.to_numeric(
            positions[early_column],
            errors="coerce",
        ).dropna()
        if scores.empty:
            race_pressure[race_id] = 0
            race_gap[race_id] = np.nan
            race_lone_front[race_id] = 0
            continue
        race_pressure[race_id] = int(scores.ge(0.75).sum())
        ordered_scores = scores.sort_values(ascending=False).to_numpy()
        gap = (
            float(ordered_scores[0] - ordered_scores[1])
            if len(ordered_scores) >= 2
            else np.nan
        )
        race_gap[race_id] = gap
        race_lone_front[race_id] = int(
            ordered_scores[0] >= 0.75
            and pd.notna(gap)
            and gap >= 0.2
        )

    result["race_early_speed_count"] = race_ids.map(race_pressure).fillna(0)
    result["race_front_runner_gap"] = race_ids.map(race_gap)
    result["race_lone_front_runner"] = race_ids.map(
        race_lone_front
    ).fillna(0)
    result["horse_early_position_x_pace_pressure"] = (
        early * result["race_early_speed_count"]
    )
    return result


def add_historical_performance_features(
    horses: pd.DataFrame,
) -> pd.DataFrame:
    """Add prior-date performance only; same-day outcomes are never visible."""
    required = {"race_date", "finish"}
    missing = required - set(horses.columns)
    if missing:
        raise ValueError(
            "Historical features require columns: "
            f"{sorted(missing)}"
        )

    result = horses.copy()
    result["race_date"] = pd.to_datetime(
        result["race_date"],
        errors="coerce",
    ).dt.normalize()
    result["finish"] = pd.to_numeric(
        result["finish"],
        errors="coerce",
    )

    entity_columns = {
        "horse": "horse_name",
        "jockey": "jockey",
        "trainer": "trainer",
    }
    row_order = "__model_feature_row_order"
    result[row_order] = np.arange(len(result))

    for entity, column in entity_columns.items():
        feature_names = {
            "starts": f"{entity}_prior_starts",
            "win_rate": f"{entity}_prior_win_rate",
            "top3_rate": f"{entity}_prior_top3_rate",
        }
        if column not in result.columns:
            for feature in feature_names.values():
                result[feature] = 0 if feature.endswith("_starts") else np.nan
            continue

        history_columns = [column, "race_date", "finish"]
        if entity == "horse":
            history_columns.extend(
                name
                for name in (
                    "time",
                    "last_3f",
                    "body_weight",
                    "weight_change",
                    "race_id",
                    "corner_order",
                )
                if name in result.columns
            )
        history = result.loc[
            result[column].notna()
            & result["race_date"].notna()
            & result["finish"].notna()
            & result["finish"].ge(1),
            history_columns,
        ].copy()
        if entity == "horse" and {
            "race_id",
            "corner_order",
        }.issubset(history.columns):
            field_sizes = (
                result.loc[result["race_id"].notna()]
                .groupby("race_id", sort=False)
                .size()
            )
            history["__field_size"] = history["race_id"].map(field_sizes)
            parsed_corners = history["corner_order"].map(
                _parse_corner_order
            )
            history["__first_corner_position"] = parsed_corners.map(
                lambda corners: corners[0] if corners else np.nan
            )
            history["__last_corner_position"] = parsed_corners.map(
                lambda corners: corners[-1] if corners else np.nan
            )
            for source, feature in (
                (
                    "__first_corner_position",
                    "__early_position_percentile",
                ),
                (
                    "__last_corner_position",
                    "__last_corner_position_percentile",
                ),
            ):
                position = pd.to_numeric(history[source], errors="coerce")
                field_size = pd.to_numeric(
                    history["__field_size"],
                    errors="coerce",
                )
                valid = (
                    position.ge(1)
                    & position.le(field_size)
                    & field_size.ge(2)
                )
                history[feature] = (
                    (field_size - position) / (field_size - 1)
                ).where(valid)
            if "last_3f" in history.columns:
                history["last_3f"] = pd.to_numeric(
                    history["last_3f"],
                    errors="coerce",
                )
                last_3f_rank = history.groupby(
                    "race_id",
                    sort=False,
                )["last_3f"].rank(
                    method="average",
                    ascending=True,
                )
                last_3f_count = history.groupby(
                    "race_id",
                    sort=False,
                )["last_3f"].transform("count")
                closing_speed_percentile = (
                    (last_3f_count - last_3f_rank)
                    / (last_3f_count - 1)
                ).where(last_3f_count.ge(2))
                history["__closing_kick"] = (
                    closing_speed_percentile
                    - history["__early_position_percentile"]
                )
        history["__win"] = history["finish"].eq(1).astype(int)
        history["__top3"] = history["finish"].le(3).astype(int)

        aggregations = {
            "__starts": ("finish", "size"),
            "__wins": ("__win", "sum"),
            "__top3s": ("__top3", "sum"),
        }
        if entity == "horse":
            for name in ("last_3f", "body_weight"):
                if name in history.columns:
                    history[name] = pd.to_numeric(
                        history[name],
                        errors="coerce",
                    )
                    aggregations[f"__last_{name}"] = (name, "last")
            if "weight_change" in history.columns:
                history["__abs_weight_change"] = pd.to_numeric(
                    history["weight_change"],
                    errors="coerce",
                ).abs()
                aggregations["__mean_abs_weight_change"] = (
                    "__abs_weight_change",
                    "mean",
                )
            if {"body_weight", "race_id"}.issubset(history.columns):
                history["__body_weight_race_percentile"] = (
                    history["body_weight"]
                    .groupby(history["race_id"], sort=False)
                    .rank(
                        method="average",
                        pct=True,
                        ascending=True,
                    )
                )
                aggregations["__body_weight_race_percentile"] = (
                    "__body_weight_race_percentile",
                    "mean",
                )
            if "time" in history.columns:
                time_parts = (
                    history["time"]
                    .astype("string")
                    .str.extract(r"(?:(\d+):)?(\d{1,2}(?:\.\d+)?)$")
                )
                history["__time_seconds"] = (
                    pd.to_numeric(time_parts[0], errors="coerce").fillna(0) * 60
                    + pd.to_numeric(time_parts[1], errors="coerce")
                )
                aggregations["__last_time_seconds"] = (
                    "__time_seconds",
                    "last",
                )
            for source, aggregate in (
                ("__early_position_percentile", "__last_early_position"),
                (
                    "__last_corner_position_percentile",
                    "__last_final_corner_position",
                ),
                ("__closing_kick", "__last_closing_kick"),
            ):
                if source in history.columns:
                    aggregations[aggregate] = (source, "mean")
        daily_counts = history.groupby(
            [column, "race_date"],
            as_index=False,
            sort=True,
            observed=True,
        ).agg(**aggregations)
        entity_dates = result.loc[
            result[column].notna() & result["race_date"].notna(),
            [column, "race_date"],
        ].drop_duplicates()
        daily = entity_dates.merge(
            daily_counts,
            on=[column, "race_date"],
            how="left",
            validate="one_to_one",
        )
        daily[["__starts", "__wins", "__top3s"]] = daily[
            ["__starts", "__wins", "__top3s"]
        ].fillna(0)
        daily = daily.sort_values(
            [column, "race_date"],
            kind="stable",
        )

        if daily.empty:
            for feature in feature_names.values():
                result[feature] = 0 if feature.endswith("_starts") else np.nan
            continue

        grouped = daily.groupby(column, sort=False, observed=True)
        daily["__starts_before"] = (
            grouped["__starts"].cumsum() - daily["__starts"]
        )
        daily["__wins_before"] = (
            grouped["__wins"].cumsum() - daily["__wins"]
        )
        daily["__top3s_before"] = (
            grouped["__top3s"].cumsum() - daily["__top3s"]
        )
        daily[feature_names["starts"]] = daily["__starts_before"]
        daily[feature_names["win_rate"]] = (
            daily["__wins_before"]
            .div(daily["__starts_before"].replace(0, np.nan))
        )
        daily[feature_names["top3_rate"]] = (
            daily["__top3s_before"]
            .div(daily["__starts_before"].replace(0, np.nan))
        )
        grouped = daily.groupby(column, sort=False, observed=True)
        for source, feature in (
            ("__wins", f"{entity}_recent_win_rate_5"),
            ("__top3s", f"{entity}_recent_top3_rate_5"),
        ):
            rate_column = f"{source}_rate"
            daily[rate_column] = daily[source].div(
                daily["__starts"].replace(0, np.nan)
            )
            weighted_sum = pd.Series(0.0, index=daily.index)
            weight_total = pd.Series(0.0, index=daily.index)
            for lag in range(1, 6):
                weight = 6 - lag
                previous_rate = grouped[rate_column].shift(lag)
                weighted_sum += previous_rate.fillna(0) * weight
                weight_total += previous_rate.notna().astype(float) * weight
            daily[feature] = weighted_sum.div(
                weight_total.replace(0, np.nan)
            )

        lookup_columns = [
            column,
            "race_date",
            *feature_names.values(),
            f"{entity}_recent_win_rate_5",
            f"{entity}_recent_top3_rate_5",
        ]
        if entity == "horse":
            daily["horse_prior_days_since_last_start"] = (
                grouped["race_date"].diff().dt.days
            )
            if "__last_body_weight" in daily.columns:
                prior_body_weight = grouped["__last_body_weight"].shift()
                daily["horse_prior_body_weight_mean_5"] = grouped[
                    "__last_body_weight"
                ].transform(
                    lambda values: values.shift().rolling(
                        window=5,
                        min_periods=1,
                    ).mean()
                )
                daily["horse_prior_body_weight_trend"] = (
                    prior_body_weight
                    - daily["horse_prior_body_weight_mean_5"]
                )
                lookup_columns.extend(
                    [
                        "horse_prior_body_weight_mean_5",
                        "horse_prior_body_weight_trend",
                    ]
                )
            if "__mean_abs_weight_change" in daily.columns:
                daily["horse_prior_weight_change_abs_mean"] = grouped[
                    "__mean_abs_weight_change"
                ].transform(
                    lambda values: values.shift().rolling(
                        window=5,
                        min_periods=1,
                    ).mean()
                )
                lookup_columns.append(
                    "horse_prior_weight_change_abs_mean"
                )
            if "__body_weight_race_percentile" in daily.columns:
                daily["horse_prior_last_body_weight_race_percentile"] = (
                    grouped["__body_weight_race_percentile"].shift()
                )
                lookup_columns.append(
                    "horse_prior_last_body_weight_race_percentile"
                )
            for name in ("last_3f", "body_weight"):
                source = f"__last_{name}"
                if source in daily.columns:
                    feature_name = (
                        "horse_prior_last_body_weight"
                        if name == "body_weight"
                        else "horse_prior_last_3f"
                    )
                    daily[feature_name] = grouped[source].shift()
                    lookup_columns.append(feature_name)
            if "__last_time_seconds" in daily.columns:
                daily["horse_prior_time_seconds"] = grouped[
                    "__last_time_seconds"
                ].shift()
                lookup_columns.append("horse_prior_time_seconds")
            for source, feature in (
                (
                    "__last_early_position",
                    "horse_recent_early_position_percentile_5",
                ),
                (
                    "__last_final_corner_position",
                    "horse_recent_last_corner_position_percentile_5",
                ),
                ("__last_closing_kick", "horse_recent_closing_kick_5"),
            ):
                if source in daily.columns:
                    daily[feature] = daily.groupby(
                        column,
                        sort=False,
                        observed=True,
                    )[source].transform(
                        lambda values: values.shift().rolling(
                            window=5,
                            min_periods=1,
                        ).mean()
                    )
                else:
                    daily[feature] = np.nan
                lookup_columns.append(feature)
            lookup_columns.append("horse_prior_days_since_last_start")
        result = result.merge(
            daily[lookup_columns],
            on=[column, "race_date"],
            how="left",
            validate="many_to_one",
            sort=False,
        )
        result = result.sort_values(row_order, kind="stable")
        result[feature_names["starts"]] = (
            result[feature_names["starts"]].fillna(0)
        )

    if "body_weight" in result.columns and "horse_prior_last_body_weight" in result:
        current_weight = pd.to_numeric(result["body_weight"], errors="coerce")
        result["horse_prior_body_weight_change"] = (
            current_weight - result["horse_prior_last_body_weight"]
        )

    result = add_contextual_history_features(
        result.drop(columns=[row_order]).reset_index(drop=True)
    )
    return _add_race_pace_features(result)


def _add_prior_group_rates(
    frame: pd.DataFrame,
    keys: list[str],
    prefix: str,
) -> pd.DataFrame:
    """Join cumulative results strictly from dates before each race."""
    if not set(keys).issubset(frame.columns):
        return frame

    result = frame.copy()
    row_order = "__contextual_feature_row_order"
    result[row_order] = np.arange(len(result))
    eligible = result.loc[
        result[keys].notna().all(axis=1)
        & result["race_date"].notna()
        & result["finish"].notna()
        & result["finish"].ge(1),
        [*keys, "race_date", "finish"],
    ].copy()
    if eligible.empty:
        result[f"{prefix}_prior_starts"] = 0
        result[f"{prefix}_prior_top3_rate"] = np.nan
        return result.drop(columns=row_order)

    eligible["__wins"] = eligible["finish"].eq(1).astype(int)
    eligible["__top3"] = eligible["finish"].le(3).astype(int)
    group_keys = [*keys, "race_date"]
    daily = eligible.groupby(
        group_keys,
        as_index=False,
        sort=True,
        observed=True,
    ).agg(
        __starts=("finish", "size"),
        __wins=("__wins", "sum"),
        __top3=("__top3", "sum"),
    )
    entity_dates = result.loc[
        result[keys].notna().all(axis=1) & result["race_date"].notna(),
        group_keys,
    ].drop_duplicates()
    daily = entity_dates.merge(
        daily,
        on=group_keys,
        how="left",
        validate="one_to_one",
    )
    daily[["__starts", "__wins", "__top3"]] = daily[
        ["__starts", "__wins", "__top3"]
    ].fillna(0)
    daily = daily.sort_values(group_keys, kind="stable")
    grouped = daily.groupby(keys, sort=False, observed=True)
    daily[f"{prefix}_prior_starts"] = (
        grouped["__starts"].cumsum() - daily["__starts"]
    )
    prior_top3 = grouped["__top3"].cumsum() - daily["__top3"]
    daily[f"{prefix}_prior_top3_rate"] = prior_top3.div(
        daily[f"{prefix}_prior_starts"].replace(0, np.nan)
    )
    result = result.merge(
        daily[
            [
                *keys,
                "race_date",
                f"{prefix}_prior_starts",
                f"{prefix}_prior_top3_rate",
            ]
        ],
        on=[*keys, "race_date"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    result = result.sort_values(row_order, kind="stable")
    result[f"{prefix}_prior_starts"] = (
        result[f"{prefix}_prior_starts"].fillna(0)
    )
    return result.drop(columns=row_order).reset_index(drop=True)


def add_contextual_history_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add course-, distance-, and jockey/horse-pair history."""
    result = frame.copy()
    if "distance_m" in result.columns:
        result["__distance_band"] = pd.cut(
            pd.to_numeric(result["distance_m"], errors="coerce"),
            bins=[0, 1400, 1800, 2200, 10000],
            labels=["short", "mile_middle", "middle_long", "long"],
            include_lowest=True,
        ).astype("object")

    contexts = (
        (
            ["horse_name", "surface"],
            "horse_surface",
        ),
        (
            ["horse_name", "venue", "surface", "__distance_band"],
            "horse_course_distance",
        ),
        (
            ["horse_name", "jockey"],
            "jockey_horse",
        ),
    )
    for keys, prefix in contexts:
        if all(key in result.columns for key in keys):
            result = _add_prior_group_rates(result, keys, prefix)

    return result.drop(columns=["__distance_band"], errors="ignore")


def add_race_name_history_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Encode race names with expanding historical outcomes, without leakage."""
    required = {"race_id", "race_date", "race_name", "finish"}
    if not required.issubset(frame.columns):
        return frame

    result = frame.copy()
    row_order = "__race_name_feature_row_order"
    result[row_order] = np.arange(len(result))
    eligible = result.loc[
        result["race_id"].notna()
        & result["race_date"].notna()
        & result["race_name"].notna()
        & result["finish"].notna()
        & result["finish"].ge(1),
        ["race_id", "race_date", "race_name", "finish"],
    ].copy()
    if eligible.empty:
        result["race_name_prior_starts"] = 0
        result["race_name_prior_top3_rate"] = np.nan
        return result.drop(columns=row_order)

    eligible["__top3"] = eligible["finish"].le(3).astype(int)
    by_race = eligible.groupby(
        ["race_id", "race_date", "race_name"],
        as_index=False,
        sort=False,
        observed=True,
    ).agg(
        __starts=("finish", "size"),
        __top3=("__top3", "sum"),
    )
    daily = by_race.groupby(
        ["race_name", "race_date"],
        as_index=False,
        sort=True,
        observed=True,
    ).agg(
        __starts=("__starts", "sum"),
        __top3=("__top3", "sum"),
    )
    grouped = daily.groupby("race_name", sort=False, observed=True)
    daily["race_name_prior_starts"] = (
        grouped["__starts"].cumsum() - daily["__starts"]
    )
    prior_top3 = grouped["__top3"].cumsum() - daily["__top3"]
    daily["race_name_prior_top3_rate"] = prior_top3.div(
        daily["race_name_prior_starts"].replace(0, np.nan)
    )
    result = result.merge(
        daily[
            [
                "race_name",
                "race_date",
                "race_name_prior_starts",
                "race_name_prior_top3_rate",
            ]
        ],
        on=["race_name", "race_date"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    result = result.sort_values(row_order, kind="stable")
    result["race_name_prior_starts"] = (
        result["race_name_prior_starts"].fillna(0)
    )
    return result.drop(columns=row_order).reset_index(drop=True)


def add_race_relative_features(
    frame: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Add within-race ordinal percentiles for numeric entry features."""
    result = frame.copy()
    if "race_id" not in result.columns:
        return result
    for column in columns:
        if column not in result.columns:
            continue
        values = pd.to_numeric(result[column], errors="coerce")
        result[f"{column}_race_percentile"] = values.groupby(
            result["race_id"]
        ).rank(method="average", pct=True, ascending=True)
    return result


def add_sex_age_features(horses: pd.DataFrame) -> pd.DataFrame:
    """Parse the JRA combined sex/age value without requiring a fixed format."""
    result = horses.copy()
    if "sex_age" not in result.columns:
        result["sex_age"] = np.nan

    sex_age = result["sex_age"].fillna("").astype(str).str.strip()
    result["sex"] = sex_age.str.extract(
        r"^(セン|騸|牡|牝|セ)",
        expand=False,
    )
    result["age"] = pd.to_numeric(
        sex_age.str.extract(r"(\d+)", expand=False),
        errors="coerce",
    )
    return result


def make_prediction_feature_rows(
    race: dict,
    horses: pd.DataFrame,
    historical_horses: pd.DataFrame,
) -> pd.DataFrame:
    """Build the pre-race feature shape used by the top-three model."""
    if horses.empty:
        return pd.DataFrame()

    history = historical_horses.copy()
    history = history.drop(
        columns=HISTORICAL_FEATURE_COLUMNS,
        errors="ignore",
    )
    for column in (
        "race_id",
        "race_date",
        "finish",
        "horse_name",
        "jockey",
        "trainer",
        "race_name",
        "venue",
        "surface",
        "distance_m",
    ):
        if column not in history.columns:
            history[column] = np.nan

    current = horses.copy()
    current = current.drop(
        columns=HISTORICAL_FEATURE_COLUMNS,
        errors="ignore",
    )
    current["race_id"] = race.get("id", race.get("race_id"))
    current["race_date"] = race.get("race_date")
    current["finish"] = np.nan
    current["race_name"] = race.get("race_name")
    current["venue"] = race.get("venue")
    current["surface"] = race.get("surface")
    current["distance_m"] = race.get("distance_m")
    current["__prediction_row"] = True
    history["__prediction_row"] = False
    combined = pd.concat(
        [history, current],
        ignore_index=True,
        sort=False,
    )
    combined = add_historical_performance_features(combined)
    combined = add_race_name_history_features(combined)
    result = combined.loc[combined["__prediction_row"]].copy()
    result = add_sex_age_features(result)

    for column in (
        "venue",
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
    ):
        result[column] = race.get(column)
    result["distance_m"] = race.get("distance_m")
    result["weight"] = result.get("weight", pd.Series(np.nan, index=result.index))

    start_parts = result["start_time"].astype("string").str.extract(
        r"(\d{1,2})[:：](\d{2})"
    )
    result["start_minutes"] = (
        pd.to_numeric(start_parts[0], errors="coerce") * 60
        + pd.to_numeric(start_parts[1], errors="coerce")
    )

    for column in (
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
    ):
        if column in result.columns:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )

    for column in (
        "venue",
        "surface",
        "direction",
        "race_name",
        "weather",
        "turf_condition",
        "dirt_condition",
        "race_grade",
        "race_conditions",
        "sex",
        "jockey",
        "trainer",
        "horse_mark",
    ):
        if column in result.columns:
            result[column] = (
                result[column]
                .fillna("不明")
                .astype(str)
                .replace("", "不明")
            )

    result = add_race_relative_features(
        result,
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
    return result.reset_index(drop=True)
