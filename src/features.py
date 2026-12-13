"""Modular, leak-free Feature Engineering pipeline for Richter's Predictor."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

CAT_BASE_COLS = [
    "land_surface_condition",
    "foundation_type",
    "roof_type",
    "ground_floor_type",
    "other_floor_type",
    "position",
    "plan_configuration",
    "legal_ownership_status",
]

GEO_COLS = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]

WEAK_SUPER_COLS = [
    "has_superstructure_stone_flag",
    "has_superstructure_adobe_mud",
    "has_superstructure_mud_mortar_stone",
    "has_superstructure_mud_mortar_brick",
]

STRONG_SUPER_COLS = [
    "has_superstructure_rc_engineered",
    "has_superstructure_rc_non_engineered",
    "has_superstructure_cement_mortar_brick",
    "has_superstructure_cement_mortar_stone",
]

ALL_SUPER_COLS = [
    "has_superstructure_adobe_mud",
    "has_superstructure_mud_mortar_stone",
    "has_superstructure_stone_flag",
    "has_superstructure_cement_mortar_stone",
    "has_superstructure_mud_mortar_brick",
    "has_superstructure_cement_mortar_brick",
    "has_superstructure_timber",
    "has_superstructure_bamboo",
    "has_superstructure_rc_non_engineered",
    "has_superstructure_rc_engineered",
    "has_superstructure_other",
]

SECONDARY_SUB_COLS = [
    "has_secondary_use_agriculture",
    "has_secondary_use_hotel",
    "has_secondary_use_rental",
    "has_secondary_use_institution",
    "has_secondary_use_school",
    "has_secondary_use_industry",
    "has_secondary_use_health_post",
    "has_secondary_use_gov_office",
    "has_secondary_use_use_police",
    "has_secondary_use_other",
]


def transform_age(df: pd.DataFrame, mode: str = "indicator_nan") -> pd.DataFrame:
    """Handle sentinel value age == 995 according to chosen mode.

    Modes:
      - 'raw': keep age untouched
      - 'clip_200': naive clipping to 200 (intentionally flawed baseline for comparison)
      - 'indicator_nan': add binary flag is_age_995 and replace 995 with NaN
    """
    out = df.copy()
    if mode == "raw":
        return out
    if mode == "clip_200":
        out["age"] = out["age"].clip(upper=200)
        return out
    if mode == "indicator_nan":
        out["is_age_995"] = (out["age"] == 995).astype(np.int8)
        out["age"] = out["age"].replace(995, np.nan).astype(np.float32)
        return out
    raise ValueError(f"Unknown age mode: {mode}")


def add_physics_structural_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-grounded geometry, physics, and structural engineering features."""
    out = df.copy()
    floors = out["count_floors_pre_eq"].clip(lower=1).astype(np.float32)
    area = out["area_percentage"].clip(lower=1).astype(np.float32)
    height = out["height_percentage"].clip(lower=1).astype(np.float32)
    families = out["count_families"].astype(np.float32)

    # Geometric & seismic physics ratios
    out["height_per_floor"] = height / floors
    out["area_per_floor"] = area / floors
    out["slenderness_ratio"] = height / np.sqrt(area)
    out["volume_proxy"] = area * height
    out["area_to_height"] = area / height
    out["families_per_floor"] = families / floors
    out["families_per_area"] = families / area
    out["has_zero_families"] = (out["count_families"] == 0).astype(np.int8)
    out["log_area"] = np.log1p(area)
    out["log_age"] = np.log1p(out["age"].astype(np.float32))  # preserves NaN if age==995 cleaned

    # Structural engineering summaries
    n_super = out[ALL_SUPER_COLS].sum(axis=1).astype(np.float32)
    n_weak = out[WEAK_SUPER_COLS].sum(axis=1).astype(np.float32)
    n_strong = out[STRONG_SUPER_COLS].sum(axis=1).astype(np.float32)

    out["n_superstructures"] = n_super
    out["n_weak_superstructures"] = n_weak
    out["n_strong_superstructures"] = n_strong
    out["modern_super_ratio"] = n_strong / np.maximum(n_super, 1.0)
    out["weak_super_ratio"] = n_weak / np.maximum(n_super, 1.0)
    out["is_mixed_superstructure"] = (n_super > 1).astype(np.int8)
    out["n_secondary_uses"] = out[SECONDARY_SUB_COLS].sum(axis=1).astype(np.int8)

    # Key structural interaction categoricals (foundation x roof, foundation x ground floor)
    out["found_x_roof"] = out["foundation_type"].astype(str) + "_" + out["roof_type"].astype(str)
    out["found_x_ground"] = out["foundation_type"].astype(str) + "_" + out["ground_floor_type"].astype(str)
    out["other_x_roof"] = out["other_floor_type"].astype(str) + "_" + out["roof_type"].astype(str)
    return out


class SpatialContextEncoder:
    """Unsupervised (X-only, zero target leakage) spatial density & neighborhood aggregations.

    Fits strictly on training fold X to mirror real production inference.
    """

    def __init__(self):
        self.g1_counts_ = None
        self.g2_counts_ = None
        self.g3_counts_ = None
        self.g1_stats_ = None
        self.g2_stats_ = None
        self.g3_stats_ = None
        self.global_means_ = None
        self.agg_cols_ = [
            "age",
            "area_percentage",
            "height_percentage",
            "count_floors_pre_eq",
            "has_superstructure_mud_mortar_stone",
            "has_superstructure_rc_engineered",
        ]

    def fit(self, X: pd.DataFrame) -> "SpatialContextEncoder":
        self.g1_counts_ = X["geo_level_1_id"].value_counts()
        self.g2_counts_ = X["geo_level_2_id"].value_counts()
        self.g3_counts_ = X["geo_level_3_id"].value_counts()

        cols = [c for c in self.agg_cols_ if c in X.columns]
        self.agg_cols_ = cols
        self.global_means_ = X[cols].mean()

        self.g1_stats_ = X.groupby("geo_level_1_id")[cols].mean()
        self.g2_stats_ = X.groupby("geo_level_2_id")[cols].mean()
        self.g3_stats_ = X.groupby("geo_level_3_id")[cols].mean()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        g1 = out["geo_level_1_id"]
        g2 = out["geo_level_2_id"]
        g3 = out["geo_level_3_id"]

        # Frequency / density features
        c1 = g1.map(self.g1_counts_).fillna(0).astype(np.float32)
        c2 = g2.map(self.g2_counts_).fillna(0).astype(np.float32)
        c3 = g3.map(self.g3_counts_).fillna(0).astype(np.float32)

        out["geo1_count"] = c1
        out["geo2_count"] = c2
        out["geo3_count"] = c3
        out["geo2_share_in_geo1"] = c2 / np.maximum(c1, 1.0)
        out["geo3_share_in_geo2"] = c3 / np.maximum(c2, 1.0)

        # Neighborhood mean aggregations with hierarchical fallback (geo3 -> geo2 -> geo1 -> global)
        for col in self.agg_cols_:
            m_global = float(self.global_means_[col])
            m1 = g1.map(self.g1_stats_[col]).fillna(m_global).astype(np.float32)
            m2 = g2.map(self.g2_stats_[col]).fillna(m1).astype(np.float32)
            m3 = g3.map(self.g3_stats_[col]).fillna(m2).astype(np.float32)

            short = col.replace("has_superstructure_", "").replace("_percentage", "")
            out[f"geo2_mean_{short}"] = m2
            out[f"geo3_mean_{short}"] = m3

            if col in ("age", "area_percentage", "height_percentage"):
                out[f"{short}_diff_geo2"] = out[col].astype(np.float32) - m2
                out[f"{short}_diff_geo3"] = out[col].astype(np.float32) - m3
        return out


class HierarchicalTargetEncoder:
    """Hierarchical Empirical Bayes Target Encoder for geo_level_1 -> geo_level_2 -> geo_level_3.

    Shrinkage recursion for each class c in {1, 2, 3}:
      p1(g1) = (n1 * mean1 + m1 * p_global) / (n1 + m1)
      p2(g2) = (n2 * mean2 + m2 * p1(parent(g2))) / (n2 + m2)
      p3(g3) = (n3 * mean3 + m3 * p2(parent(g3))) / (n3 + m3)

    Automatically handles unseen geo_level_3_id / geo_level_2_id via hierarchical fallback!
    """

    def __init__(self, m1: float = 10.0, m2: float = 15.0, m3: float = 20.0):
        self.m1 = float(m1)
        self.m2 = float(m2)
        self.m3 = float(m3)
        self.classes_ = [1, 2, 3]
        self.global_priors_ = None
        self.g1_table_ = None
        self.g2_table_ = None
        self.g3_table_ = None

    def _fit_tables(self, X: pd.DataFrame, y: pd.Series):
        df = pd.DataFrame(
            {
                "g1": X["geo_level_1_id"].values,
                "g2": X["geo_level_2_id"].values,
                "g3": X["geo_level_3_id"].values,
            }
        )
        for c in self.classes_:
            df[f"y_{c}"] = (y.values == c).astype(np.float64)

        y_cols = [f"y_{c}" for c in self.classes_]
        global_p = df[y_cols].mean().values  # shape (3,)

        # Level 1 smoothed toward global prior
        g1_agg = df.groupby("g1")[y_cols].agg(["count", "sum"])
        n1 = g1_agg[(y_cols[0], "count")].values[:, None]
        s1 = np.column_stack([g1_agg[(yc, "sum")].values for yc in y_cols])
        p1 = (s1 + self.m1 * global_p[None, :]) / (n1 + self.m1)
        g1_table = pd.DataFrame(p1, index=g1_agg.index, columns=[f"p{c}" for c in self.classes_])

        # Level 2 smoothed toward parent Level 1 posterior
        g2_parent = df.groupby("g2")["g1"].first()
        g2_agg = df.groupby("g2")[y_cols].agg(["count", "sum"])
        n2 = g2_agg[(y_cols[0], "count")].values[:, None]
        s2 = np.column_stack([g2_agg[(yc, "sum")].values for yc in y_cols])
        prior2 = g1_table.loc[g2_parent.loc[g2_agg.index].values].values
        p2 = (s2 + self.m2 * prior2) / (n2 + self.m2)
        g2_table = pd.DataFrame(p2, index=g2_agg.index, columns=[f"p{c}" for c in self.classes_])

        # Level 3 smoothed toward parent Level 2 posterior
        g3_parent = df.groupby("g3")["g2"].first()
        g3_agg = df.groupby("g3")[y_cols].agg(["count", "sum"])
        n3 = g3_agg[(y_cols[0], "count")].values[:, None]
        s3 = np.column_stack([g3_agg[(yc, "sum")].values for yc in y_cols])
        prior3 = g2_table.loc[g3_parent.loc[g3_agg.index].values].values
        p3 = (s3 + self.m3 * prior3) / (n3 + self.m3)
        g3_table = pd.DataFrame(p3, index=g3_agg.index, columns=[f"p{c}" for c in self.classes_])

        return global_p, g1_table, g2_table, g3_table

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HierarchicalTargetEncoder":
        self.global_priors_, self.g1_table_, self.g2_table_, self.g3_table_ = self._fit_tables(X, y)
        return self

    def _apply_tables(self, X: pd.DataFrame, global_p, g1_tbl, g2_tbl, g3_tbl) -> pd.DataFrame:
        g1 = X["geo_level_1_id"]
        g2 = X["geo_level_2_id"]
        g3 = X["geo_level_3_id"]

        feats = {}
        for level_name, keys, tbl_cur, fallback_arrays in [
            ("g1", g1, g1_tbl, [global_p[i] for i in range(3)]),
        ]:
            p1_arrs = []
            for i, c in enumerate(self.classes_):
                arr = keys.map(tbl_cur[f"p{c}"]).fillna(fallback_arrays[i]).values.astype(np.float32)
                feats[f"te_geo1_p{c}"] = arr
                p1_arrs.append(arr)
            feats["te_geo1_exp"] = (p1_arrs[0] + 2.0 * p1_arrs[1] + 3.0 * p1_arrs[2]).astype(np.float32)

        # Level 2 with fallback to Level 1
        p2_arrs = []
        for i, c in enumerate(self.classes_):
            fb = pd.Series(p1_arrs[i], index=X.index)
            arr = g2.map(g2_tbl[f"p{c}"]).fillna(fb).values.astype(np.float32)
            feats[f"te_geo2_p{c}"] = arr
            p2_arrs.append(arr)
        feats["te_geo2_exp"] = (p2_arrs[0] + 2.0 * p2_arrs[1] + 3.0 * p2_arrs[2]).astype(np.float32)

        # Level 3 with fallback to Level 2
        p3_arrs = []
        for i, c in enumerate(self.classes_):
            fb = pd.Series(p2_arrs[i], index=X.index)
            arr = g3.map(g3_tbl[f"p{c}"]).fillna(fb).values.astype(np.float32)
            feats[f"te_geo3_p{c}"] = arr
            p3_arrs.append(arr)
        feats["te_geo3_exp"] = (p3_arrs[0] + 2.0 * p3_arrs[1] + 3.0 * p3_arrs[2]).astype(np.float32)

        # Local uncertainty (Shannon entropy of geo3 posterior) & surprise vs parent geo2
        p3_mat = np.clip(np.column_stack(p3_arrs), 1e-7, 1.0)
        feats["te_geo3_entropy"] = (-np.sum(p3_mat * np.log2(p3_mat), axis=1)).astype(np.float32)
        feats["te_geo3_minus_geo2_exp"] = (feats["te_geo3_exp"] - feats["te_geo2_exp"]).astype(np.float32)

        return pd.DataFrame(feats, index=X.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._apply_tables(X, self.global_priors_, self.g1_table_, self.g2_table_, self.g3_table_)

    def fit_transform_oof(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 5,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """Gold-standard leak-free inner Out-of-Fold target encoding for training set."""
        # Fit full tables for subsequent transform(X_val / X_test)
        self.fit(X, y)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        oof_parts = []
        for tr_idx, va_idx in skf.split(X, y):
            gp, t1, t2, t3 = self._fit_tables(X.iloc[tr_idx], y.iloc[tr_idx])
            part = self._apply_tables(X.iloc[va_idx], gp, t1, t2, t3)
            oof_parts.append(part)

        return pd.concat(oof_parts, axis=0).loc[X.index]


class EarthquakeFeaturePipeline:
    """End-to-end configurable feature pipeline supporting clean Ablation Studies."""

    def __init__(
        self,
        age_mode: str = "indicator_nan",
        use_physics_struct: bool = True,
        use_spatial_context: bool = True,
        use_target_enc: bool = True,
        te_m: tuple[float, float, float] = (10.0, 15.0, 20.0),
        inner_oof_folds: int = 5,
        random_state: int = 42,
    ):
        self.age_mode = age_mode
        self.use_physics_struct = use_physics_struct
        self.use_spatial_context = use_spatial_context
        self.use_target_enc = use_target_enc
        self.te_m = te_m
        self.inner_oof_folds = inner_oof_folds
        self.random_state = random_state

        self.spatial_enc_ = None
        self.target_enc_ = None
        self.cat_categories_ = {}

    def _base_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        drop_cols = [c for c in ("building_id", "damage_grade") if c in df.columns]
        out = df.drop(columns=drop_cols).copy()
        out = transform_age(out, mode=self.age_mode)
        if self.use_physics_struct:
            out = add_physics_structural_features(out)
        return out

    def _encode_cats_fit(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        cat_cols = [c for c in out.columns if out[c].dtype == "object" or str(out[c].dtype) == "string" or str(out[c].dtype) == "str" or isinstance(out[c].dtype, pd.CategoricalDtype)]
        self.cat_categories_ = {}
        for c in cat_cols:
            cats = sorted(out[c].astype(str).unique().tolist())
            self.cat_categories_[c] = cats
            out[c] = pd.Categorical(out[c].astype(str), categories=cats)
        return out

    def _encode_cats_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c, cats in self.cat_categories_.items():
            out[c] = pd.Categorical(out[c].astype(str), categories=cats)
        return out

    def fit_transform(self, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
        df = self._base_transform(X_train)
        if self.use_spatial_context:
            self.spatial_enc_ = SpatialContextEncoder().fit(df)
            df = self.spatial_enc_.transform(df)
        if self.use_target_enc:
            self.target_enc_ = HierarchicalTargetEncoder(*self.te_m)
            te_df = self.target_enc_.fit_transform_oof(
                X_train, y_train, n_splits=self.inner_oof_folds, random_state=self.random_state
            )
            df = pd.concat([df, te_df], axis=1)
        df = self._encode_cats_fit(df)
        return df

    def transform(self, X_new: pd.DataFrame) -> pd.DataFrame:
        df = self._base_transform(X_new)
        if self.use_spatial_context:
            df = self.spatial_enc_.transform(df)
        if self.use_target_enc:
            te_df = self.target_enc_.transform(X_new)
            df = pd.concat([df, te_df], axis=1)
        df = self._encode_cats_transform(df)
        return df
