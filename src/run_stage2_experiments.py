"""Run all Stage 2 experiments (Leakage, Smoothing, age=995 Slice Analysis, 5-Fold Ablation)
and save exact metrics to figures/02_fe/stage2_results.json.
"""
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    CAT_BASE_COLS,
    EarthquakeFeaturePipeline,
    HierarchicalTargetEncoder,
    transform_age,
)
from src.metrics import evaluate_predictions, get_cv_splits
from src.utils import FIGURES_DIR, load_raw_data

OUT_DIR = FIGURES_DIR / "02_fe"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_exp1_leakage_and_smoothing(train: pd.DataFrame, y: pd.Series):
    print("\n=== [EXP 2.1] Data Leakage & Hierarchical Smoothing (80/20 Dev/Hidden-Test) ===", flush=True)
    X_dev, X_hid, y_dev, y_hid = train_test_split(train, y, test_size=0.2, stratify=y, random_state=42)
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    # Identify small/unseen geo3 slice in hidden test (count <= 10 in X_dev)
    g3_dev_cnt = X_dev["geo_level_3_id"].value_counts()
    hid_g3_cnt = X_hid["geo_level_3_id"].map(g3_dev_cnt).fillna(0).values
    small_slice_mask = hid_g3_cnt <= 10

    base_pipe = EarthquakeFeaturePipeline(
        age_mode="indicator_nan",
        use_physics_struct=False,
        use_spatial_context=False,
        use_target_enc=False,
    )
    Xd_base = base_pipe.fit_transform(X_dev, y_dev)
    Xh_base = base_pipe.transform(X_hid)

    lgb_params = dict(
        objective="multiclass",
        num_class=3,
        n_estimators=250,
        learning_rate=0.08,
        num_leaves=63,
        subsample_for_bin=100000,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    def _eval(mode: str, m1: float = 10.0, m2: float = 15.0, m3: float = 30.0):
        oof_p = np.zeros((len(X_dev), 3))
        hid_p = np.zeros((len(X_hid), 3))

        if mode == "naive_leaky":
            te_leak = HierarchicalTargetEncoder(m1=0.0, m2=0.0, m3=0.0).fit(X_dev, y_dev)
            Xd_all = pd.concat([Xd_base, te_leak.transform(X_dev)], axis=1)
            Xh_all = pd.concat([Xh_base, te_leak.transform(X_hid)], axis=1)
            for tr, va in skf3.split(Xd_all, y_dev):
                clf = lgb.LGBMClassifier(**lgb_params)
                clf.fit(Xd_all.iloc[tr], y_dev.iloc[tr] - 1)
                oof_p[va] = clf.predict_proba(Xd_all.iloc[va])
                hid_p += clf.predict_proba(Xh_all) / 3.0
        else:
            for tr, va in skf3.split(Xd_base, y_dev):
                if mode == "raw":
                    Xtr, Xva, Xh_cur = Xd_base.iloc[tr], Xd_base.iloc[va], Xh_base
                else:
                    te = HierarchicalTargetEncoder(m1=m1, m2=m2, m3=m3)
                    te_tr = te.fit_transform_oof(X_dev.iloc[tr], y_dev.iloc[tr], n_splits=5, random_state=42)
                    te_va = te.transform(X_dev.iloc[va])
                    te_h = te.transform(X_hid)
                    Xtr = pd.concat([Xd_base.iloc[tr], te_tr], axis=1)
                    Xva = pd.concat([Xd_base.iloc[va], te_va], axis=1)
                    Xh_cur = pd.concat([Xh_base, te_h], axis=1)
                clf = lgb.LGBMClassifier(**lgb_params)
                clf.fit(Xtr, y_dev.iloc[tr] - 1)
                oof_p[va] = clf.predict_proba(Xva)
                hid_p += clf.predict_proba(Xh_cur) / 3.0

        m_cv = evaluate_predictions(y_dev, oof_p.argmax(axis=1) + 1, oof_p)
        m_hid = evaluate_predictions(y_hid, hid_p.argmax(axis=1) + 1, hid_p)
        m_small = evaluate_predictions(
            y_hid.values[small_slice_mask],
            hid_p[small_slice_mask].argmax(axis=1) + 1,
            hid_p[small_slice_mask],
        )
        return {"cv": m_cv, "hid": m_hid, "hid_small_geo3": m_small}

    comparison = []
    for label, mode, m1, m2, m3 in [
        ("Raw Geo IDs (No TE)", "raw", 0, 0, 0),
        ("Naive Full-Train TE (LEAKY)", "naive_leaky", 0, 0, 0),
        ("OOF TE (No Smooth, m=0)", "oof", 0, 0, 0),
        ("OOF Hierarchical EB (m3=30)", "oof", 10, 15, 30),
    ]:
        r = _eval(mode, m1, m2, m3)
        r["label"] = label
        comparison.append(r)
        print(
            f"  {label:30s} | CV F1={r['cv']['micro_f1']:.4f} LL={r['cv']['log_loss']:.4f} | "
            f"Hid F1={r['hid']['micro_f1']:.4f} LL={r['hid']['log_loss']:.4f} | "
            f"SmallGeo3 LL={r['hid_small_geo3']['log_loss']:.4f}",
            flush=True,
        )

    sweep = []
    for m3 in [0.0, 2.0, 5.0, 15.0, 30.0, 60.0, 150.0]:
        r = _eval("oof", 10.0, 15.0, m3)
        r["m3"] = m3
        sweep.append(r)
        print(
            f"  Sweep m3={m3:5.1f} | CV F1={r['cv']['micro_f1']:.4f} LL={r['cv']['log_loss']:.4f} | "
            f"Hid F1={r['hid']['micro_f1']:.4f} LL={r['hid']['log_loss']:.4f} | "
            f"SmallGeo3 LL={r['hid_small_geo3']['log_loss']:.4f}",
            flush=True,
        )

    return {
        "n_small_slice": int(small_slice_mask.sum()),
        "comparison": comparison,
        "smoothing_sweep": sweep,
    }


def run_exp2_age_995_slice(train: pd.DataFrame, y: pd.Series):
    print("\n=== [EXP 2.2] Deep-Dive age == 995 (Global vs Slice on Linear & Tree) ===", flush=True)
    X_tr, X_va, y_tr, y_va = train_test_split(train, y, test_size=0.2, stratify=y, random_state=42)
    mask_995 = (X_va["age"] == 995).values
    print(f"  Validation age==995 slice size: {mask_995.sum()} samples", flush=True)

    results = {"n_val_995": int(mask_995.sum()), "logistic": [], "lightgbm": []}

    num_cols_base = ["count_floors_pre_eq", "age", "area_percentage", "height_percentage", "count_families"]
    bin_cols = [c for c in train.columns if c.startswith("has_")]
    cat_cols = CAT_BASE_COLS + ["geo_level_1_id"]

    for mode in ["raw", "clip_200", "indicator_nan"]:
        df_tr = transform_age(X_tr, mode=mode)
        df_va = transform_age(X_va, mode=mode)

        # --- Logistic Regression ---
        num_cols = num_cols_base.copy()
        extra_bin = bin_cols + (["is_age_995"] if mode == "indicator_nan" else [])

        pre = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                    num_cols,
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                ("bin", "passthrough", extra_bin),
            ]
        )
        clf_lr = Pipeline(
            [
                ("pre", pre),
                ("lr", LogisticRegression(max_iter=300, C=1.0, random_state=42)),
            ]
        )
        clf_lr.fit(df_tr, y_tr)
        p_lr = clf_lr.predict_proba(df_va)
        pred_lr = p_lr.argmax(axis=1) + 1

        # Extract age standardized coefficient for Grade 1 vs Grade 3 & max Z-score of age=995
        lr_model = clf_lr.named_steps["lr"]
        age_idx = num_cols.index("age")
        age_coef_g1 = float(lr_model.coef_[0, age_idx])
        age_coef_g3 = float(lr_model.coef_[2, age_idx])
        scaler = clf_lr.named_steps["pre"].named_transformers_["num"].named_steps["sc"]
        z_995 = float((995.0 - scaler.mean_[age_idx]) / scaler.scale_[age_idx]) if mode == "raw" else (
            float((200.0 - scaler.mean_[age_idx]) / scaler.scale_[age_idx]) if mode == "clip_200" else 0.0
        )

        m_all_lr = evaluate_predictions(y_va, pred_lr, p_lr)
        m_995_lr = evaluate_predictions(y_va.values[mask_995], pred_lr[mask_995], p_lr[mask_995])
        pred_g1_rate_995 = float((pred_lr[mask_995] == 1).mean())
        true_g1_rate_995 = float((y_va.values[mask_995] == 1).mean())

        results["logistic"].append(
            {
                "mode": mode,
                "global": m_all_lr,
                "slice_995": m_995_lr,
                "age_coef_g1": age_coef_g1,
                "age_coef_g3": age_coef_g3,
                "z_value_of_995": z_995,
                "pred_g1_rate_995": pred_g1_rate_995,
                "true_g1_rate_995": true_g1_rate_995,
            }
        )
        print(
            f"  [LogReg  | {mode:13s}] Global F1={m_all_lr['micro_f1']:.4f} | "
            f"Slice995 F1={m_995_lr['micro_f1']:.4f} LL={m_995_lr['log_loss']:.4f} "
            f"PredG1={pred_g1_rate_995*100:.1f}% (True={true_g1_rate_995*100:.1f}%) z995={z_995:.2f}",
            flush=True,
        )

        # --- LightGBM ---
        pipe_tr = EarthquakeFeaturePipeline(
            age_mode=mode, use_physics_struct=False, use_spatial_context=False, use_target_enc=False
        )
        Xtr_lgb = pipe_tr.fit_transform(X_tr, y_tr)
        Xva_lgb = pipe_tr.transform(X_va)
        clf_lgb = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=250,
            learning_rate=0.08,
            num_leaves=63,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        clf_lgb.fit(Xtr_lgb, y_tr - 1)
        p_lgb = clf_lgb.predict_proba(Xva_lgb)
        pred_lgb = p_lgb.argmax(axis=1) + 1
        m_all_lgb = evaluate_predictions(y_va, pred_lgb, p_lgb)
        m_995_lgb = evaluate_predictions(y_va.values[mask_995], pred_lgb[mask_995], p_lgb[mask_995])
        results["lightgbm"].append(
            {
                "mode": mode,
                "global": m_all_lgb,
                "slice_995": m_995_lgb,
                "pred_g1_rate_995": float((pred_lgb[mask_995] == 1).mean()),
                "true_g1_rate_995": true_g1_rate_995,
            }
        )
        print(
            f"  [LightGBM| {mode:13s}] Global F1={m_all_lgb['micro_f1']:.4f} | "
            f"Slice995 F1={m_995_lgb['micro_f1']:.4f} LL={m_995_lgb['log_loss']:.4f} "
            f"PredG1={(pred_lgb[mask_995]==1).mean()*100:.1f}%",
            flush=True,
        )
    return results


def run_exp3_ablation_5fold(train: pd.DataFrame, y: pd.Series):
    print("\n=== [EXP 2.3] Full 5-Fold Stratified CV Ablation Study (N=260,601) ===", flush=True)
    splits = get_cv_splits(y, n_splits=5, random_state=42)

    lgb_params = dict(
        objective="multiclass",
        num_class=3,
        n_estimators=350,
        learning_rate=0.08,
        num_leaves=63,
        subsample_for_bin=120000,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    configs = [
        ("S0: Raw Baseline (38 features)", dict(age_mode="raw", use_physics_struct=False, use_spatial_context=False, use_target_enc=False), False),
        ("S1: + Fix age=995 (indicator+NaN)", dict(age_mode="indicator_nan", use_physics_struct=False, use_spatial_context=False, use_target_enc=False), False),
        ("S2: + Physics & Structural FE", dict(age_mode="indicator_nan", use_physics_struct=True, use_spatial_context=False, use_target_enc=False), False),
        ("S3: + Spatial Context (X-only Aggs)", dict(age_mode="indicator_nan", use_physics_struct=True, use_spatial_context=True, use_target_enc=False), False),
        ("S4: + Hierarchical OOF Target Enc", dict(age_mode="indicator_nan", use_physics_struct=True, use_spatial_context=True, use_target_enc=True, te_m=(10.0, 15.0, 30.0)), False),
        ("S4b: Full FE (Drop Raw Geo IDs)", dict(age_mode="indicator_nan", use_physics_struct=True, use_spatial_context=True, use_target_enc=True, te_m=(10.0, 15.0, 30.0)), True),
    ]

    ablation_results = []
    for name, kw, drop_raw_geo in configs:
        t0 = time.time()
        oof_proba = np.zeros((len(train), 3), dtype=np.float64)
        n_features = 0
        for fold, (tr_idx, va_idx) in enumerate(splits):
            pipe = EarthquakeFeaturePipeline(**kw)
            Xtr = pipe.fit_transform(train.iloc[tr_idx], y.iloc[tr_idx])
            Xva = pipe.transform(train.iloc[va_idx])
            if drop_raw_geo:
                Xtr = Xtr.drop(columns=["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"])
                Xva = Xva.drop(columns=["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"])
            n_features = Xtr.shape[1]
            clf = lgb.LGBMClassifier(**lgb_params)
            clf.fit(Xtr, y.iloc[tr_idx] - 1)
            oof_proba[va_idx] = clf.predict_proba(Xva)

        metrics = evaluate_predictions(y, oof_proba.argmax(axis=1) + 1, oof_proba)
        elapsed = time.time() - t0
        ablation_results.append(
            {
                "step": name,
                "n_features": n_features,
                "metrics": metrics,
                "elapsed_sec": round(elapsed, 1),
            }
        )
        print(
            f"  {name:37s} | cols={n_features:2d} | MicroF1={metrics['micro_f1']:.4f} "
            f"MacroF1={metrics['macro_f1']:.4f} QWK={metrics['qwk']:.4f} "
            f"LogLoss={metrics['log_loss']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    return ablation_results


def main():
    t_start = time.time()
    train = load_raw_data(include_test=False)
    y = train["damage_grade"]

    out = {
        "exp1_leakage_smoothing": run_exp1_leakage_and_smoothing(train, y),
        "exp2_age_995": run_exp2_age_995_slice(train, y),
        "exp3_ablation_5fold": run_exp3_ablation_5fold(train, y),
    }

    out_file = OUT_DIR / "stage2_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nAll Stage 2 experiments saved to {out_file} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
