#!/usr/bin/env python3
"""Stage 3: leakage-safe at-risk classification with 15% intervention capacity."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
DOCS = ROOT / "docs"
MODELS = ROOT / "models"
for p in (TABLES, FIGURES, DOCS, MODELS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
CAPACITY = 0.15
POS_LABEL = "at_risk"
NEG_LABEL = "success"


def metrics_at_threshold(y_true, score, threshold):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "alert_count": int(pred.sum()),
        "alert_rate": float(pred.mean()),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, score)) if len(np.unique(score)) > 1 else float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, score)) if len(np.unique(score)) > 1 else 0.5,
        "accuracy": float(accuracy_score(y_true, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def capacity_threshold(score_val, capacity=CAPACITY):
    # Top `capacity` share by score. Quantile handles ties approximately.
    return float(np.quantile(score_val, 1.0 - capacity, method="higher"))


def build_preprocessor(numeric_features, count_features, categorical_features):
    numeric_count = [c for c in numeric_features if c in count_features]
    numeric_other = [c for c in numeric_features if c not in count_features]

    count_pipe = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    other_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = []
    if numeric_count:
        transformers.append(("num_count", count_pipe, numeric_count))
    if numeric_other:
        transformers.append(("num_other", other_pipe, numeric_other))
    if categorical_features:
        transformers.append(("cat", cat_pipe, categorical_features))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def transformed_names(preprocessor):
    return np.asarray(preprocessor.get_feature_names_out(), dtype=str)


def main() -> None:
    df = pd.read_csv(PROCESSED / "analysis_cohort.csv.gz")
    fd = pd.read_csv(TABLES / "feature_dictionary.csv")
    split = pd.read_csv(TABLES / "split_assignment.csv")

    # Validate the sealed split file against the cohort before modelling.
    cohort_ids = set(df["id_student"])
    if set(split["id_student"]) != cohort_ids:
        raise ValueError("split_assignment does not cover exactly the cohort students")
    overlap = (
        set(split.loc[split.split == "train", "id_student"])
        & set(split.loc[split.split == "validation", "id_student"])
    ) | (
        set(split.loc[split.split == "train", "id_student"])
        & set(split.loc[split.split == "test", "id_student"])
    ) | (
        set(split.loc[split.split == "validation", "id_student"])
        & set(split.loc[split.split == "test", "id_student"])
    )
    if overlap:
        raise ValueError("split_assignment contains student leakage")

    num_features = fd[fd["dtype"] == "numeric"].query("used_in_classification == 1")["feature"].tolist()
    cat_features = fd[fd["dtype"] == "categorical"].query("used_in_classification == 1")["feature"].tolist()
    num_features = [c for c in num_features if c in df.columns]
    cat_features = [c for c in cat_features if c in df.columns]
    if not num_features:
        raise ValueError("No numeric features")
    count_features = set(fd[fd["transform"].str.contains("log1p", na=False)]["feature"])

    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "validation"].reset_index(drop=True)
    # Test remains unread until model and thresholds are frozen.

    X_train = train[num_features + cat_features].copy()
    y_train = train["at_risk"].astype(int).to_numpy()
    X_val = val[num_features + cat_features].copy()
    y_val = val["at_risk"].astype(int).to_numpy()

    preprocessor = build_preprocessor(num_features, count_features, cat_features)
    Xt_train = preprocessor.fit_transform(X_train)
    Xt_val = preprocessor.transform(X_val)
    feat_names = transformed_names(preprocessor)
    if Xt_train.shape[1] != len(feat_names):
        raise ValueError("Transformed feature name mismatch")

    models: dict[str, object] = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=350, max_depth=18, min_samples_leaf=4,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
        ),
    }

    fitted: dict[str, object] = {}
    scores_val: dict[str, np.ndarray] = {}
    global_cv_rows = []

    for name, model in models.items():
        model.fit(Xt_train, y_train)
        fitted[name] = model
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(Xt_val)[:, 1]
        else:
            score = np.zeros(len(y_val), dtype=float)
        scores_val[name] = score
        if name == "majority_baseline":
            threshold = 0.5
        else:
            threshold = capacity_threshold(score)
        row = {"model": name, "split": "validation", "capacity": "15% (baseline: default)" if name == "majority_baseline" else 0.15}
        row.update(metrics_at_threshold(y_val, score, threshold))
        global_cv_rows.append(row)

    # Lightweight RF validation search. No test data is touched.
    rf_grid = [
        {"n_estimators": 350, "max_depth": 18, "min_samples_leaf": 4},
        {"n_estimators": 350, "max_depth": None, "min_samples_leaf": 4},
        {"n_estimators": 350, "max_depth": 14, "min_samples_leaf": 8},
    ]
    rf_results = []
    for params in rf_grid:
        candidate = RandomForestClassifier(
            **params, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
        )
        candidate.fit(Xt_train, y_train)
        score = candidate.predict_proba(Xt_val)[:, 1]
        rf_results.append({
            **params,
            "val_pr_auc": float(average_precision_score(y_val, score)),
        })
    rf_results_df = pd.DataFrame(rf_results).sort_values("val_pr_auc", ascending=False)
    rf_results_df.to_csv(TABLES / "stage3_rf_validation_grid.csv", index=False)
    best_rf_params = rf_results_df.iloc[0][["n_estimators", "max_depth", "min_samples_leaf"]].to_dict()
    best_rf_params["n_estimators"] = int(best_rf_params["n_estimators"])
    best_rf_params["min_samples_leaf"] = int(best_rf_params["min_samples_leaf"])
    if pd.isna(best_rf_params["max_depth"]):
        best_rf_params["max_depth"] = None
    else:
        best_rf_params["max_depth"] = int(best_rf_params["max_depth"])

    if best_rf_params != {"n_estimators": 350, "max_depth": 18, "min_samples_leaf": 4}:
        rf = RandomForestClassifier(
            **best_rf_params, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1,
        )
        rf.fit(Xt_train, y_train)
        fitted["random_forest"] = rf
        scores_val["random_forest"] = rf.predict_proba(Xt_val)[:, 1]
        # Replace the RF validation row.
        global_cv_rows = [r for r in global_cv_rows if r["model"] != "random_forest"]
        row = {"model": "random_forest", "split": "validation", "capacity": 0.15}
        row.update(metrics_at_threshold(y_val, scores_val["random_forest"], capacity_threshold(scores_val["random_forest"])))
        global_cv_rows.append(row)

    # Freeze model and threshold using validation PR-AUC.
    val_metrics = pd.DataFrame(global_cv_rows)
    model_candidates = val_metrics[val_metrics.model != "majority_baseline"]
    ranked = model_candidates.sort_values(["pr_auc", "f1"], ascending=False).reset_index(drop=True)
    selected_model_name = str(ranked.iloc[0]["model"])
    thresholds = {
        name: (0.5 if name == "majority_baseline" else capacity_threshold(score))
        for name, score in scores_val.items()
    }

    # SAVE MODEL ARTEFACTS BEFORE TEST ACCESS.
    joblib.dump({
        "preprocessor": preprocessor,
        "models": fitted,
        "thresholds": thresholds,
        "selected_model": selected_model_name,
        "features": num_features + cat_features,
        "numeric_features": num_features,
        "categorical_features": cat_features,
    }, MODELS / "stage3_classifier_bundle.joblib")

    # ------------------------------------------------------------------
    # TEST SET: final single evaluation only, after the bundle is frozen.
    # ------------------------------------------------------------------
    test = df[df["split"] == "test"].reset_index(drop=True)
    X_test = test[num_features + cat_features].copy()
    y_test = test["at_risk"].astype(int).to_numpy()
    Xt_test = preprocessor.transform(X_test)

    all_rows = []
    scores_test: dict[str, np.ndarray] = {}
    for name, model in fitted.items():
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(Xt_test)[:, 1]
        else:
            score = np.zeros(len(y_test), dtype=float)
        scores_test[name] = score
        threshold = thresholds[name]
        for split_name, y, s in [("validation", y_val, scores_val[name]), ("test", y_test, score)]:
            row = {"model": name, "split": split_name, "capacity": 0.15 if name != "majority_baseline" else "default"}
            row.update(metrics_at_threshold(y, s, threshold))
            all_rows.append(row)
    metrics = pd.DataFrame(all_rows)
    metrics["selected_model"] = (metrics["model"] == selected_model_name).astype(int)
    metrics["service_capacity"] = CAPACITY
    metrics = metrics.sort_values(["split", "model"]).reset_index(drop=True)
    metrics.to_csv(TABLES / "metrics.csv", index=False)

    # Confusion matrix and PR curve for the selected model.
    sel_score_test = scores_test[selected_model_name]
    sel_threshold = thresholds[selected_model_name]
    sel_pred_test = (sel_score_test >= sel_threshold).astype(int)
    cm = confusion_matrix(y_test, sel_pred_test, labels=[0, 1])
    plt.figure(figsize=(7.2, 6))
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False,
                xticklabels=[NEG_LABEL, POS_LABEL], yticklabels=[NEG_LABEL, POS_LABEL])
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title(f"Confusion matrix: {selected_model_name} at top-15% capacity\nTest set (n={len(y_test):,})")
    plt.tight_layout()
    plt.savefig(FIGURES / "confusion_matrix.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8.5, 6.5))
    for name in ["logistic_regression", "random_forest"]:
        for split_name, y, s, style in [
            ("validation", y_val, scores_val[name], "--"),
            ("test", y_test, scores_test[name], "-"),
        ]:
            precision, recall, _ = precision_recall_curve(y, s)
            ap = average_precision_score(y, s)
            plt.plot(recall, precision, linestyle=style,
                     label=f"{name} {split_name} (AP={ap:.3f})")
    prevalence = float(y_test.mean())
    plt.axhline(prevalence, color="#667085", linestyle=":", label=f"Test prevalence={prevalence:.3f}")
    plt.xlabel("Recall (at-risk)")
    plt.ylabel("Precision (at-risk)")
    plt.title("Precision-recall curves for at-risk prediction")
    plt.ylim(0, 1.02)
    plt.xlim(0, 1.02)
    plt.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(FIGURES / "pr_curve.png", dpi=180)
    plt.close()

    # Feature importance for selected model.
    selected = fitted[selected_model_name]
    importance = None
    if selected_model_name == "logistic_regression":
        importance = pd.DataFrame({
            "transformed_feature": feat_names,
            "importance": selected.coef_[0],
            "importance_type": "logistic_coefficient",
        })
        importance["abs_importance"] = importance["importance"].abs()
    elif selected_model_name == "random_forest":
        importance = pd.DataFrame({
            "transformed_feature": feat_names,
            "importance": selected.feature_importances_,
            "importance_type": "random_forest_impurity",
        })
        importance["abs_importance"] = importance["importance"]
    if importance is None:
        raise RuntimeError("Selected model has no supported feature importance")
    importance = importance.sort_values("abs_importance", ascending=False).reset_index(drop=True)
    importance.to_csv(TABLES / "feature_importance.csv", index=False)

    # Top features chart.
    plot_top = importance.head(20).sort_values("abs_importance")
    plt.figure(figsize=(10, 7))
    plt.barh(plot_top["transformed_feature"], plot_top["abs_importance"], color="#0F766E")
    plt.xlabel("Absolute importance")
    plt.title(f"Top 20 features: {selected_model_name}")
    plt.tight_layout()
    plt.savefig(FIGURES / "feature_importance.png", dpi=180)
    plt.close()

    # Error analysis on test, selected model only.
    err = test[["code_module", "code_presentation", "id_student", "final_result", "at_risk",
                "vle_total_clicks", "vle_active_days", "vle_distinct_sites",
                "assessment_submitted_count", "assessment_mean_score",
                "has_vle_activity", "has_assessment_by_day28", "no_activity_by_day28"]].copy()
    err["predicted_score"] = sel_score_test
    err["predicted_at_risk"] = sel_pred_test
    err["error_type"] = np.select(
        [(err["at_risk"] == 1) & (err["predicted_at_risk"] == 0),
         (err["at_risk"] == 0) & (err["predicted_at_risk"] == 1)],
        ["false_negative", "false_positive"], default="correct"
    )
    err.sort_values(["error_type", "predicted_score"], ascending=[True, False]).to_csv(
        TABLES / "error_analysis.csv", index=False
    )

    # Subgroup metrics: module and engagement status.
    subgroup_rows = []
    for dim, values in [("code_module", sorted(test["code_module"].unique())),
                        ("engagement_status", ["engaged_only", "no_activity_only"])]:
        for value in values:
            if dim == "engagement_status":
                if value == "engaged_only":
                    mask = (test["has_vle_activity"] == 1) | (test["has_assessment_by_day28"] == 1)
                else:
                    mask = test["no_activity_by_day28"] == 1
            else:
                mask = test[dim] == value
            y = y_test[mask.to_numpy()]
            s = sel_score_test[mask.to_numpy()]
            if len(y) == 0 or len(np.unique(y)) < 2:
                continue
            row = {"dimension": dim, "value": value}
            row.update(metrics_at_threshold(y, s, sel_threshold))
            subgroup_rows.append(row)
    subgroups = pd.DataFrame(subgroup_rows)
    subgroups.to_csv(TABLES / "subgroup_metrics.csv", index=False)

    # Secondary policy check: reserve the 15% capacity for students who started
    # the course (VLE activity or an in-window assessment). This avoids spending
    # the whole intervention budget on the separate "never started" pathway.
    engaged_val_mask = ((val["has_vle_activity"] == 1) | (val["has_assessment_by_day28"] == 1)).to_numpy()
    engaged_test_mask = ((test["has_vle_activity"] == 1) | (test["has_assessment_by_day28"] == 1)).to_numpy()
    engaged_threshold = capacity_threshold(scores_val[selected_model_name][engaged_val_mask])
    engaged_row = {"model": selected_model_name, "policy": "engaged_students_top15", "threshold": engaged_threshold}
    engaged_row.update(metrics_at_threshold(y_test[engaged_test_mask], sel_score_test[engaged_test_mask], engaged_threshold))

    # F1-optimal threshold on validation among engaged students, reported as an alternative.
    engaged_precision, engaged_recall, engaged_pr_thresholds = precision_recall_curve(
        y_val[engaged_val_mask], scores_val[selected_model_name][engaged_val_mask]
    )
    engaged_f1s = np.divide(
        2 * engaged_precision[:-1] * engaged_recall[:-1],
        engaged_precision[:-1] + engaged_recall[:-1],
        out=np.zeros_like(engaged_precision[:-1]),
        where=(engaged_precision[:-1] + engaged_recall[:-1]) > 0,
    )
    engaged_f1_threshold = float(engaged_pr_thresholds[int(np.argmax(engaged_f1s))])
    engaged_f1_row = {"model": selected_model_name, "policy": "engaged_students_val_f1", "threshold": engaged_f1_threshold}
    engaged_f1_row.update(metrics_at_threshold(y_test[engaged_test_mask], sel_score_test[engaged_test_mask], engaged_f1_threshold))
    engaged_df = pd.DataFrame([engaged_row, engaged_f1_row])
    engaged_df.to_csv(TABLES / "stage3_engaged_capacity.csv", index=False)

    # Directly quantify how much the Random Forest relies on score level versus
    # the "score missing" indicator for students who submitted early.
    feat_importance = pd.DataFrame({
        "feature": feat_names,
        "importance": fitted["random_forest"].feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    score_like = feat_importance[feat_importance.feature.isin([
        "assessment_mean_score", "assessment_min_score", "assessment_max_score",
        "assessment_fail_rate",
    ])]["importance"].sum()
    score_missing_indicator = feat_importance[
        feat_importance.feature.str.startswith("missingindicator_assessment_")
    ]["importance"].sum()
    score_vs_missing = pd.DataFrame([{
        "score_level_importance_sum": float(score_like),
        "score_missing_indicator_importance_sum": float(score_missing_indicator),
        "score_to_missing_ratio": float(score_like / score_missing_indicator) if score_missing_indicator else np.nan,
        "note": "RF impurity importance; missing indicators are several separate columns; score and missingness are correlated",
    }])
    score_vs_missing.to_csv(TABLES / "stage3_score_vs_missing_importance.csv", index=False)

    # Model card.
    test_sel = metrics[(metrics.model == selected_model_name) & (metrics.split == "test")].iloc[0]
    val_sel = metrics[(metrics.model == selected_model_name) & (metrics.split == "validation")].iloc[0]
    model_card = f"""# Model Card: Day-28 Student Risk Classifier | 第 28 天学生风险模型卡

**Project / 项目:** Who falls behind? Early warning from learning-platform behaviour  
**Selected model / 选定模型:** `{selected_model_name}`  
**Prediction cut-off / 预测时点:** end of relative day 27  
**Positive class / 正类:** `at_risk` = Fail or Withdrawn  
**Negative class / 负类:** `success` = Pass or Distinction

## Intended use | 预期用途

Support human review and prioritise outreach for students who may need help. It is not an automatic penalty, registration decision or student label.

用于辅助人工复核和安排支持，不用于自动处罚、注册决定或给学生贴标签。

## Training | 训练

- Train: {len(train):,} rows / {train['id_student'].nunique():,} students
- Validation: {len(val):,} rows / {val['id_student'].nunique():,} students
- Test: sealed until model and thresholds were frozen
- Student overlap across splits: 0
- Numeric base features: {len(num_features)}
- Categorical base features: {len(cat_features)}
- Transformations fitted on training data only: median imputation + missing indicators, log1p for counts, StandardScaler, one-hot encoding

## Validation | 验证集

- Threshold chosen for **top 15% intervention capacity**
- Precision: **{val_sel['precision']:.4f}**
- Recall: **{val_sel['recall']:.4f}**
- F1: **{val_sel['f1']:.4f}**
- PR-AUC: **{val_sel['pr_auc']:.4f}**
- Alerts: **{int(val_sel['alert_count']):,} / {int(val_sel['n']):,} ({val_sel['alert_rate']:.2%})**

## Final test evaluation | 最终测试集评估

- Precision: **{test_sel['precision']:.4f}**
- Recall: **{test_sel['recall']:.4f}**
- F1: **{test_sel['f1']:.4f}**
- PR-AUC: **{test_sel['pr_auc']:.4f}**
- ROC-AUC: **{test_sel['roc_auc']:.4f}**
- Accuracy: **{test_sel['accuracy']:.4f}**
- Alerts: **{int(test_sel['alert_count']):,} / {int(test_sel['n']):,} ({test_sel['alert_rate']:.2%})**
- Confusion matrix: TN={int(test_sel['tn']):,}, FP={int(test_sel['fp']):,}, FN={int(test_sel['fn']):,}, TP={int(test_sel['tp']):,}

## Engagement-sensitive check | 已开始学习学生检查

When the 15% capacity is reserved for students with VLE activity or an in-window assessment, a separate threshold of **{engaged_threshold:.4f}** yields test precision **{engaged_row['precision']:.4f}**, recall **{engaged_row['recall']:.4f}**, F1 **{engaged_row['f1']:.4f}** and PR-AUC **{engaged_row['pr_auc']:.4f}** on the **{int(engaged_row['n']):,}** engaged test records. This is a secondary policy scenario, not the primary headline metric.

如果把 15% 干预容量保留给有 VLE 活动或第 28 天前提交作业的学生，单独阈值为 **{engaged_threshold:.4f}**，在 **{int(engaged_row['n']):,}** 条已开始学习测试记录上，Precision **{engaged_row['precision']:.4f}**、Recall **{engaged_row['recall']:.4f}**、F1 **{engaged_row['f1']:.4f}**、PR-AUC **{engaged_row['pr_auc']:.4f}**。这是次要政策情景，不是主结果。

A second sensitivity policy maximizes F1 on the validation engaged subset. Its threshold is **{engaged_f1_threshold:.4f}**. On the same **{int(engaged_f1_row['n']):,}** engaged test records, it achieves Precision **{engaged_f1_row['precision']:.4f}**, Recall **{engaged_f1_row['recall']:.4f}** and F1 **{engaged_f1_row['f1']:.4f}**. This shows the trade-off when the goal is balanced engagement outreach rather than top-15% triage.

第二个敏感性策略在验证集的已开始学习学生上最大化 F1，阈值为 **{engaged_f1_threshold:.4f}**。在同样的 **{int(engaged_f1_row['n']):,}** 条已开始学习测试记录上，Precision **{engaged_f1_row['precision']:.4f}**、Recall **{engaged_f1_row['recall']:.4f}**、F1 **{engaged_f1_row['f1']:.4f}**。这说明若目标是平衡的已参与学生外联，指标取舍会不同。

## Why these models | 模型选择

The course plan requires a majority baseline, Logistic Regression and Random Forest. Logistic Regression provides a transparent linear benchmark. Random Forest captures nonlinearities and interactions. The model with the highest validation PR-AUC was selected before the test set was opened. The test set was not used for model selection or threshold choice. If the validation PR-AUC values are nearly tied, both models should be reported and the simpler model can be presented as a practical alternative; this card does not silently replace the pre-specified selection rule.

课程要求使用 Majority baseline、Logistic Regression 和 Random Forest。逻辑回归提供透明的线性基线；随机森林捕捉非线性和交互。测试集打开前，按验证集 PR-AUC 选择最高者；测试集没有参与模型选择或阈值选择。若两个模型验证集 PR-AUC 很接近，报告中会同时展示两者，并可把较简单的模型作为实际备选，但不会悄悄替换预先确定的选模规则。

## Main limitations | 主要局限

1. The model predicts on a fixed 28-day window; later behaviour is excluded.
2. Absence of VLE or assessment activity is highly predictive. The model may mostly separate non-starters from active students, so the engaged-only subgroup metrics must be reported alongside overall metrics.
3. OULAD comes from one university and 2013-2014 presentations; external validity is limited.
4. Associations and predictions do not prove that an intervention changes outcomes.
5. RF impurity importance is not a causal effect and can favour continuous/high-cardinality features.

## Artefacts | 文件

- `outputs/tables/metrics.csv`
- `outputs/figures/confusion_matrix.png`
- `outputs/tables/feature_importance.csv`
- `outputs/tables/subgroup_metrics.csv`
- `outputs/tables/error_analysis.csv`
- `outputs/tables/stage3_engaged_capacity.csv`
- `models/stage3_classifier_bundle.joblib`

"""
    (DOCS / "model_card.md").write_text(model_card, encoding="utf-8")

    print(json.dumps({
        "selected_model": selected_model_name,
        "thresholds": thresholds,
        "best_rf_params": best_rf_params,
        "validation": val_sel.to_dict(),
        "test": test_sel.to_dict(),
        "metrics": metrics.to_dict(orient="records"),
        "subgroups": subgroup_rows,
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
