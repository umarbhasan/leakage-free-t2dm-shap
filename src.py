# !pip install optuna shap catboost imbalanced-learn -q

# =============================================================================
# SECTION 0 - IMPORTS & GLOBAL CONFIGURATION
# =============================================================================

import os, sys, time, warnings, logging, json, traceback
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd
import scipy.stats as stats

import matplotlib
matplotlib.use("Agg")                          # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns

from sklearn.model_selection import (
    StratifiedKFold, StratifiedShuffleSplit,
    cross_val_predict, cross_validate
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.calibration import calibration_curve
from sklearn.linear_model  import LogisticRegression, Perceptron
from sklearn.naive_bayes   import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm            import SVC, LinearSVC
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, StackingClassifier
)

import xgboost  as xgb
import lightgbm as lgb
import catboost as cb

import optuna
from optuna.samplers import TPESampler
optuna.logging.set_verbosity(optuna.logging.WARNING)

from imblearn.over_sampling   import SMOTE
from imblearn.pipeline        import Pipeline as ImbPipeline

import shap
import joblib

warnings.filterwarnings("ignore")
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger("t2dm")

# -- reproducibility ----------------------------------------------------------
SEED = 42
np.random.seed(SEED)

# -- paths --------------------------------------------------------------------
_CANDIDATES = [
    "/kaggle/input/datasets/umarhasannsu/t2dm-kau/Survey dataset 6 variable.csv",
]
DATA_PATH = next((p for p in _CANDIDATES if os.path.exists(p)), _CANDIDATES[-1])

WORK_DIR      = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUTPUT_DIR    = WORK_DIR / "t2dm_outputs"
CHECKPOINT_DIR = WORK_DIR / "t2dm_checkpoints"
FIGURES_DIR   = OUTPUT_DIR / "figures"
RESULTS_DIR   = OUTPUT_DIR / "results"

for _d in [OUTPUT_DIR, CHECKPOINT_DIR, FIGURES_DIR, RESULTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# -- figure style -------------------------------------------------------------
plt.rcParams.update({
    "font.family"       : "serif",
    "font.size"         : 11,
    "axes.titlesize"    : 13,
    "axes.labelsize"    : 12,
    "xtick.labelsize"   : 10,
    "ytick.labelsize"   : 10,
    "legend.fontsize"   : 10,
    "figure.dpi"        : 100,
    "savefig.dpi"       : 300,
    "savefig.bbox"      : "tight",
})

PALETTE = {
    "low_risk"  : "#2196F3",
    "high_risk" : "#F44336",
    "baseline"  : "#78909C",
    "xgb"       : "#FF7043",
    "lgb"       : "#66BB6A",
    "cat"       : "#AB47BC",
    "rf"        : "#42A5F5",
    "stack"     : "#EC407A",
}

# -- experiment hyper-parameters -----------------------------------------------
N_OPTUNA_TRIALS = 100
N_OUTER_FOLDS   = 5
N_INNER_FOLDS   = 5
SMOTE_K_NEIGHBOURS = 5           # corrected from 2020 paper's k=1 (leakage-free pipeline)
SMOTE_SAMPLING_STRATEGY = "auto" # oversample minority to match majority

FEATURES     = ["Region", "Gender", "BMI", "Diet", "BP", "Smoking"]
TARGET       = "Class"
CLASS_LABELS = {0: "Low Risk", 1: "High Risk"}

log.info("Seed=%d | Optuna trials=%d | Outer-CV=%d | Inner-CV=%d",
         SEED, N_OPTUNA_TRIALS, N_OUTER_FOLDS, N_INNER_FOLDS)
log.info("Data path: %s", DATA_PATH)


# =============================================================================
# SECTION 1 - UTILITY FUNCTIONS
# =============================================================================

def save_fig(fig: plt.Figure, name: str, subdir: str = "figures") -> Path:
    """Save a figure as PDF and PNG; return the PDF path."""
    base  = OUTPUT_DIR / subdir / name
    pdf_p = base.with_suffix(".pdf")
    png_p = base.with_suffix(".png")
    fig.savefig(pdf_p, format="pdf", dpi=300, bbox_inches="tight")
    fig.savefig(png_p, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved figure -> %s", pdf_p.name)
    return pdf_p


def ckpt_save(obj, name: str) -> None:
    path = CHECKPOINT_DIR / f"{name}.pkl"
    joblib.dump(obj, path)
    log.info("Checkpoint saved: %s", path.name)


def ckpt_load(name: str):
    path = CHECKPOINT_DIR / f"{name}.pkl"
    if path.exists():
        obj = joblib.load(path)
        log.info("Checkpoint loaded: %s", path.name)
        return obj
    return None


def metrics_dict(y_true, y_pred, y_prob) -> dict:
    """Compute the full metric suite used throughout the paper."""
    return dict(
        accuracy  = accuracy_score (y_true, y_pred),
        precision = precision_score(y_true, y_pred, zero_division=0),
        recall    = recall_score   (y_true, y_pred, zero_division=0),
        f1        = f1_score       (y_true, y_pred, zero_division=0),
        auc_roc   = roc_auc_score  (y_true, y_prob),
        auc_pr    = average_precision_score(y_true, y_prob),
        brier     = brier_score_loss(y_true, y_prob),
    )


# -- DeLong AUC test (Delong 1988) --------------------------------------------
def delong_test(y_true, prob_a, prob_b):
    """
    Two-sided DeLong test comparing AUC_A vs AUC_B.
    Returns (z_stat, p_value, auc_a, auc_b).
    Reference: DeLong et al. (1988) Biometrics 44:837-845.
    """
    def _auc_variance(y_true, prob):
        pos = prob[y_true == 1]
        neg = prob[y_true == 0]
        n1, n0 = len(pos), len(neg)

        # placement values
        psi_pos = np.array([np.mean(p > neg) + 0.5 * np.mean(p == neg) for p in pos])
        psi_neg = np.array([np.mean(p < pos) + 0.5 * np.mean(p == pos) for p in neg])

        auc = np.mean(psi_pos)
        var = (np.var(psi_pos, ddof=1) / n1 + np.var(psi_neg, ddof=1) / n0)
        return auc, var, psi_pos, psi_neg

    auc_a, var_a, psi_pos_a, psi_neg_a = _auc_variance(y_true, prob_a)
    auc_b, var_b, psi_pos_b, psi_neg_b = _auc_variance(y_true, prob_b)

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n1, n0 = pos_mask.sum(), neg_mask.sum()

    # covariance
    cov = (np.cov(psi_pos_a, psi_pos_b, ddof=1)[0, 1] / n1 +
           np.cov(psi_neg_a, psi_neg_b, ddof=1)[0, 1] / n0)

    se   = np.sqrt(var_a + var_b - 2 * cov)
    z    = (auc_a - auc_b) / (se + 1e-12)
    pval = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, pval, auc_a, auc_b


# =============================================================================
# SECTION 2 - DATA LOADING & EDA
# =============================================================================

def load_data() -> pd.DataFrame:
    cached = ckpt_load("raw_data")
    if cached is not None:
        return cached
    df = pd.read_csv(DATA_PATH)
    log.info("Dataset loaded: %d rows x %d cols", *df.shape)
    ckpt_save(df, "raw_data")
    return df


def run_eda(df: pd.DataFrame) -> None:
    """Generate EDA figures (class distribution, feature distributions, correlation)."""
    log.info("Running EDA ...")

    X = df[FEATURES]
    y = df[TARGET]

    # -- Figure EDA-1: class distribution -------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    counts = y.value_counts().sort_index()
    colours = [PALETTE["low_risk"], PALETTE["high_risk"]]

    axes[0].bar([CLASS_LABELS[i] for i in counts.index], counts.values,
                color=colours, edgecolor="white", linewidth=1.2)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 30, f"{v:,}\n({v/len(y)*100:.1f}%)",
                     ha="center", va="bottom", fontsize=10)
    axes[0].set_title("Class Distribution (Imbalanced)")
    axes[0].set_ylabel("Count")
    axes[0].set_ylim(0, counts.max() * 1.15)

    axes[1].pie(counts.values, labels=[CLASS_LABELS[i] for i in counts.index],
                colors=colours, autopct="%1.1f%%", startangle=140,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[1].set_title("Class Proportion")
    fig.suptitle("Saudi T2DM Dataset - Class Distribution", fontsize=14, fontweight="bold")
    save_fig(fig, "EDA1_class_distribution")

    # -- Figure EDA-2: feature distributions by class -------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for i, feat in enumerate(FEATURES):
        for cls, clr in zip([0, 1], colours):
            subset = X.loc[y == cls, feat]
            axes[i].hist(subset, bins=range(int(X[feat].min()),
                                            int(X[feat].max()) + 2),
                         alpha=0.6, color=clr, label=CLASS_LABELS[cls],
                         density=True, edgecolor="white")
        axes[i].set_title(feat)
        axes[i].set_xlabel("Encoded Value")
        axes[i].set_ylabel("Density")
        axes[i].legend()
    fig.suptitle("Feature Distributions by Class", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "EDA2_feature_distributions")

    # -- Figure EDA-3: correlation heatmap ------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df[FEATURES + [TARGET]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, ax=ax,
                annot_kws={"size": 9}, linewidths=0.5)
    ax.set_title("Pearson Correlation Matrix (Features + Target)", fontweight="bold")
    save_fig(fig, "EDA3_correlation_heatmap")

    log.info("EDA figures saved.")


# =============================================================================
# SECTION 3 - PREPROCESSING
# =============================================================================

def preprocess(df: pd.DataFrame):
    """
    Stratified 80/20 split (matching Syed & Khan 2020).
    Returns X_train, X_test, y_train, y_test (unscaled, SMOTE not yet applied).
    """
    cached = ckpt_load("preprocessed_split")
    if cached is not None:
        return cached

    X = df[FEATURES].values
    y = df[TARGET].values

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, test_idx = next(sss.split(X, y))
    result = X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    log.info("Train: %d  Test: %d  |  Positive rate train=%.3f  test=%.3f",
             len(train_idx), len(test_idx),
             y[train_idx].mean(), y[test_idx].mean())

    ckpt_save(result, "preprocessed_split")
    return result


# =============================================================================
# SECTION 4 - BASELINE REPRODUCTION (Syed & Khan 2020 - 9 classifiers)
# =============================================================================
#
# Note on Decision Jungle: Not available in scikit-learn. We use
# ExtraTreesClassifier as the closest open-source analogue
# (randomised node splits, ensemble of decision trees).
# This is clearly noted in the paper's Methods section.
#
# Note on SMOTE for baselines: Syed & Khan (2020) applied SMOTE before
# splitting, which technically inflates performance (data leakage).
# Here we apply SMOTE INSIDE the pipeline on training data only - a
# methodological improvement explicitly highlighted in our paper.

def build_baseline_classifiers(class_weight_ratio: float):
    """Return the 9 classifiers from the 2020 paper (sklearn equivalents)."""
    clf_dict = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=SEED, class_weight="balanced"),

        "Avg. Perceptron": Perceptron(
            max_iter=1000, random_state=SEED, class_weight="balanced",
            eta0=1.0, penalty=None),

        "Naive Bayes": GaussianNB(),

        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(100, 50), max_iter=500,
            random_state=SEED, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=10),

        "SVM (RBF)": SVC(
            kernel="rbf", probability=True,
            random_state=SEED, class_weight="balanced"),

        "Linear SVM": LinearSVC(
            max_iter=2000, random_state=SEED, class_weight="balanced"),

        # Decision Jungle -> ExtraTreesClassifier (open-source analogue)
        "Extra Trees (=Decision Jungle)": ExtraTreesClassifier(
            n_estimators=100, random_state=SEED, class_weight="balanced"),

        "Decision Forest (RF)": RandomForestClassifier(
            n_estimators=100, random_state=SEED, class_weight="balanced"),

        "Boosted Decision Tree": GradientBoostingClassifier(
            n_estimators=100, random_state=SEED),
    }
    return clf_dict


def evaluate_baseline_cv(clf, name: str, X_train, y_train,
                         use_smote: bool = True) -> dict:
    """
    Evaluate a baseline classifier via stratified 5-fold CV on training set.
    SMOTE applied inside each fold to avoid leakage.
    Returns dict of mean +- std for each metric.
    """
    skf = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED)

    fold_results = []
    for fold_i, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]

        scaler = StandardScaler()
        X_tr_s  = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)

        if use_smote:
            sm = SMOTE(k_neighbors=SMOTE_K_NEIGHBOURS,
                       sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                       random_state=SEED)
            X_tr_s, y_tr = sm.fit_resample(X_tr_s, y_tr)

        _clf = deepcopy(clf)
        _clf.fit(X_tr_s, y_tr)

        y_pred = _clf.predict(X_val_s)
        if hasattr(_clf, "predict_proba"):
            y_prob = _clf.predict_proba(X_val_s)[:, 1]
        elif hasattr(_clf, "decision_function"):
            df_val = _clf.decision_function(X_val_s)
            # FIX: Used np.ptp(df_val) instead of df_val.ptp() for NumPy 2.0+
            y_prob = (df_val - df_val.min()) / (np.ptp(df_val) + 1e-12)
        else:
            y_prob = y_pred.astype(float)

        fold_results.append(metrics_dict(y_val, y_pred, y_prob))

    summary = {}
    for metric in fold_results[0]:
        vals = [r[metric] for r in fold_results]
        summary[f"{metric}_mean"] = np.mean(vals)
        summary[f"{metric}_std"]  = np.std(vals, ddof=1)
    return summary


def run_baselines(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    cached = ckpt_load("baseline_results")
    if cached is not None:
        log.info("Baseline results loaded from checkpoint.")
        return cached

    log.info("Running baseline classifiers ...")
    pos   = (y_train == 1).sum()
    neg   = (y_train == 0).sum()
    ratio = neg / pos

    clfs    = build_baseline_classifiers(ratio)
    records = []

    for name, clf in clfs.items():
        log.info("  Baseline: %s", name)
        t0 = time.time()

        # -- CV evaluation (SMOTE inside folds) -------------------------------
        cv_metrics = evaluate_baseline_cv(clf, name, X_train, y_train, use_smote=True)

        # -- Hold-out test set evaluation --------------------------------------
        scaler    = StandardScaler()
        X_tr_s    = scaler.fit_transform(X_train)
        X_te_s    = scaler.transform(X_test)
        sm        = SMOTE(k_neighbors=SMOTE_K_NEIGHBOURS,
                          sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                          random_state=SEED)
        X_tr_bal, y_tr_bal = sm.fit_resample(X_tr_s, y_train)

        _clf = deepcopy(clf)
        _clf.fit(X_tr_bal, y_tr_bal)
        y_pred = _clf.predict(X_te_s)
        if hasattr(_clf, "predict_proba"):
            y_prob = _clf.predict_proba(X_te_s)[:, 1]
        elif hasattr(_clf, "decision_function"):
            df_val = _clf.decision_function(X_te_s)
            # FIX: Used np.ptp(df_val) instead of df_val.ptp() for NumPy 2.0+
            y_prob = (df_val - df_val.min()) / (np.ptp(df_val) + 1e-12)
        else:
            y_prob = y_pred.astype(float)

        test_m = metrics_dict(y_test, y_pred, y_prob)

        row = {"Model": name, "Type": "Baseline"}
        for k, v in cv_metrics.items():
            row[f"CV_{k}"] = round(v, 4)
        for k, v in test_m.items():
            row[f"Test_{k}"] = round(v, 4)
        row["Time_s"] = round(time.time() - t0, 1)

        # store fitted model + scaler for calibration plots later
        ckpt_save({"model": _clf, "scaler": scaler, "name": name},
                  f"baseline_{name.replace(' ', '_')[:30]}")
        records.append(row)
        log.info("    F1=%.4f  AUC=%.4f  [%.1fs]",
                 test_m["f1"], test_m["auc_roc"], time.time() - t0)

    df_results = pd.DataFrame(records)
    ckpt_save(df_results, "baseline_results")
    df_results.to_csv(RESULTS_DIR / "baseline_results.csv", index=False)
    log.info("Baseline results saved.")
    return df_results


# =============================================================================
# SECTION 5 - OPTUNA HYPERPARAMETER SEARCH
# =============================================================================

def tune_xgboost(X_train, y_train) -> dict:
    cached = ckpt_load("best_params_xgb")
    if cached is not None:
        return cached

    log.info("Optuna: tuning XGBoost (%d trials) ...", N_OPTUNA_TRIALS)
    pos   = (y_train == 1).sum()
    neg   = (y_train == 0).sum()
    spw   = neg / pos                  # scale_pos_weight for imbalanced run

    def objective(trial):
        params = dict(
            n_estimators      = trial.suggest_int  ("n_estimators",      100, 800, step=50),
            max_depth         = trial.suggest_int  ("max_depth",         3, 10),
            learning_rate     = trial.suggest_float("learning_rate",     1e-3, 0.3, log=True),
            subsample         = trial.suggest_float("subsample",         0.5, 1.0),
            colsample_bytree  = trial.suggest_float("colsample_bytree",  0.5, 1.0),
            reg_alpha         = trial.suggest_float("reg_alpha",         1e-8, 10.0, log=True),
            reg_lambda        = trial.suggest_float("reg_lambda",        1e-8, 10.0, log=True),
            min_child_weight  = trial.suggest_int  ("min_child_weight",  1, 10),
            gamma             = trial.suggest_float("gamma",             0, 5),
            scale_pos_weight  = spw,
            random_state      = SEED,
            eval_metric       = "logloss",
            use_label_encoder = False,
            verbosity         = 0,
            n_jobs            = -1,
        )
        clf = xgb.XGBClassifier(**params)
        skf = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED)
        scores = []
        for tr_i, val_i in skf.split(X_train, y_train):
            X_tr, X_val = X_train[tr_i], X_train[val_i]
            y_tr, y_val = y_train[tr_i], y_train[val_i]
            scaler = StandardScaler()
            X_tr_s  = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)
            sm = SMOTE(k_neighbors=SMOTE_K_NEIGHBOURS,
                       sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                       random_state=SEED)
            X_tr_s, y_tr = sm.fit_resample(X_tr_s, y_tr)
            clf.fit(X_tr_s, y_tr, eval_set=[(X_val_s, y_val)],
                    verbose=False)
            y_pred = clf.predict(X_val_s)
            scores.append(f1_score(y_val, y_pred, zero_division=0))
        return np.mean(scores)

    sampler = TPESampler(seed=SEED)
    study   = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    best = study.best_params
    best["scale_pos_weight"] = spw
    ckpt_save(best, "best_params_xgb")
    log.info("XGBoost best F1=%.4f | params=%s", study.best_value, best)
    return best


def tune_lightgbm(X_train, y_train) -> dict:
    cached = ckpt_load("best_params_lgb")
    if cached is not None:
        return cached

    log.info("Optuna: tuning LightGBM (%d trials) ...", N_OPTUNA_TRIALS)
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    sw  = neg / pos

    def objective(trial):
        params = dict(
            n_estimators      = trial.suggest_int  ("n_estimators",      100, 800, step=50),
            num_leaves        = trial.suggest_int  ("num_leaves",        20, 300),
            max_depth         = trial.suggest_int  ("max_depth",         3, 12),
            learning_rate     = trial.suggest_float("learning_rate",     1e-3, 0.3, log=True),
            subsample         = trial.suggest_float("subsample",         0.5, 1.0),
            colsample_bytree  = trial.suggest_float("colsample_bytree",  0.5, 1.0),
            reg_alpha         = trial.suggest_float("reg_alpha",         1e-8, 10.0, log=True),
            reg_lambda        = trial.suggest_float("reg_lambda",        1e-8, 10.0, log=True),
            min_child_samples = trial.suggest_int  ("min_child_samples", 5, 100),
            scale_pos_weight  = sw,
            random_state      = SEED,
            verbosity         = -1,
            n_jobs            = -1,
        )
        clf = lgb.LGBMClassifier(**params)
        skf = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED)
        scores = []
        for tr_i, val_i in skf.split(X_train, y_train):
            X_tr, X_val = X_train[tr_i], X_train[val_i]
            y_tr, y_val = y_train[tr_i], y_train[val_i]
            scaler = StandardScaler()
            X_tr_s  = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)
            sm = SMOTE(k_neighbors=SMOTE_K_NEIGHBOURS,
                       sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                       random_state=SEED)
            X_tr_s, y_tr = sm.fit_resample(X_tr_s, y_tr)
            clf.fit(X_tr_s, y_tr,
                    eval_set=[(X_val_s, y_val)],
                    callbacks=[lgb.early_stopping(50, verbose=False),
                               lgb.log_evaluation(-1)])
            y_pred = clf.predict(X_val_s)
            scores.append(f1_score(y_val, y_pred, zero_division=0))
        return np.mean(scores)

    sampler = TPESampler(seed=SEED)
    study   = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    best = study.best_params
    best["scale_pos_weight"] = sw
    ckpt_save(best, "best_params_lgb")
    log.info("LightGBM best F1=%.4f | params=%s", study.best_value, best)
    return best


def tune_catboost(X_train, y_train) -> dict:
    cached = ckpt_load("best_params_cat")
    if cached is not None:
        return cached

    log.info("Optuna: tuning CatBoost (%d trials) ...", N_OPTUNA_TRIALS)
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()

    def objective(trial):
        params = dict(
            iterations        = trial.suggest_int  ("iterations",         100, 800, step=50),
            depth             = trial.suggest_int  ("depth",              4, 10),
            learning_rate     = trial.suggest_float("learning_rate",      1e-3, 0.3, log=True),
            l2_leaf_reg       = trial.suggest_float("l2_leaf_reg",        1e-8, 10.0, log=True),
            border_count      = trial.suggest_int  ("border_count",       32, 255),
            bagging_temperature = trial.suggest_float("bagging_temperature", 0, 10),
            auto_class_weights = "Balanced",
            random_seed       = SEED,
            verbose           = False,
            thread_count      = -1,
            eval_metric       = "F1",
        )
        clf = cb.CatBoostClassifier(**params)
        skf = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED)
        scores = []
        for tr_i, val_i in skf.split(X_train, y_train):
            X_tr, X_val = X_train[tr_i], X_train[val_i]
            y_tr, y_val = y_train[tr_i], y_train[val_i]
            scaler = StandardScaler()
            X_tr_s  = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)
            sm = SMOTE(k_neighbors=SMOTE_K_NEIGHBOURS,
                       sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                       random_state=SEED)
            X_tr_s, y_tr = sm.fit_resample(X_tr_s, y_tr)
            clf.fit(X_tr_s, y_tr,
                    eval_set=(X_val_s, y_val),
                    early_stopping_rounds=50,
                    verbose=False)
            y_pred = clf.predict(X_val_s)
            scores.append(f1_score(y_val, y_pred, zero_division=0))
        return np.mean(scores)

    sampler = TPESampler(seed=SEED)
    study   = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    best = study.best_params
    best["auto_class_weights"] = "Balanced"
    ckpt_save(best, "best_params_cat")
    log.info("CatBoost best F1=%.4f | params=%s", study.best_value, best)
    return best


def tune_rf(X_train, y_train) -> dict:
    cached = ckpt_load("best_params_rf")
    if cached is not None:
        return cached

    log.info("Optuna: tuning Random Forest (%d trials) ...", N_OPTUNA_TRIALS)

    def objective(trial):
        params = dict(
            n_estimators     = trial.suggest_int  ("n_estimators",    100, 600, step=50),
            max_depth        = trial.suggest_int  ("max_depth",       3, 20),
            min_samples_split= trial.suggest_int  ("min_samples_split",2, 20),
            min_samples_leaf = trial.suggest_int  ("min_samples_leaf", 1, 20),
            max_features     = trial.suggest_float("max_features",    0.3, 1.0),
            class_weight     = "balanced",
            random_state     = SEED,
            n_jobs           = -1,
        )
        clf = RandomForestClassifier(**params)
        skf = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED)
        scores = []
        for tr_i, val_i in skf.split(X_train, y_train):
            X_tr, X_val = X_train[tr_i], X_train[val_i]
            y_tr, y_val = y_train[tr_i], y_train[val_i]
            scaler = StandardScaler()
            X_tr_s  = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)
            sm = SMOTE(k_neighbors=SMOTE_K_NEIGHBOURS,
                       sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                       random_state=SEED)
            X_tr_s, y_tr = sm.fit_resample(X_tr_s, y_tr)
            clf.fit(X_tr_s, y_tr)
            y_pred = clf.predict(X_val_s)
            scores.append(f1_score(y_val, y_pred, zero_division=0))
        return np.mean(scores)

    sampler = TPESampler(seed=SEED)
    study   = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    best = study.best_params
    best["class_weight"] = "balanced"
    ckpt_save(best, "best_params_rf")
    log.info("RF best F1=%.4f | params=%s", study.best_value, best)
    return best


# =============================================================================
# SECTION 6 - BUILD TUNED PROPOSED MODELS
# =============================================================================

def build_proposed_models(params_xgb, params_lgb, params_cat, params_rf):
    """Instantiate tuned proposed classifiers."""
    xgb_clf = xgb.XGBClassifier(
        **params_xgb,
        random_state=SEED,
        eval_metric="logloss",
        use_label_encoder=False,
        verbosity=0,
        n_jobs=-1,
    )
    lgb_clf = lgb.LGBMClassifier(
        **params_lgb,
        random_state=SEED,
        verbosity=-1,
        n_jobs=-1,
    )
    cat_clf = cb.CatBoostClassifier(
        **params_cat,
        random_seed=SEED,
        verbose=False,
        thread_count=-1,
    )
    rf_clf = RandomForestClassifier(
        **params_rf,
        random_state=SEED,
        n_jobs=-1,
    )

    # -- Stacking ensemble ----------------------------------------------------
    # Level-0: XGBoost + LightGBM + CatBoost + RF (diversity)
    # Level-1: Logistic Regression on out-of-fold predictions
    estimators = [
        ("xgb", deepcopy(xgb_clf)),
        ("lgb", deepcopy(lgb_clf)),
        ("cat", deepcopy(cat_clf)),
        ("rf",  deepcopy(rf_clf)),
    ]
    meta = LogisticRegression(max_iter=1000, random_state=SEED, C=1.0)
    stack_clf = StackingClassifier(
        estimators    = estimators,
        final_estimator = meta,
        cv            = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True,
                                        random_state=SEED),
        stack_method  = "predict_proba",
        n_jobs        = 1,              # avoid nested parallelism issues
        passthrough   = False,
    )

    proposed = {
        "XGBoost"    : xgb_clf,
        "LightGBM"   : lgb_clf,
        "CatBoost"   : cat_clf,
        "Random Forest (Tuned)": rf_clf,
        "Stacking Ensemble": stack_clf,
    }
    return proposed


# =============================================================================
# SECTION 7 - NESTED CV + TEST-SET EVALUATION FOR PROPOSED MODELS
# =============================================================================

def evaluate_proposed_cv(clf, name, X_train, y_train) -> dict:
    """Outer 5-fold CV; inner SMOTE + scaling inside each fold."""
    skf = StratifiedKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=SEED)
    fold_results = []
    for fold_i, (tr_i, val_i) in enumerate(skf.split(X_train, y_train)):
        X_tr, X_val = X_train[tr_i], X_train[val_i]
        y_tr, y_val = y_train[tr_i], y_train[val_i]

        scaler = StandardScaler()
        X_tr_s  = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)

        sm = SMOTE(k_neighbors=SMOTE_K_NEIGHBOURS,
                   sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                   random_state=SEED)
        X_tr_s, y_tr = sm.fit_resample(X_tr_s, y_tr)

        _clf = deepcopy(clf)
        _clf.fit(X_tr_s, y_tr)

        y_pred = _clf.predict(X_val_s)
        y_prob = _clf.predict_proba(X_val_s)[:, 1]
        fold_results.append(metrics_dict(y_val, y_pred, y_prob))
        log.info("    %s fold %d/%d  F1=%.4f", name, fold_i + 1,
                 N_OUTER_FOLDS, fold_results[-1]["f1"])

    summary = {}
    for metric in fold_results[0]:
        vals = [r[metric] for r in fold_results]
        summary[f"{metric}_mean"] = np.mean(vals)
        summary[f"{metric}_std"]  = np.std(vals, ddof=1)
    return summary


def run_proposed(X_train, X_test, y_train, y_test,
                 params_xgb, params_lgb, params_cat, params_rf) -> pd.DataFrame:
    cached = ckpt_load("proposed_results")
    if cached is not None:
        log.info("Proposed results loaded from checkpoint.")
        return cached

    proposed = build_proposed_models(params_xgb, params_lgb, params_cat, params_rf)
    records  = []
    fitted_models = {}

    for name, clf in proposed.items():
        ck_name = f"proposed_{name.replace(' ', '_')[:30]}"
        ck_res  = ckpt_load(ck_name)
        if ck_res is not None:
            records.append(ck_res["row"])
            fitted_models[name] = ck_res
            continue

        log.info("Evaluating proposed: %s", name)
        t0 = time.time()

        # -- 5-fold nested CV --------------------------------------------------
        cv_metrics = evaluate_proposed_cv(deepcopy(clf), name, X_train, y_train)

        # -- Final fit on full training set -> test-set evaluation --------------
        scaler      = StandardScaler()
        X_tr_s      = scaler.fit_transform(X_train)
        X_te_s      = scaler.transform(X_test)
        sm          = SMOTE(k_neighbors=SMOTE_K_NEIGHBOURS,
                            sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                            random_state=SEED)
        X_tr_bal, y_tr_bal = sm.fit_resample(X_tr_s, y_train)

        _clf = deepcopy(clf)
        _clf.fit(X_tr_bal, y_tr_bal)

        y_pred = _clf.predict(X_te_s)
        y_prob = _clf.predict_proba(X_te_s)[:, 1]
        test_m = metrics_dict(y_test, y_pred, y_prob)

        row = {"Model": name, "Type": "Proposed"}
        for k, v in cv_metrics.items():
            row[f"CV_{k}"] = round(v, 4)
        for k, v in test_m.items():
            row[f"Test_{k}"] = round(v, 4)
        row["Time_s"] = round(time.time() - t0, 1)

        save_obj = {"row": row, "model": _clf, "scaler": scaler,
                    "name": name, "y_prob": y_prob, "y_pred": y_pred}
        ckpt_save(save_obj, ck_name)
        fitted_models[name] = save_obj
        records.append(row)
        log.info("  %s  Test F1=%.4f  AUC=%.4f  [%.1fs]",
                 name, test_m["f1"], test_m["auc_roc"], time.time() - t0)

    ckpt_save(fitted_models, "fitted_proposed_models")
    df_results = pd.DataFrame(records)
    ckpt_save(df_results, "proposed_results")
    df_results.to_csv(RESULTS_DIR / "proposed_results.csv", index=False)
    log.info("Proposed results saved.")
    return df_results


# =============================================================================
# SECTION 8 - STATISTICAL TESTS
# =============================================================================

def run_statistical_tests(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    cached = ckpt_load("delong_results")
    if cached is not None:
        return cached

    log.info("Running DeLong AUC significance tests ...")

    # Collect test-set probabilities for all proposed + RF baseline
    scaler  = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_train)
    X_te_s  = scaler.transform(X_test)
    sm      = SMOTE(k_neighbors=SMOTE_K_NEIGHBOURS,
                    sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                    random_state=SEED)
    X_tr_b, y_tr_b = sm.fit_resample(X_tr_s, y_train)

    # Reference model (2020 benchmark): Decision Forest / Random Forest
    rf_ref = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                    random_state=SEED, n_jobs=-1)
    rf_ref.fit(X_tr_b, y_tr_b)
    prob_ref = rf_ref.predict_proba(X_te_s)[:, 1]

    # Proposed models - load from checkpoint
    fm = ckpt_load("fitted_proposed_models")

    records = []
    for name, obj in fm.items():
        prob_b = obj["y_prob"]
        z, pval, auc_a, auc_b = delong_test(y_test, prob_b, prob_ref)
        records.append({
            "Model_A"    : name,
            "Model_B"    : "Decision Forest (RF baseline)",
            "AUC_A"      : round(auc_a, 4),
            "AUC_B"      : round(auc_b, 4),
            "Delta_AUC"  : round(auc_a - auc_b, 4),
            "Z_stat"     : round(z, 4),
            "P_value"    : round(pval, 4),
            "Significant": "Yes" if pval < 0.05 else "No",
        })

    df = pd.DataFrame(records)
    df.to_csv(RESULTS_DIR / "delong_tests.csv", index=False)
    ckpt_save(df, "delong_results")
    log.info("DeLong tests complete:\n%s", df.to_string(index=False))
    return df


# =============================================================================
# SECTION 9 - CALIBRATION ANALYSIS
# =============================================================================

def run_calibration(y_test) -> None:
    cached_flag = CHECKPOINT_DIR / "calibration_done.flag"
    if cached_flag.exists():
        log.info("Calibration already done, skipping.")
        return

    log.info("Generating calibration plots ...")
    fm  = ckpt_load("fitted_proposed_models")
    bl  = {k: ckpt_load(f"baseline_{k.replace(' ', '_')[:30]}")
           for k in ["Decision Forest (RF)", "Boosted Decision Tree"]}

    # Collect all models with probabilities
    all_probs  = {}
    all_briers = {}

    for name, obj in fm.items():
        all_probs[name]  = obj["y_prob"]
        all_briers[name] = round(brier_score_loss(y_test, obj["y_prob"]), 4)

    for bname, obj in bl.items():
        if obj is not None:
            # need to regenerate test-set probs for baseline via its scaler
            pass   # already saved in obj if available

    # -- Figure CAL-1: Reliability diagrams ------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    colours = [PALETTE["xgb"], PALETTE["lgb"], PALETTE["cat"],
               PALETTE["rf"], PALETTE["stack"]]

    for i, (name, prob) in enumerate(all_probs.items()):
        ax = axes[i]
        fraction_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10)
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration")
        ax.plot(mean_pred, fraction_pos, "o-", color=colours[i],
                lw=2, ms=6, label=name)
        ax.fill_between(mean_pred, fraction_pos, mean_pred,
                        alpha=0.1, color=colours[i])
        ax.set_title(f"{name}\nBrier={all_briers[name]:.4f}", fontsize=10)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.legend(fontsize=8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)

    # hide unused subplot if any
    for j in range(len(all_probs), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Calibration Reliability Diagrams", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "CAL1_reliability_diagrams")

    # -- Figure CAL-2: Brier score comparison bar chart ------------------------
    fig, ax = plt.subplots(figsize=(9, 4))
    names   = list(all_briers.keys())
    briers  = list(all_briers.values())
    bars    = ax.barh(names, briers, color=colours[:len(names)],
                      edgecolor="white", linewidth=1)
    for bar, val in zip(bars, briers):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Brier Score (lower is better)")
    ax.set_title("Brier Score Comparison - Proposed Models", fontweight="bold")
    ax.axvline(0.25, color="red", linestyle="--", lw=1.5,
               label="Uninformative classifier (0.25)")
    ax.legend(); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "CAL2_brier_scores")

    cached_flag.touch()
    log.info("Calibration figures saved.")


# =============================================================================
# SECTION 10 - SHAP EXPLAINABILITY
# =============================================================================

def run_shap_analysis(X_train, X_test, y_train, y_test) -> None:
    """Full SHAP analysis suite on the best proposed model (Stacking Ensemble)."""
    cached_flag = CHECKPOINT_DIR / "shap_done.flag"
    if cached_flag.exists():
        log.info("SHAP analysis already done, skipping.")
        return

    log.info("Running SHAP explainability analysis ...")

    fm = ckpt_load("fitted_proposed_models")

    # -- Prepare scaled test data -----------------------------------------------
    # Use Stacking Ensemble as primary model; also keep XGBoost for SHAP
    # (TreeExplainer requires a single tree model for interaction values)
    xgb_obj   = fm["XGBoost"]
    stack_obj = fm["Stacking Ensemble"]

    scaler   = xgb_obj["scaler"]
    X_te_s   = scaler.transform(X_test)
    X_tr_s   = scaler.transform(X_train)
    xgb_model = xgb_obj["model"]

    X_te_df = pd.DataFrame(X_te_s, columns=FEATURES)
    X_tr_df = pd.DataFrame(X_tr_s, columns=FEATURES)

    # -- Compute SHAP values (TreeExplainer on XGBoost) ------------------------
    log.info("  Computing SHAP values (TreeExplainer on XGBoost) ...")
    shap_cached = ckpt_load("shap_values")
    if shap_cached is None:
        explainer   = shap.TreeExplainer(xgb_model)
        shap_values = explainer(X_te_df)          # Explanation object
        sv_arr      = shap_values.values           # (n_test, n_features)
        base_val    = shap_values.base_values[0]
        ckpt_save({"shap_values": shap_values, "sv_arr": sv_arr,
                   "base_val": base_val, "explainer": explainer},
                  "shap_values")
    else:
        shap_values = shap_cached["shap_values"]
        sv_arr      = shap_cached["sv_arr"]
        base_val    = shap_cached["base_val"]
        explainer   = shap_cached["explainer"]

    # -- Figure SHAP-1: Global bar chart (mean |SHAP|) -------------------------
    mean_abs = np.abs(sv_arr).mean(axis=0)
    sorted_idx = np.argsort(mean_abs)[::-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    colours_bar = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(FEATURES)))
    bars = ax.barh([FEATURES[i] for i in sorted_idx],
                   [mean_abs[i] for i in sorted_idx],
                   color=[colours_bar[j] for j in range(len(FEATURES))],
                   edgecolor="white", linewidth=1)
    for bar, val in zip(bars, [mean_abs[i] for i in sorted_idx]):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Mean |SHAP value| - Average impact on model output")
    ax.set_title("Global Feature Importance (XGBoost - SHAP)", fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "SHAP1_global_bar")

    # -- Figure SHAP-2: Beeswarm plot ------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.beeswarm(shap_values, max_display=len(FEATURES),
                        show=False, plot_size=None)
    ax = plt.gca()
    ax.set_title("SHAP Beeswarm Plot - Feature Impact Distribution",
                 fontweight="bold")
    fig = plt.gcf()
    fig.tight_layout()
    save_fig(fig, "SHAP2_beeswarm")

    # -- Figure SHAP-3: Dependence plots (all 6 features) ---------------------
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes_flat = axes.flatten()
    for i, feat in enumerate(FEATURES):
        ax = axes_flat[i]
        feat_idx   = FEATURES.index(feat)
        feat_vals  = X_te_df[feat].values
        shap_vals  = sv_arr[:, feat_idx]

        # colour by the most interacting feature
        interact_idx = np.argmax(np.abs(
            np.corrcoef(sv_arr[:, feat_idx],
                        sv_arr.T)[0, 1:]
        ))
        interact_feat = FEATURES[interact_idx] if interact_idx != feat_idx else \
                        FEATURES[(feat_idx + 1) % len(FEATURES)]

        sc = ax.scatter(feat_vals, shap_vals,
                        c=X_te_df[interact_feat].values,
                        cmap="RdBu", alpha=0.6, s=20, edgecolors="none")
        ax.axhline(0, color="black", lw=0.8, linestyle="--")
        ax.set_xlabel(f"{feat} (encoded)")
        ax.set_ylabel("SHAP value")
        ax.set_title(f"{feat}", fontweight="bold")
        fig.colorbar(sc, ax=ax, label=interact_feat, shrink=0.7)

    fig.suptitle("SHAP Dependence Plots - Non-linear Feature Effects",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "SHAP3_dependence_plots")

    # -- Figure SHAP-4: Pairwise interaction heatmap ---------------------------
    log.info("  Computing SHAP interaction values ...")
    inter_cached = ckpt_load("shap_interaction")
    if inter_cached is None:
        # Use a random subsample for speed (interaction values are O(n^2))
        rng       = np.random.default_rng(SEED)
        sub_idx   = rng.choice(len(X_te_df), size=min(500, len(X_te_df)),
                               replace=False)
        X_sub     = X_te_df.iloc[sub_idx]
        inter_vals = explainer.shap_interaction_values(X_sub)
        ckpt_save({"inter_vals": inter_vals, "sub_idx": sub_idx}, "shap_interaction")
    else:
        inter_vals = inter_cached["inter_vals"]

    # Mean |interaction| matrix
    mean_inter = np.abs(inter_vals).mean(axis=0)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pd.DataFrame(mean_inter, index=FEATURES, columns=FEATURES),
                annot=True, fmt=".3f", cmap="YlOrRd", ax=ax,
                linewidths=0.5, annot_kws={"size": 9})
    ax.set_title("Mean |SHAP Interaction Values|\n(Pairwise Feature Interactions)",
                 fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "SHAP4_interaction_heatmap")

    # -- Figure SHAP-5: Local waterfall plots (3 representative patients) ------
    y_prob_xgb = xgb_obj["y_prob"]
    y_pred_xgb = xgb_obj["y_pred"]

    # True positive (TP): diabetic correctly flagged
    tp_idx = np.where((y_test == 1) & (y_pred_xgb == 1))[0]
    # False negative (FN): diabetic missed
    fn_idx = np.where((y_test == 1) & (y_pred_xgb == 0))[0]
    # False positive (FP): healthy misclassified
    fp_idx = np.where((y_test == 0) & (y_pred_xgb == 1))[0]

    patient_types = [("True Positive",  tp_idx, "green"),
                     ("False Negative",  fn_idx, "red"),
                     ("False Positive",  fp_idx, "orange")]

    for ptype, pidx, pcolour in patient_types:
        if len(pidx) == 0:
            continue
        # Pick the patient closest to the decision boundary (most informative)
        probs_sub = y_prob_xgb[pidx]
        chosen    = pidx[np.argmin(np.abs(probs_sub - 0.5))]

        fig, ax = plt.subplots(figsize=(9, 5))
        shap.waterfall_plot(shap_values[chosen], max_display=len(FEATURES),
                            show=False)
        ax = plt.gca()
        ax.set_title(
            f"SHAP Waterfall - {ptype}\n"
            f"True label={CLASS_LABELS[y_test[chosen]]}  "
            f"Predicted prob={y_prob_xgb[chosen]:.3f}",
            fontweight="bold", fontsize=11
        )
        fig = plt.gcf()
        fig.tight_layout()
        save_fig(fig, f"SHAP5_waterfall_{ptype.replace(' ', '_')}")

    # -- Figure SHAP-6: Decision plot for 10 patients --------------------------
    rng      = np.random.default_rng(SEED)
    panel_10 = rng.choice(len(X_te_df), size=min(10, len(X_te_df)), replace=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.decision_plot(base_val, sv_arr[panel_10],
                       feature_names=FEATURES,
                       feature_display_range=slice(-1, -len(FEATURES) - 1, -1),
                       show=False, auto_size_plot=False,
                       highlight=np.where(y_test[panel_10] == 1)[0])
    ax = plt.gca()
    ax.set_title("SHAP Decision Plot - Panel of 10 Patients",
                 fontweight="bold")
    fig = plt.gcf()
    fig.tight_layout()
    save_fig(fig, "SHAP6_decision_plot")

    cached_flag.touch()
    log.info("SHAP analysis complete.")


# =============================================================================
# SECTION 11 - ROC / PR CURVES COMPARISON FIGURE
# =============================================================================

def plot_roc_pr_curves(y_test) -> None:
    cached_flag = CHECKPOINT_DIR / "roc_done.flag"
    if cached_flag.exists():
        return

    log.info("Plotting ROC and PR curves ...")
    fm = ckpt_load("fitted_proposed_models")

    colour_map = {
        "XGBoost"             : PALETTE["xgb"],
        "LightGBM"            : PALETTE["lgb"],
        "CatBoost"            : PALETTE["cat"],
        "Random Forest (Tuned)": PALETTE["rf"],
        "Stacking Ensemble"   : PALETTE["stack"],
    }

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 6))

    for name, obj in fm.items():
        prob = obj["y_prob"]
        clr  = colour_map.get(name, "gray")
        lw   = 2.5 if "Stacking" in name else 1.5

        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_roc     = roc_auc_score(y_test, prob)
        ax_roc.plot(fpr, tpr, lw=lw, color=clr,
                    label=f"{name} (AUC={auc_roc:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, prob)
        auc_pr       = average_precision_score(y_test, prob)
        ax_pr.plot(rec, prec, lw=lw, color=clr,
                   label=f"{name} (AP={auc_pr:.4f})")

    # Diagonal / no-skill lines
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")
    ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves - Proposed Models", fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=9)
    ax_roc.grid(True, alpha=0.3)

    baseline_prev = y_test.mean()
    ax_pr.axhline(baseline_prev, color="k", linestyle="--", lw=1,
                  label=f"No-skill (prevalence={baseline_prev:.2f})")
    ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curves - Proposed Models", fontweight="bold")
    ax_pr.legend(loc="upper right", fontsize=9)
    ax_pr.grid(True, alpha=0.3)

    fig.tight_layout()
    save_fig(fig, "ROC_PR_curves")

    cached_flag.touch()
    log.info("ROC/PR curves saved.")


# =============================================================================
# SECTION 12 - COMBINED RESULTS TABLE & VISUALISATION
# =============================================================================

def plot_results_comparison(df_baseline: pd.DataFrame,
                            df_proposed: pd.DataFrame,
                            y_test) -> None:
    cached_flag = CHECKPOINT_DIR / "comparison_done.flag"
    if cached_flag.exists():
        return

    log.info("Generating results comparison figures ...")

    # -- Compile unified comparison table --------------------------------------
    metrics_show = ["Test_accuracy", "Test_precision", "Test_recall",
                    "Test_f1", "Test_auc_roc", "Test_auc_pr"]
    cols_rename  = {"Test_accuracy": "Accuracy", "Test_precision": "Precision",
                    "Test_recall": "Recall",   "Test_f1": "F1",
                    "Test_auc_roc": "AUC-ROC", "Test_auc_pr": "AUC-PR"}

    bl_sub = df_baseline[["Model"] + metrics_show].copy().rename(columns=cols_rename)
    bl_sub["Type"] = "Baseline (2020)"
    pr_sub = df_proposed[["Model"] + metrics_show].copy().rename(columns=cols_rename)
    pr_sub["Type"] = "Proposed"

    combined = pd.concat([bl_sub, pr_sub], ignore_index=True)
    combined.to_csv(RESULTS_DIR / "combined_results.csv", index=False)

    # -- Figure COMP-1: grouped bar chart (F1 + AUC-ROC) ---------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, metric in zip(axes, ["F1", "AUC-ROC"]):
        bl_vals  = bl_sub.set_index("Model")[metric]
        pr_vals  = pr_sub.set_index("Model")[metric]

        x_bl     = range(len(bl_vals))
        x_pr     = range(len(pr_vals))

        ax.bar([i - 0.2 for i in x_bl], bl_vals.values,
               width=0.4, label="Baseline (2020)",
               color=PALETTE["baseline"], alpha=0.8, edgecolor="white")
        ax.bar([i + 0.2 for i in x_pr], pr_vals.values,
               width=0.4, label="Proposed",
               color=PALETTE["stack"], alpha=0.8, edgecolor="white")

        # Reference line: 2020 DF benchmark
        df_benchmark = bl_vals.get("Decision Forest (RF)", None)
        if df_benchmark is not None:
            ax.axhline(df_benchmark, color="red", linestyle="--", lw=1.5,
                       label=f"DF 2020 benchmark ({df_benchmark:.4f})")

        ax.set_title(f"{metric} - Baseline vs Proposed", fontweight="bold")
        ax.set_ylabel(metric)
        ax.set_ylim(0.5, 1.05)
        ax.set_xticks([])
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    save_fig(fig, "COMP1_f1_auc_comparison")

    # -- Figure COMP-2: full metric spider / radar chart for proposed models ---
    proposed_metrics = pr_sub.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]].copy()
    categories = proposed_metrics.columns.tolist()
    N = len(categories)
    angles  = [n / N * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    colours = [PALETTE["xgb"], PALETTE["lgb"], PALETTE["cat"],
               PALETTE["rf"], PALETTE["stack"]]
    lws     = [1.5, 1.5, 1.5, 1.5, 2.5]

    for i, (model_name, row) in enumerate(proposed_metrics.iterrows()):
        vals  = row.values.tolist()
        vals += vals[:1]
        ax.plot(angles, vals, lw=lws[i], color=colours[i],
                label=model_name)
        ax.fill(angles, vals, alpha=0.05, color=colours[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=11)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Radar Chart - Proposed Model Performance",
                 fontweight="bold", size=13, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)
    fig.tight_layout()
    save_fig(fig, "COMP2_radar_chart")

    # -- Figure COMP-3: confusion matrices for proposed models -----------------
    fm      = ckpt_load("fitted_proposed_models")
    n_mods  = len(fm)
    ncols   = min(3, n_mods)
    nrows   = int(np.ceil(n_mods / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6 * ncols, 5 * nrows))
    axes_flat = np.array(axes).flatten()

    for i, (name, obj) in enumerate(fm.items()):
        cm  = confusion_matrix(y_test, obj["y_pred"])
        ax  = axes_flat[i]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=list(CLASS_LABELS.values()),
                    yticklabels=list(CLASS_LABELS.values()),
                    ax=ax, cbar=False,
                    annot_kws={"size": 13, "weight": "bold"})
        ax.set_title(name, fontweight="bold", fontsize=11)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

    for j in range(n_mods, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Confusion Matrices - Proposed Models (Test Set)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "COMP3_confusion_matrices")

    cached_flag.touch()
    log.info("Comparison figures saved.")


# =============================================================================
# SECTION 13 - FEATURE IMPORTANCE COMPARISON (SHAP vs Baseline LR odds)
# =============================================================================

def plot_feature_importance_comparison() -> None:
    cached_flag = CHECKPOINT_DIR / "fi_comparison_done.flag"
    if cached_flag.exists():
        return

    log.info("Plotting feature importance comparison ...")
    shap_cached = ckpt_load("shap_values")
    if shap_cached is None:
        log.warning("SHAP values not found; skipping FI comparison.")
        return

    sv_arr     = shap_cached["sv_arr"]
    mean_abs   = np.abs(sv_arr).mean(axis=0)
    shap_rank  = np.argsort(mean_abs)[::-1]

    # 2020 paper approximate odds ratios (from Syed & Khan 2020, Table 6)
    # Smoking(OR=21.3), BMI(OR=5.1), Diet(OR=3.2), BP(OR=2.8),
    # Gender(OR=1.9), Region(OR=1.5)  - approximate values from paper
    or_2020 = {"Smoking": 21.3, "BMI": 5.1, "Diet": 3.2,
                "BP": 2.8, "Gender": 1.9, "Region": 1.5}

    # Normalise both to [0,1] for side-by-side comparison
    shap_norm = mean_abs / mean_abs.max()
    or_vals   = np.array([or_2020.get(f, 1.0) for f in FEATURES])
    or_norm   = or_vals / or_vals.max()

    df_fi = pd.DataFrame({
        "Feature"        : FEATURES,
        "SHAP (normalised)": shap_norm,
        "OR 2020 (normalised)": or_norm,
    }).sort_values("SHAP (normalised)", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    x    = np.arange(len(df_fi))
    w    = 0.35
    ax.bar(x - w/2, df_fi["SHAP (normalised)"], width=w,
           label="SHAP importance (XGBoost)", color=PALETTE["stack"],
           alpha=0.85, edgecolor="white")
    ax.bar(x + w/2, df_fi["OR 2020 (normalised)"], width=w,
           label="Odds Ratio 2020 (LR, normalised)", color=PALETTE["baseline"],
           alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(df_fi["Feature"].values, fontsize=11)
    ax.set_ylabel("Normalised Importance")
    ax.set_title("Feature Importance: SHAP (XGBoost) vs Odds Ratios (2020)",
                 fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "FI_shap_vs_or_2020")
    log.info("Feature importance comparison saved.")


# =============================================================================
# SECTION 14 - PRINT FINAL SUMMARY TABLE
# =============================================================================

def print_summary(df_baseline: pd.DataFrame,
                  df_proposed: pd.DataFrame,
                  df_delong: pd.DataFrame) -> None:
    log.info("\n" + "=" * 70)
    log.info("FINAL RESULTS SUMMARY")
    log.info("=" * 70)

    metrics = ["Test_accuracy", "Test_precision", "Test_recall",
               "Test_f1", "Test_auc_roc", "Test_auc_pr", "Test_brier"]
    rename  = {"Test_accuracy": "Acc", "Test_precision": "Prec",
               "Test_recall": "Rec", "Test_f1": "F1",
               "Test_auc_roc": "AUC-ROC", "Test_auc_pr": "AUC-PR",
               "Test_brier": "Brier"}

    for label, df in [("BASELINES", df_baseline), ("PROPOSED", df_proposed)]:
        log.info("\n-- %s ----------------------------------------", label)
        avail = [m for m in metrics if m in df.columns]
        sub   = df[["Model"] + avail].rename(columns=rename)
        log.info("\n%s", sub.to_string(index=False))

    log.info("\n-- DeLong AUC Tests --------------------------------------------")
    log.info("\n%s", df_delong.to_string(index=False))

    # Save combined LaTeX table for paper
    combined_all = pd.concat([
        df_baseline[["Model", "Type"] +
                    [m for m in metrics if m in df_baseline.columns]],
        df_proposed[["Model", "Type"] +
                    [m for m in metrics if m in df_proposed.columns]]
    ], ignore_index=True).rename(columns=rename)
    combined_all.to_csv(RESULTS_DIR / "final_results_table.csv", index=False)
    try:
        combined_all.to_latex(
            RESULTS_DIR / "final_results_table.tex",
            index=False, float_format="%.4f", escape=False
        )
        log.info("LaTeX table saved.")
    except Exception:
        pass


# =============================================================================
# MAIN EXECUTION PIPELINE
# =============================================================================

def main():
    t_start = time.time()
    log.info("=" * 70)
    log.info("Saudi T2DM Explainable Ensemble ML - Experiment Pipeline")
    log.info("=" * 70)

    # -- 1. Load data -----------------------------------------------------------
    df = load_data()

    # -- 2. EDA -----------------------------------------------------------------
    run_eda(df)

    # -- 3. Preprocessing -------------------------------------------------------
    X_train, X_test, y_train, y_test = preprocess(df)
    log.info("Train shape: %s  Test shape: %s", X_train.shape, X_test.shape)

    # -- 4. Baseline experiments ------------------------------------------------
    df_baseline = run_baselines(X_train, X_test, y_train, y_test)

    # -- 5. Hyperparameter tuning -----------------------------------------------
    params_xgb = tune_xgboost (X_train, y_train)
    params_lgb = tune_lightgbm(X_train, y_train)
    params_cat = tune_catboost(X_train, y_train)
    params_rf  = tune_rf      (X_train, y_train)

    # Save all best params as JSON for reproducibility
    all_params = {"xgb": params_xgb, "lgb": params_lgb,
                  "cat": params_cat, "rf" : params_rf}
    with open(RESULTS_DIR / "best_hyperparameters.json", "w") as f:
        json.dump(all_params, f, indent=2)

    # -- 6. Proposed model evaluation -------------------------------------------
    df_proposed = run_proposed(
        X_train, X_test, y_train, y_test,
        params_xgb, params_lgb, params_cat, params_rf
    )

    # -- 7. Statistical tests ---------------------------------------------------
    df_delong = run_statistical_tests(X_train, X_test, y_train, y_test)

    # -- 8. Calibration ---------------------------------------------------------
    run_calibration(y_test)

    # -- 9. ROC / PR curves ----------------------------------------------------
    plot_roc_pr_curves(y_test)

    # -- 10. SHAP analysis -----------------------------------------------------
    run_shap_analysis(X_train, X_test, y_train, y_test)

    # -- 11. Results comparison figures ----------------------------------------
    plot_results_comparison(df_baseline, df_proposed, y_test)

    # -- 12. Feature importance comparison -------------------------------------
    plot_feature_importance_comparison()

    # -- 13. Print summary -----------------------------------------------------
    print_summary(df_baseline, df_proposed, df_delong)

    elapsed = time.time() - t_start
    log.info("\nTotal runtime: %.1f minutes (%.0f seconds)", elapsed/60, elapsed)
    log.info("All outputs in: %s", OUTPUT_DIR.resolve())
    log.info("Experiment complete.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log.error("Pipeline failed: %s", e)
        traceback.print_exc()
        sys.exit(1)
