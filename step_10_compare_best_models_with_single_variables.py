from utils import *
import pickle
import os
import pickle
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from utils import *
import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from scipy.stats import wilcoxon
from scipy.stats import ttest_rel
np.random.seed(42)
pd.options.display.width = 0

SINGLE_VARIABLES = [
    "% perivenular les",
    "Select3*-v2NA",
    "Select6*-v2NA",
    "CL-count-updated",
    "CL1",
    "PRL1",
    "number_PRL"
]

df_models = pd.read_csv(ALL_MODELS_FOR_ONLINE_TOOL_PATH)

VERONA_X, VERONA_y = get_full_dataset(TEST_DATA_PATH, dropna=False, return_X_y=True, prepare=True)
FULL_PRODROMAL_X, FULL_PRODROMAL_y = get_full_dataset(FULL_PRODROMAL_TEST_DATA_PATH, dropna=False, return_X_y=True, prepare=True)

VERONA_X = VERONA_X.dropna()
VERONA_y = VERONA_y[VERONA_X.index]
FULL_PRODROMAL_X = FULL_PRODROMAL_X.dropna()
FULL_PRODROMAL_y = FULL_PRODROMAL_y[FULL_PRODROMAL_X.index]


def get_features_from_model(model):
    if isinstance(model, xgb.XGBClassifier):
        return model.get_booster().feature_names
    else:
        return model.feature_names_in_


def run_model(row, X):
    model_name = row["model"]
    model_path = row["model_path"]
    print(f"Running model {model_path}...")
    model_threshold = row["threshold"]
    with open(model_path, "rb") as model_file:
        model = pickle.load(model_file)

    features = get_features_from_model(model)

    # Drop nan
    X = X.dropna(subset=list(features) + ["% perivenular les"] if "% perivenular les" not in features else list(features))

    y_pred = model.predict_proba(X[features])[:, 1] > model_threshold

    return X, y_pred


def make_prediction_for_single_variable(X, feature):
    assert feature in SINGLE_VARIABLES, f"Feature {feature} is not a recognized single variable."
    if feature in ["Select3*-v2NA", "Select6*-v2NA"]:
        # feature_col = [f"{feature}_1.0"]
        return ~X[f"{feature}_0.0"] # treating NA as 1.0
    elif feature in ["CL1", "PRL1"]:
        return X[feature]
    else:
        # find row where only this feature is used
        all_features_except_current = [f for f in ALL_FEATURES if f != feature]
        _df = df_models.copy()
        for f in all_features_except_current:
            _df = _df[~_df[f]]
        assert len(_df) == 1, f"Expected exactly one model for single variable {feature}, found {len(_df)}."
        row = _df.iloc[0]
        X, preds = run_model(row, X)
        # preds is a numpy array, should convert to pd.Series with index matching DATASET
        preds = pd.Series(preds, index=X.index)
        return preds


PRED_PATH = "/home/mwynen/data/MSDT/results/test_predictions"
preds_mbest_verona = pd.read_csv(PRED_PATH + "_mbest_verona.csv")
preds_mbest_prodromal = pd.read_csv(PRED_PATH + "_mbest_prodromal.csv")
preds_mbest_full_prodromal = pd.read_csv(PRED_PATH + "_mbest_full_prodromal.csv")

preds_msimplfied_verona = pd.read_csv(PRED_PATH + "_msimplified_verona.csv")
preds_msimplified_prodromal = pd.read_csv(PRED_PATH + "_msimplified_prodromal.csv")
preds_msimplified_full_prodromal = pd.read_csv(PRED_PATH + "_msimplified_full_prodromal.csv")

y_true_full_prodromal = preds_mbest_full_prodromal["diagnosis"]
y_true_verona = preds_mbest_verona["diagnosis"]
preds_thompson_verona = preds_mbest_verona["Thompson"]
preds_thompson_full_prodromal = preds_mbest_full_prodromal["Thompson"]
total_y_true = np.concatenate([preds_mbest_verona["diagnosis"], preds_mbest_full_prodromal["diagnosis"]])
total_y_pred_thompson = np.concatenate([preds_mbest_verona["Thompson"], preds_mbest_full_prodromal["Thompson"]])
total_y_pred_mbest = np.concatenate([preds_mbest_verona["y_pred"], preds_mbest_full_prodromal["y_pred"]])
total_y_pred_msimplified = np.concatenate([preds_msimplfied_verona["y_pred"], preds_msimplified_full_prodromal["y_pred"]])


def compare_by_bootstrapping(y_true, y_pred_1, y_pred_2, model1_name, model2_name, test_set_name, n=1000):
    """
    Bootstrap the given model and return results as a list of dictionaries.
    ...
    :return: list of result dictionaries
    """
    metrics_1 = []
    metrics_2 = []
    metrics = [metrics_1, metrics_2]
    y_pred = [y_pred_1, y_pred_2]

    # Run Bootstrap
    for _ in range(n):
        # Ensure indices are within bounds and match y_true length for replacement
        indices = np.random.choice(range(len(y_true)), len(y_true), replace=True)
        y_true_boot = y_true.iloc[indices] if isinstance(y_true, pd.Series) else y_true[indices]

        # NOTE: y_pred_1 and y_pred_2 must be indexed using the same indices
        # If y_pred_2 (single_var_preds.values) is a numpy array, y_pred_1 must also be a numpy array here.
        y_pred_1_boot = y_pred_1.iloc[indices] if isinstance(y_pred_1, pd.Series) else y_pred_1[indices]
        y_pred_2_boot = y_pred_2[indices]

        # Re-assign y_pred list with correctly indexed boot arrays
        y_pred_boot_list = [y_pred_1_boot, y_pred_2_boot]

        for i, y_pred_boot in enumerate(y_pred_boot_list):
            # Convert to boolean for score calculation if not already
            y_pred_boot_bool = y_pred_boot.astype(bool) if y_pred_boot.dtype != 'bool' else y_pred_boot

            # Recalculate metrics
            f1 = f1_score(y_true_boot, y_pred_boot_bool)
            precision = precision_score(y_true_boot, y_pred_boot_bool)
            balanced_accuracy = balanced_accuracy_score(y_true_boot, y_pred_boot_bool)

            # Handle potential all-positive or all-negative predictions
            tn, fp, fn, tp = confusion_matrix(y_true_boot, y_pred_boot_bool, labels=[0, 1]).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else (100.0 if np.all(y_true_boot == 1) else 0.0)
            specificity = tn / (tn + fp) if (tn + fp) > 0 else (100.0 if np.all(y_true_boot == 0) else 0.0)

            metrics[i].append({
                "f1": f1 * 100,
                "precision": precision * 100,
                "balanced_accuracy": balanced_accuracy * 100,
                "sensitivity": sensitivity * 100,
                "specificity": specificity * 100
            })

    results = []
    # Wilcoxon signed rank test and result compilation
    for metric_name in ["balanced_accuracy", "precision", "sensitivity", "specificity", "f1"]:
        m1 = [m[metric_name] for m in metrics_1]
        m2 = [m[metric_name] for m in metrics_2]

        try:
            # w, p = ttest_rel(m1, m2)
            w, p = wilcoxon(x=m1, y=m2, alternative="greater", zero_method="zsplit")
        except ValueError:
            w, p = 0, 1  # Assign default values on error

        # Calculate CIs
        m1_mean = np.mean(m1)
        m1_ci_lower = np.percentile(m1, 2.5)
        m1_ci_upper = np.percentile(m1, 97.5)
        m2_mean = np.mean(m2)
        m2_ci_lower = np.percentile(m2, 2.5)
        m2_ci_upper = np.percentile(m2, 97.5)

        # Store results in a dictionary
        results.append({
            "Test_Set": test_set_name.upper(),
            "Metric": metric_name.upper(),
            "Model_1_Name": model1_name,
            "Model_2_Name": model2_name,
            "p_value": p,
            "Effect_Size_W": w,
            "Model_1_Mean": m1_mean,
            "Model_1_CI_Lower": m1_ci_lower,
            "Model_1_CI_Upper": m1_ci_upper,
            "Model_2_Mean": m2_mean,
            "Model_2_CI_Lower": m2_ci_lower,
            "Model_2_CI_Upper": m2_ci_upper,
        })

    return results


if __name__ == "__main__":
    INFO = {
        "total": {
            "y_true": total_y_true,
            # "mbest_preds": total_y_pred_mbest,
            # "msimplified_preds": total_y_pred_msimplified,
            "dis": total_y_pred_thompson,
            "X": pd.concat([VERONA_X, FULL_PRODROMAL_X]),
            "y": pd.concat([VERONA_y, FULL_PRODROMAL_y])
        },
        "verona": {
            "y_true": y_true_verona,
            # "mbest_preds": preds_mbest_verona["y_pred"],
            # "msimplified_preds": preds_msimplfied_verona["y_pred"],
            "dis": preds_thompson_verona,
            "X": VERONA_X,
            "y": VERONA_y
        },
        "full_prodromal": {
            "y_true": y_true_full_prodromal,
            # "mbest_preds": preds_mbest_full_prodromal["y_pred"],
            # "msimplified_preds": preds_msimplified_full_prodromal["y_pred"],
            "dis": preds_thompson_full_prodromal,
            "X": FULL_PRODROMAL_X,
            "y": FULL_PRODROMAL_y
        }
    }

    all_results_mbest = []
    all_results_msimplified = []
    all_results_thompson = []

    for test_set_name, data in INFO.items():
        print(f"\n\n=== Comparing on {test_set_name.upper()} test set ===\n")
        y_true = data["y_true"]
        mbest_preds = data.get("mbest_preds", None)
        msimplified_preds = data.get("msimplified_preds", None)
        thompson = data.get("dis", None)
        X = data["X"]
        y = data["y"]

        assert len(y_true) == len(y), f"Length mismatch between y_true and y ({len(y_true)} vs {len(y)})"

        for feature in SINGLE_VARIABLES:
            if mbest_preds is not None:
                # compare with mbest model
                print(f"Comparing mbest model (Model 1) with single variable model {feature} (Model 2) on {test_set_name.upper()} test set:")
                single_var_preds = make_prediction_for_single_variable(X, feature)
                if len(single_var_preds) != len(y_true):
                    print("Heyo! Length mismatch between single variable predictions and true labels.")
                    _y_true = y_true.loc[single_var_preds.index]
                else:
                    _y_true = y_true
                results = compare_by_bootstrapping(_y_true, mbest_preds, single_var_preds.values, "MBest", feature, test_set_name)
                all_results_mbest.extend(results)
                print("-" * 3)

            elif msimplified_preds is not None:
                # compare with msimplified model
                print(f"Comparing msimplified model (Model 1) with single variable model {feature} (Model 2) on {test_set_name.upper()} test set:")
                single_var_preds = make_prediction_for_single_variable(X, feature)
                if len(single_var_preds) != len(y_true):
                    print("Heyo! Length mismatch between single variable predictions and true labels.")
                    _y_true = y_true.loc[single_var_preds.index]
                else:
                    _y_true = y_true
                results = compare_by_bootstrapping(_y_true, mbest_preds, single_var_preds.values, "MSimplified", feature, test_set_name)
                all_results_msimplified.extend(results)
                print("-" * 50, "\n")

            elif thompson is not None:
                # compare with thompson model
                print(f"Comparing Thompson model (Model 1) with single variable model {feature} (Model 2) on {test_set_name.upper()} test set:")
                single_var_preds = make_prediction_for_single_variable(X, feature)
                if len(single_var_preds) != len(y_true):
                    print("Heyo! Length mismatch between single variable predictions and true labels.")
                    _y_true = y_true.loc[single_var_preds.index]
                else:
                    _y_true = y_true
                results = compare_by_bootstrapping(_y_true, single_var_preds.values, thompson, feature, "DIS_Thompson", test_set_name)
                all_results_thompson.extend(results)
                print("-" * 50, "\n")

    if mbest_preds is not None:
        # Final step: Convert the list of results to a DataFrame and save to CSV
        results_df = pd.DataFrame(all_results_mbest)
        OUTPUT_CSV_PATH = "MBest_model_comparison_results_wilcoxon.csv"
        results_df.to_csv(OUTPUT_CSV_PATH, index=False)
        print(f"\n✅ MBest comparison results saved to: {OUTPUT_CSV_PATH}")
    if msimplified_preds is not None:
        # Final step: Convert the list of results to a DataFrame and save to CSV
        results_df = pd.DataFrame(all_results_msimplified)
        OUTPUT_CSV_PATH = "MSimplfied_model_comparison_results_wilcoxon.csv"
        results_df.to_csv(OUTPUT_CSV_PATH, index=False)
        print(f"\n✅ MSimplfied comparison results saved to: {OUTPUT_CSV_PATH}")
    if thompson is not None:
        # Final step: Convert the list of results to a DataFrame and save to CSV
        results_df = pd.DataFrame(all_results_thompson)
        OUTPUT_CSV_PATH = "DIS_model_comparison_results_wilcoxon.csv"
        results_df.to_csv(OUTPUT_CSV_PATH, index=False)
        print(f"\n✅ DIS comparison results saved to: {OUTPUT_CSV_PATH}")


