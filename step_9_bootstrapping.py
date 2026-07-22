import pandas as pd
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from scipy.stats import wilcoxon
from scipy.stats import ttest_rel
np.random.seed(42)


PRED_PATH = "/home/mwynen/data/MSDT/results/test_predictions"
preds_mbest_verona = pd.read_csv(PRED_PATH + "_mbest_verona.csv")
# preds_mbest_prodromal = pd.read_csv(PRED_PATH + "_mbest_prodromal.csv")
preds_mbest_full_prodromal = pd.read_csv(PRED_PATH + "_mbest_full_prodromal.csv")
preds_msimplfied_verona = pd.read_csv(PRED_PATH + "_msimplified_verona.csv")
# preds_msimplified_prodromal = pd.read_csv(PRED_PATH + "_msimplified_prodromal.csv")
preds_msimplified_full_prodromal = pd.read_csv(PRED_PATH + "_msimplified_full_prodromal.csv")
# total_y_true = np.concatenate([preds_mbest_verona["diagnosis"], preds_mbest_prodromal["diagnosis"]])
# total_y_pred_thompson = np.concatenate([preds_mbest_verona["Thompson"], preds_mbest_prodromal["Thompson"]])
# total_y_pred_mbest = np.concatenate([preds_mbest_verona["y_pred"], preds_mbest_prodromal["y_pred"]])
total_y_true = np.concatenate([preds_mbest_verona["diagnosis"], preds_mbest_full_prodromal["diagnosis"]])
total_y_pred_thompson = np.concatenate([preds_mbest_verona["Thompson"], preds_mbest_full_prodromal["Thompson"]])
total_y_pred_mbest = np.concatenate([preds_mbest_verona["y_pred"], preds_mbest_full_prodromal["y_pred"]])
total_y_pred_msimplified = np.concatenate([preds_msimplfied_verona["y_pred"], preds_msimplified_full_prodromal["y_pred"]])


def compare_by_bootstrapping(y_true, y_pred_1, y_pred_2, n=1000):
    """
    Bootstrap the given model
    :param y_true: GT labels
    :param y_pred: predicted probabilities
    :param n: number of iterations
    :return: list of metrics
    """
    metrics_1 = []
    metrics_2 = []
    metrics = [metrics_1, metrics_2]
    y_pred = [y_pred_1, y_pred_2]
    for _ in range(n):
        indices = np.random.choice(range(len(y_true)), len(y_true), replace=True)
        y_true_boot = y_true[indices]
        for i, y_pred_ in enumerate(y_pred):
            y_pred_boot = y_pred_[indices]
            f1 = f1_score(y_true_boot, y_pred_boot)
            precision = precision_score(y_true_boot, y_pred_boot)
            balanced_accuracy = balanced_accuracy_score(y_true_boot, y_pred_boot)
            tn, fp, fn, tp = confusion_matrix(y_true_boot, y_pred_boot).ravel()
            sensitivity = tp / (tp + fn) if tp + fn > 0 else 0
            specificity = tn / (tn + fp) if tn + fp > 0 else 0
            metrics[i].append({
                "f1": f1 * 100,
                "precision": precision * 100,
                "balanced_accuracy": balanced_accuracy * 100,
                "sensitivity": sensitivity * 100,
                "specificity": specificity * 100
            })

    # One sided wilcoxon signed rank test
    for metric_name in ["balanced_accuracy", "precision", "sensitivity", "specificity", "f1"]:
        print(f"Wilcoxon signed rank test for {metric_name}:")
        m1 = [m[metric_name] for m in metrics_1]
        m2 = [m[metric_name] for m in metrics_2]
        try:
            w, p = wilcoxon(x=m1, y=m2, alternative="greater", zero_method="zsplit")
            # # t-test
            # w, p = ttest_rel(m1, m2)
        except ValueError:
            w, p = 0, 1
        print(f"p-value: {p}")
        print(f"Effect size: {w}")
        # print CI for both models
        m1_mean = np.mean(m1)
        m1_ci_lower = np.percentile(m1, 2.5)
        m1_ci_upper = np.percentile(m1, 97.5)
        m2_mean = np.mean(m2)
        m2_ci_lower = np.percentile(m2, 2.5)
        m2_ci_upper = np.percentile(m2, 97.5)
        print(f"Model 1: {m1_mean:.2f} [{m1_ci_lower:.2f}, {m1_ci_upper:.2f}]")
        print(f"Model 2: {m2_mean:.2f} [{m2_ci_lower:.2f}, {m2_ci_upper:.2f}]")
        print()

print("*** Comparison between MBEST and Thompson (TOTAL TEST SET) ***")
compare_by_bootstrapping(total_y_true, total_y_pred_mbest, total_y_pred_thompson)
print("-" * 50, "\n")

print("*** Comparison between MSIMPLIFIED and Thompson (TOTAL TEST SET) ***")
compare_by_bootstrapping(total_y_true, total_y_pred_msimplified, total_y_pred_thompson)
print("-" * 50, "\n")


print("*** Comparison between MBEST and Thompson (VERONA) ***")
compare_by_bootstrapping(preds_mbest_verona["diagnosis"], preds_mbest_verona["y_pred"], preds_mbest_verona["Thompson"])
print("-" * 50, "\n")

print("*** Comparison between MSIMPLIFIED and Thompson (VERONA) ***")
compare_by_bootstrapping(preds_msimplfied_verona["diagnosis"], preds_msimplfied_verona["y_pred"], preds_msimplfied_verona["Thompson"])
print("-" * 50, "\n")

# print("*** Comparison between MBEST and Thompson (PRODROMAL) ***")
# compare_by_bootstrapping(preds_mbest_prodromal["diagnosis"], preds_mbest_prodromal["y_pred"], preds_mbest_prodromal["Thompson"])
# print("-" * 50, "\n")
#
# print("*** Comparison between MSIMPLIFIED and Thompson (PRODROMAL) ***")
# compare_by_bootstrapping(preds_msimplified_prodromal["diagnosis"], preds_msimplified_prodromal["y_pred"], preds_msimplified_prodromal["Thompson"])
# print("-" * 50, "\n")

print("*** Comparison between MBEST and Thompson (FULL PRODROMAL) ***")
compare_by_bootstrapping(preds_mbest_full_prodromal["diagnosis"], preds_mbest_full_prodromal["y_pred"], preds_mbest_full_prodromal["Thompson"])
print("-" * 50, "\n")

print("*** Comparison between MSIMPLIFIED and Thompson (FULL PRODROMAL) ***")
compare_by_bootstrapping(preds_msimplified_full_prodromal["diagnosis"], preds_msimplified_full_prodromal["y_pred"], preds_msimplified_full_prodromal["Thompson"])
print("-" * 50, "\n")

print("*** Comparison between MBEST and MSIMPLIFIED (FULL PRODROMAL) ***")
compare_by_bootstrapping(preds_mbest_full_prodromal["diagnosis"], preds_mbest_full_prodromal["y_pred"], preds_msimplified_full_prodromal["y_pred"])
print("-" * 50, "\n")
