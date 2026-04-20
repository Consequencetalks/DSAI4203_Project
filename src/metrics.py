from sklearn.metrics import roc_auc_score


def auc_score(y_true, y_prob) -> float:
    """Competition metric wrapper."""
    return float(roc_auc_score(y_true, y_prob))

