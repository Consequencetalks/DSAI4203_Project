from sklearn.model_selection import StratifiedKFold

from src.config import N_SPLITS, SEED


def make_folds(y, n_splits: int = N_SPLITS, seed: int = SEED) -> StratifiedKFold:
    """Create the fixed cross-validation splitter for this competition."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

