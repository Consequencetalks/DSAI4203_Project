from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
NOTEBOOK_DIR = REPO_ROOT / "notebooks"
OUTPUT_DIR = REPO_ROOT / "outputs"
OOF_DIR = OUTPUT_DIR / "oof"
TEST_PRED_DIR = OUTPUT_DIR / "test_pred"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
LOG_DIR = OUTPUT_DIR / "logs"

SEED = 42
N_SPLITS = 5
TARGET = "diagnosed_diabetes"
ID_COL = "id"

for path in [NOTEBOOK_DIR, OOF_DIR, TEST_PRED_DIR, SUBMISSION_DIR, LOG_DIR]:
    path.mkdir(parents=True, exist_ok=True)

