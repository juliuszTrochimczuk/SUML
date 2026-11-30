import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.predict import makePrediction


def test_prediction_returns_valid_class():
    features = [[5.1, 3.5, 1.4, 0.2]]
    result = makePrediction(features)
    assert isinstance(result[0], np.int64)
    assert result[0] in {0, 1, 2}
