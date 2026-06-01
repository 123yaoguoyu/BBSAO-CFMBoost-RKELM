"""Minimal smoke test for the public demo package."""

from bbsao_cfmboost_rkelm import CFMBoostRKELM
from bbsao_cfmboost_rkelm.data_utils import load_tabular_dataset


def test_public_demo_runs():
    X_train, X_test, y_train, y_test, _ = load_tabular_dataset(None, random_state=7)
    model = CFMBoostRKELM(
        n_estimators=2,
        bbsao_pop_size=4,
        bbsao_max_iter=2,
        random_state=7,
        verbose=False,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    assert pred.shape == y_test.shape
