"""Bản thư viện theo BTVN Buổi 7 và Buổi 8."""
from sklearn.linear_model import LogisticRegression


def fit(X, y):
    # Hai lớp dùng sigmoid. Với 37 lớp, lbfgs tối ưu Softmax đa lớp.
    # penalty=None tương đương C vô cùng trong bài Buổi 8.
    binary = len(set(y)) == 2
    model = LogisticRegression(
        solver="lbfgs", penalty=None, random_state=42,
        max_iter=1000 if binary else 2000,
        tol=1e-4 if binary else 1e-8
    )
    model.fit(X, y)
    return model


def predict_proba(model, X):
    P = model.predict_proba(X)
    if len(model.classes_) == 2:
        return P[:, 1:2]  # Xác suất thuộc lớp thú cưng, kích thước (N, 1)
    return P


def predict(model, X):
    if len(model.classes_) == 2:
        return (predict_proba(model, X)[:, 0] >= 0.5).astype(int)
    return model.predict(X)
