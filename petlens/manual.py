"""Buổi 7–8. Tự tính xác suất, loss và gradient bằng phép toán mảng."""
import numpy as np


def sigmoid(z):
    z = np.clip(z, -80, 80)
    return 1 / (1 + np.exp(-z))


def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z)
    return exp_Z / exp_Z.sum(axis=1, keepdims=True)


def predict_proba(X, W, b):
    Z = X @ W + b
    return sigmoid(Z) if W.shape[1] == 1 else softmax(Z)


def predict(P):
    if P.shape[1] == 1:
        return (P[:, 0] >= 0.5).astype(int)
    return P.argmax(axis=1)


def cross_entropy(Y, P):
    log_p = np.log(np.clip(P, 1e-15, 1))
    if Y.shape[1] == 1:  # Buổi 7, Binary Cross-Entropy
        log_q = np.log(np.clip(1 - P, 1e-15, 1))
        return -(Y * log_p + (1 - Y) * log_q).mean()
    return -(Y * log_p).sum() / len(Y)  # Buổi 8, Cross-Entropy


def gradients(X, Y, P):
    error = P - Y
    dW = X.T @ error / len(X)
    db = error.mean(axis=0, keepdims=True)
    return dW, db


def accuracy(Y, P):
    # predict nhận cả nhãn thật (0/1 hoặc one-hot) và xác suất.
    return (predict(Y) == predict(P)).mean()


def fit(X, Y, lr, epochs, trace=None):
    """Y có 1 cột nhị phân hoặc K cột one-hot. like=X giữ mảng trên cùng thiết bị."""
    W = np.zeros((X.shape[1], Y.shape[1]), dtype=X.dtype, like=X)
    b = np.zeros((1, Y.shape[1]), dtype=X.dtype, like=X)
    history = []
    # Giữ W, b sau từng bước để validation có thể chọn epoch mà không học lại.
    weights = np.empty((epochs, *W.shape), dtype=X.dtype, like=X)
    biases = np.empty((epochs, *b.shape), dtype=X.dtype, like=X)
    for epoch in range(1, epochs + 1):
        # Cùng quy ước với Buổi 8. Đo trên train trước khi cập nhật.
        P = predict_proba(X, W, b)
        train_loss = float(cross_entropy(Y, P))
        train_acc = float(accuracy(Y, P))
        dW, db = gradients(X, Y, P)
        if trace is not None and epoch <= 3:
            # Theo dõi một hệ số và một bias thực sự tham gia dự đoán mẫu đầu.
            j = int(abs(X[0]).argmax())
            k = int(Y[0].argmax())
            trace.append(dict(epoch=epoch, j=j, k=k, x=float(X[0,j]), y=float(Y[0,k]),
                              z=float(X[0] @ W[:,k] + b[0,k]), p=float(P[0,k]),
                              W=float(W[j,k]), b=float(b[0,k]),
                              dW=float(dW[j,k]), db=float(db[0,k])))
        W = W - lr * dW
        b = b - lr * db
        if trace is not None and epoch <= 3:
            trace[-1].update(W_new=float(W[j,k]), b_new=float(b[0,k]))

        weights[epoch-1] = W
        biases[epoch-1] = b
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc))
    return weights, biases, history


def check_by_hand():
    """Một bước cập nhật với hai mẫu, hai đặc trưng và tốc độ học 0,1."""
    X = np.array([[1., 2.], [3., 0.]])
    for Y in [np.array([[1.], [0.]]), np.eye(3)[[0, 1]]]:
        W = np.zeros((2, Y.shape[1]))
        b = np.zeros((1, Y.shape[1]))
        P = predict_proba(X, W, b)
        dW, db = gradients(X, Y, P)
        weights, biases, _ = fit(X, Y, lr=0.1, epochs=1)
        W1, b1 = weights[0], biases[0]
        if Y.shape[1] == 1:
            np.testing.assert_allclose(W1, [[-0.05], [0.05]])
            np.testing.assert_allclose(b1, [[0.]])
        else:
            np.testing.assert_allclose(W1, np.array([[-1, 5, -4], [4, -2, -2]]) / 60)
            np.testing.assert_allclose(b1, np.array([[1, 1, -2]]) / 60)
        print("Logistic" if Y.shape[1] == 1 else "Softmax")
        print("X =", X, "Y =", Y, "Z =", X @ W + b, "P =", P, sep="\n")
        print("Loss =", cross_entropy(Y, P))
        print("dW =", dW, "db =", db, "W1 =", W1, "b1 =", b1, sep="\n")


if __name__ == "__main__":
    check_by_hand()
