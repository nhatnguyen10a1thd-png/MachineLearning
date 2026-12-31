"""Đối chiếu 200 bước Softmax với autograd trên train."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def baseline(X_train, labels):
    x = F.pad(X_train, (0, 1), value=1)
    y = F.one_hot(labels, num_classes=37).float()
    w = torch.zeros(x.size(1), 37, device=x.device)
    library = torch.nn.Linear(x.size(1), 37, bias=False, device=x.device)
    library.weight.zero_()
    optimizer = torch.optim.SGD(library.parameters(), lr=5.0)
    history = []
    for step in range(1, 201):
        # Tự tính softmax ổn định và gradient của Cross-Entropy.
        z = x @ w
        exp_z = (z - z.max(dim=1, keepdim=True).values).exp()
        p = exp_z / exp_z.sum(dim=1, keepdim=True)
        gradient = x.T @ (p - y) / len(x)
        w -= 5.0 * gradient

        with torch.enable_grad():
            optimizer.zero_grad()
            loss = F.cross_entropy(library(x), labels)
            loss.backward()
            optimizer.step()
        if step % 10 == 0:
            history.append((step, loss.item(), w.clone(), library.weight.T.clone()))
    return history
