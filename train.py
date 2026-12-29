import numpy as np
import torch
import torch.nn as nn
from scene_gen import generate_dataset, CLASSES
from model import MiniPointNet, to_batch

torch.manual_seed(0)

def main():
    X_train, y_train = generate_dataset(n_per_class=300)
    X_val, y_val = generate_dataset(n_per_class=60)

    model = MiniPointNet(n_classes=len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    Xb_train = to_batch(X_train)
    yb_train = torch.from_numpy(y_train)
    Xb_val = to_batch(X_val)
    yb_val = torch.from_numpy(y_val)

    n = len(Xb_train)
    batch_size = 32
    for epoch in range(30):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0
        for i in range(0, n, batch_size):
            idx = perm[i:i+batch_size]
            opt.zero_grad()
            out = model(Xb_train[idx])
            loss = crit(out, yb_train[idx])
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        if (epoch + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                val_acc = (model(Xb_val).argmax(1) == yb_val).float().mean().item()
            print(f"epoch {epoch+1:2d}  loss={total_loss/n:.4f}  val_acc={val_acc:.3f}")

    torch.save(model.state_dict(), "/home/kosaksi/llm_lidar_fault/results/model.pt")
    print("Saved model.")

if __name__ == "__main__":
    main()
