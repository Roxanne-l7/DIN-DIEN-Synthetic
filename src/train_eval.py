import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

def train_model(model, train_loader, test_loader, epochs=5, lr=0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    train_losses, test_aucs = [], []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["user"], batch["history"], batch["candidate"])
            loss = criterion(logits, batch["label"])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        train_losses.append(epoch_loss / len(train_loader))

        # evaluation
        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                logits = model(batch["user"], batch["history"], batch["candidate"])
                preds.extend(torch.sigmoid(logits).cpu().numpy())
                labels.extend(batch["label"].cpu().numpy())
        auc = roc_auc_score(labels, preds)
        test_aucs.append(auc)
        print(f"Epoch {epoch+1}: Loss={train_losses[-1]:.4f}, AUC={auc:.4f}")

    return train_losses, test_aucs

def plot_results(din_loss, din_auc, dien_loss, dien_auc):
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(din_loss, label="DIN Loss")
    plt.plot(dien_loss, label="DIEN Loss")
    plt.legend()
    plt.title("Loss Curve")

    plt.subplot(1,2,2)
    plt.plot(din_auc, label="DIN AUC")
    plt.plot(dien_auc, label="DIEN AUC")
    plt.legend()
    plt.title("AUC Curve")

    plt.show()
