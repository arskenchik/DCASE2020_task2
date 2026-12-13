# EE488C team baseline, shared with permission from aimabai.
import torch
from torch import nn
from sklearn import metrics
from tqdm import tqdm


class AutoEncoder(nn.Module):
  def __init__(self, input_dim):
    super(AutoEncoder, self).__init__()
    self.input_dim = input_dim
    self.encoder = nn.Sequential(
        nn.Linear(self.input_dim, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, 8),
        nn.BatchNorm1d(8),
        nn.ReLU()
    )
    self.decoder = nn.Sequential(
        nn.Linear(8, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Linear(128, self.input_dim)
    )

  def forward(self, x):
    latent = self.encoder(x)
    output = self.decoder(latent)
    return output


def train(dataloader, model, loss_fn, optimizer, device):
    size = len(dataloader.dataset)

    model.train()
    for batch, X in enumerate(dataloader):
      X = X.to(device)

      pred = model(X)               # Forward pass
      loss = loss_fn(pred, X)       # Calculate loss function

      optimizer.zero_grad()         # reset gradients
      loss.backward()               # Backward pass
      optimizer.step()              # Update model parameters

      if batch % 300 == 0:
        loss, current = loss.item(), batch * len(X)
        print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")


def get_anomaly_score(true, pred):
  error_mean = torch.mean(torch.square(true - pred), dim=1)
  anomaly_score = torch.max(error_mean)
  return anomaly_score


def test(test_dataset, model, y_true, device):
    y_pred = []

    model.eval()
    with torch.no_grad():
        for file_idx in tqdm(range(len(test_dataset)), desc='test data'):
            data = torch.tensor(test_dataset[file_idx], dtype=torch.float32).to(device)
            output = model(data)
            score = get_anomaly_score(data, output)
            y_pred.append(score.detach().cpu())

    auc = metrics.roc_auc_score(y_true, y_pred)
    fpr, tpr, _ = metrics.roc_curve(y_true, y_pred)

    return auc, fpr, tpr, y_pred
