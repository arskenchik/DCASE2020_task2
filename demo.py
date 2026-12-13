"""CPU smoke test with synthetic windows of five 128-bin feature frames."""

import torch
from torch.utils.data import DataLoader

from baseline import AutoEncoder, get_anomaly_score, train


def main():
    torch.manual_seed(42)
    dataset = torch.randn(64, 5 * 128)
    model = AutoEncoder(dataset.shape[1])
    optimizer = torch.optim.Adam(model.parameters())
    train(DataLoader(dataset, batch_size=16), model, torch.nn.MSELoss(), optimizer, "cpu")

    model.eval()
    with torch.no_grad():
        windows = torch.randn(10, dataset.shape[1])
        reconstruction = model(windows)
        score = get_anomaly_score(windows, reconstruction)
        assert reconstruction.shape == windows.shape
        assert torch.isfinite(score)
        print(f"Synthetic clip score: {score.item():.4f}")


if __name__ == "__main__":
    main()
