import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim

from models.realnvp import RealNVP
from preprocessing.lisa_preprocessor import preprocess_data
def train_model(data, epochs=100, batch_size=128, learning_rate=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, scaler, raw = preprocess_data(data)
    dataset = TensorDataset(X)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    input_dim = X.shape[1]
    model = RealNVP(dim=input_dim, hidden_dim=256).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0
        for batch in dataloader:
            x = batch[0].to(device)
            z, log_det = model(x)
            log_prob = -0.5 * torch.sum(z**2, dim=1) + log_det
            loss = -log_prob.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)

        avg_loss = total_loss / len(dataloader.dataset)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs}, Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "trained_realnvp.pth")
    print("Model saved as trained_realnvp.pth")

    return model, scaler
