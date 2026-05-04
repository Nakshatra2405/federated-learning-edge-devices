import flwr as fl
import torch
import torch.nn as nn
from model import MNISTNet
from utils import load_data

# -----------------------------------------------
# CHANGE THIS: 1 for Pi 1, 2 for Pi 2
CLIENT_ID = 1
# -----------------------------------------------

SERVER_ADDRESS = "192.168.29.124:8080"   # update to your laptop's IP
DEVICE = torch.device("cpu")


class MNISTClient(fl.client.NumPyClient):

    def __init__(self, client_id: int):
        self.client_id = client_id
        self.model = MNISTNet().to(DEVICE)
        self.train_loader, self.test_loader = load_data(client_id)
        self.criterion = nn.CrossEntropyLoss()

    def get_parameters(self, config):
        """Return current model weights as numpy arrays."""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        """Load global model weights from server."""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        """Train locally and return updated weights."""
        self.set_parameters(parameters)

        epochs = config.get("local_epochs", 1)
        server_round = config.get("server_round", 0)

        print(f"\n[Client {self.client_id}] Round {server_round} | "
              f"Training for {epochs} epoch(s)...")

        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=0.01,
            momentum=0.9,
            weight_decay=1e-4
        )

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0

            for images, labels in self.train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            acc = correct / total
            avg_loss = total_loss / len(self.train_loader)
            print(f"  Epoch {epoch+1}/{epochs} | "
                  f"Loss: {avg_loss:.4f} | Acc: {acc:.4f}")

        return (
            self.get_parameters(config={}),
            len(self.train_loader.dataset),
            {}
        )

    def evaluate(self, parameters, config):
        """Evaluate global model on local test data."""
        self.set_parameters(parameters)
        self.model.eval()

        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        accuracy = correct / total
        avg_loss = total_loss / len(self.test_loader)

        print(f"[Client {self.client_id}] Eval | "
              f"Loss: {avg_loss:.4f} | Acc: {accuracy:.4f}")

        return avg_loss, len(self.test_loader.dataset), {
            "accuracy": accuracy,
            "loss": avg_loss
        }


if __name__ == "__main__":
    print(f"Starting MNIST Flower client {CLIENT_ID}")
    print(f"Connecting to server at {SERVER_ADDRESS}\n")

    fl.client.start_numpy_client(
        server_address=SERVER_ADDRESS,
        client=MNISTClient(client_id=CLIENT_ID),
    )
