import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

def load_data(client_id: int, batch_size: int = 64):
    """
    client_id = 1 -> digits 0-4
    client_id = 2 -> digits 5-9
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    if client_id == 1:
        allowed_classes = [0, 1, 2, 3, 4]
    else:
        allowed_classes = [5, 6, 7, 8, 9]

    train_indices = [
        i for i, (_, label) in enumerate(train_dataset)
        if label in allowed_classes
    ]
    test_indices = [
        i for i, (_, label) in enumerate(test_dataset)
        if label in allowed_classes
    ]

    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=batch_size,
        shuffle=True
    )
    test_loader = DataLoader(
        Subset(test_dataset, test_indices),
        batch_size=batch_size,
        shuffle=False
    )

    print(f"[Client {client_id}] Classes  : {allowed_classes}")
    print(f"[Client {client_id}] Train    : {len(train_indices)} samples")
    print(f"[Client {client_id}] Test     : {len(test_indices)} samples")

    return train_loader, test_loader