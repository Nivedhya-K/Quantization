import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, TensorDataset


def train_and_save(name, model_fn, save_path, epochs=1, use_synthetic_data=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"➡ Training {name} on CIFAR-10 (or synthetic) for {epochs} epoch(s) ({device})")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    if use_synthetic_data:
        # 🔷 Generate synthetic random data for testing
        print("⚠ Using synthetic random data instead of CIFAR-10")

        num_train = 50000
        num_test = 10000
        num_classes = 10

        X_train = torch.rand(num_train, 3, 224, 224)
        y_train = torch.randint(0, num_classes, (num_train,))
        train_dataset = TensorDataset(X_train, y_train)

        X_test = torch.rand(num_test, 3, 224, 224)
        y_test = torch.randint(0, num_classes, (num_test,))
        test_dataset = TensorDataset(X_test, y_test)

    else:
        # 🔷 Use real CIFAR-10 data
        train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=2)

    # Model
    model = model_fn(weights="DEFAULT")

    if "resnet" in name.lower():
        for p in model.parameters():
            p.requires_grad = False
        for p in model.layer4.parameters():
            p.requires_grad = True
        model.fc = nn.Linear(model.fc.in_features, 10)

    elif "mobilenetv2" in name.lower():
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 10)

    else:
        raise ValueError("Unsupported model type")

    model.to(device)
    model.train()

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    loss_history = []

    for epoch in range(epochs):
        total_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        loss_history.append(round(avg_loss, 4))
        print(f"✅ Epoch {epoch+1}/{epochs} completed - Avg Loss: {avg_loss:.4f}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save weights
    torch.save(model.state_dict(), save_path)
    print(f"✅ Saved model weights to {save_path}")

    # Final training accuracy
    print("\n🔍 Final Training Accuracy Check")
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    train_acc = round(100.0 * correct / total, 2)
    print(f"🎯 Training Accuracy: {train_acc:.2f}%")

    # Final test accuracy
    print("\n🔍 Final Test Accuracy Check")
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    test_acc = round(100.0 * correct / total, 2)
    print(f"🎯 Test Accuracy: {test_acc:.2f}%")

    # Save accuracies
    acc_file = save_path.replace(".pth", "_accuracy.json")
    with open(acc_file, "w") as f:
        json.dump({
            "training_accuracy": train_acc,
            "test_accuracy": test_acc
        }, f, indent=2)
    print(f"✅ Saved accuracies to {acc_file}")

    # Save loss history
    loss_file = save_path.replace(".pth", "_loss.json")
    with open(loss_file, "w") as f:
        json.dump(loss_history, f, indent=2)
    print(f"✅ Saved loss history to {loss_file}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()

    train_and_save(
        "Resnet-50",
        models.resnet50,
        "C:/Mini project/HQ/dgh_web_old/model_fc_resnet50.pth",
        epochs=1,
        use_synthetic_data=False   # set to True to use random synthetic data
    )
