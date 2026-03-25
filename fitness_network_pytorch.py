import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim


torch.manual_seed(42)


def load_dataset(csv_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    features: list[list[float]] = []
    labels: list[list[float]] = []

    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            features.append(
                [
                    float(row["hours_exercise"]),
                    float(row["protein"]),
                ]
            )
            labels.append([float(row["is_fitness"])])

    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    return X, y


# ============================================
# 2. Modelo
# ============================================
class TinyFitnessNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        # Capa oculta:
        # 2 inputs -> 2 neuronas
        self.hidden = nn.Linear(in_features=2, out_features=2)

        # Activación no lineal
        self.relu = nn.ReLU()

        # Capa de salida:
        # 2 neuronas ocultas -> 1 salida
        self.output = nn.Linear(in_features=2, out_features=1)

        # Activación final para probabilidad 0..1
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hidden(x)   # combinación lineal: w*x + b
        x = self.relu(x)     # activación
        x = self.output(x)   # otra combinación lineal
        x = self.sigmoid(x)  # salida como probabilidad
        return x


def main() -> None:
    # ============================================
    # 1. Dataset
    # ============================================
    dataset_path = Path(__file__).resolve().parent / "input.csv"
    X, y = load_dataset(dataset_path)

    print(f"Dataset cargado desde: {dataset_path.name}")
    print(f"Total de ejemplos: {len(X)}")

    # ============================================
    # 3. Instanciación
    # ============================================
    model = TinyFitnessNetwork()

    # Loss para clasificación binaria
    criterion = nn.BCELoss()

    # Optimizador: gradient descent
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    # ============================================
    # 4. Entrenamiento
    # ============================================
    epochs = 200

    for epoch in range(epochs):
        # Forward pass
        y_hat = model(X)

        # Loss
        loss = criterion(y_hat, y)

        # Limpiar gradientes previos
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update de pesos y bias
        optimizer.step()

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1:03d} | Loss: {loss.item():.6f}")

    # ============================================
    # 5. Predicciones
    # ============================================
    with torch.no_grad():
        test_samples = torch.tensor(
            [
                [0.5, 0.0],
                [2.0, 1.0],
                [3.5, 1.0],
                [1.0, 0.0],
                [2.2, 0.0],
                [1.2, 1.0],
            ],
            dtype=torch.float32,
        )

        predictions = model(test_samples)

        print("\nPredicciones:")
        for sample, pred in zip(test_samples, predictions):
            print(
                f"Input (ejercicio={sample[0].item():.1f}, "
                f"proteína={sample[1].item():.1f}) "
                f"-> prob_fitness={pred.item():.4f}"
            )


if __name__ == "__main__":
    main()
