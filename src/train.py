import torch
import torch.nn as nn

from tqdm import tqdm
from torch.optim import AdamW

from src.dataset import getLoader
from src.utils import calculate_metrics
from src.constants import *

train_loader, test_loader = getLoader()

class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        test_loader
    ):
        self.model = model.to(DEVICE)
        self.train_loader = train_loader
        self.test_loader = test_loader

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=LEARNING_RATE
        )
        self.criterion = nn.CrossEntropyLoss()

    def train(self):
        for epoch in range(EPOCHS):
            self.model.train()
            total_loss = 0
            loop = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}"
            )

            for batch in loop:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                self.optimizer.zero_grad()
                outputs = self.model(
                    input_ids,
                    attention_mask
                )
                loss = self.criterion(
                    outputs,
                    labels
                )
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                loop.set_postfix(
                    loss=loss.item()
                )

                break 
            
            avg_loss = total_loss / len(self.train_loader)

            print(
                f"\nEpoch {epoch + 1} Loss: {avg_loss:.4f}"
            )
            
    def evaluate(self):
        self.model.eval()

        predictions = []
        true_labels = []

        with torch.no_grad():
            for batch in self.test_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                outputs = self.model(
                    input_ids,
                    attention_mask
                )
                preds = torch.argmax(
                    outputs,
                    dim=1
                )
                predictions.extend(
                    preds.cpu().numpy()
                )
                true_labels.extend(
                    labels.cpu().numpy()
                )

        acc, f1, cm, report = calculate_metrics(
            true_labels,
            predictions
        )

        print("\nAccuracy:", acc)
        print("\nMacro F1:", f1)
        print("\nConfusion Matrix:\n", cm)
        print("\nClassification Report:\n", report)

        return {
            "accuracy": acc,
            "macro_f1": f1,
            "confusion_matrix": cm,
            "classification_report": report,
            "true_labels": true_labels,
            "predictions": predictions
        }

    def save_model(self):
        torch.save(
            self.model.state_dict(),
            MODEL_SAVE_PATH
        )
        print("\nModel saved.")

    def run(self):
        self.train()
        results = self.evaluate()
        self.save_model()
        return results