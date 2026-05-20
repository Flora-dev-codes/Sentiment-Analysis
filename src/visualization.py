
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)


class MetricsVisualizer:

    def __init__(
        self,
        true_labels,
        predictions,
        class_names=None
    ):

        self.true_labels = true_labels

        self.predictions = predictions

        self.class_names = class_names if class_names else ["0", "1", "2"]

    def plot_confusion_matrix(self):

        cm = confusion_matrix(
            self.true_labels,
            self.predictions
        )

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=self.class_names
        )

        fig, ax = plt.subplots(figsize=(6, 6))

        disp.plot(
            cmap="Blues",
            values_format="d",
            ax=ax
        )

        plt.title("Confusion Matrix")

        plt.show()

    def plot_prediction_distribution(self):

        plt.figure(figsize=(7, 4))

        plt.hist(
            self.predictions,
            bins=3,
            rwidth=0.8
        )

        plt.xticks(
            [0, 1, 2],
            self.class_names
        )

        plt.xlabel("Class")

        plt.ylabel("Count")

        plt.title("Prediction Distribution")

        plt.show()

    def plot_true_vs_pred_distribution(self):

        plt.figure(figsize=(7, 4))

        plt.hist(
            self.true_labels,
            bins=3,
            alpha=0.5,
            label="True",
            rwidth=0.8
        )

        plt.hist(
            self.predictions,
            bins=3,
            alpha=0.5,
            label="Predicted",
            rwidth=0.8
        )

        plt.xticks(
            [0, 1, 2],
            self.class_names
        )

        plt.xlabel("Class")

        plt.ylabel("Count")

        plt.title("True vs Predicted Distribution")

        plt.legend()

        plt.show()

    def run(self):

        self.plot_confusion_matrix()

        self.plot_prediction_distribution()

        self.plot_true_vs_pred_distribution()