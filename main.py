from src.constants import *
from src.train import Trainer
from src.visualization import MetricsVisualizer
from src.dataset import getLoader
from src.model import BERTweetClassifier


def main():

    print("\nLoading data...")
    train_loader, test_loader = getLoader()

    model = BERTweetClassifier()

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader
    )

    results = trainer.run()

    print("\nTraining completed.")

    visualizer = MetricsVisualizer(
        true_labels=results["true_labels"],
        predictions=results["predictions"],
        class_names=["0", "1", "2"]
    )

    visualizer.run()



if __name__ == "__main__":

    main()