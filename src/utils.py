from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def calculate_metrics(labels, predictions):

    acc = accuracy_score(labels, predictions)

    f1 = f1_score(
        labels,
        predictions,
        average="macro"
    )

    cm = confusion_matrix(labels, predictions)

    report = classification_report(labels, predictions)

    return acc, f1, cm, report