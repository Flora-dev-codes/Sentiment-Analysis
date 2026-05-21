import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from src.constants import *

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    normalization=True
)

# Load already separated train and test datasets
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

print("\nTRAIN LABEL DISTRIBUTION:\n")

distribution = (
    train_df["label"]
    .value_counts(normalize=True)
    * 100
)

print(distribution)


class TweetDataset(Dataset):

    def __init__(self, dataframe, has_labels=True):
        self.texts = dataframe["full_text"].tolist()
        self.has_labels = has_labels

        if has_labels:
            self.labels = dataframe["label"].tolist()

    def __getitem__(self, idx):

        text = str(self.texts[idx])

        encoding = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        item = {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten()
        }

        if self.has_labels:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)

        return item

train_dataset = TweetDataset(train_df, has_labels=True)
test_dataset = TweetDataset(test_df, has_labels=False)


def getLoader():

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, test_loader