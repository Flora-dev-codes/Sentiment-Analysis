import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from constants import *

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

    def __init__(self, dataframe):

        self.texts = dataframe["full_text"].tolist()
        self.labels = dataframe["label"].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):

        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "label": torch.tensor(label, dtype=torch.long)
        }


train_dataset = TweetDataset(train_df)
test_dataset = TweetDataset(test_df)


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