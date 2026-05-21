import pandas as pd
import torch

from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler        
)

from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
from src.constants import *

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    normalization=True
)
df = pd.read_csv(CSV_PATH)

print("\nFULL LABEL DISTRIBUTION:\n")
distribution = (
    df["label"]
    .value_counts(normalize=True)
    * 100
)
print(distribution)

train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=df["label"]
)
print("\nTRAIN SIZE:", len(train_df))
print("TEST SIZE:", len(test_df))

class TweetDataset(Dataset):

    def __init__(self, dataframe):
        self.texts = dataframe["full_text"].tolist()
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
        item["label"] = torch.tensor(
            self.labels[idx],
            dtype=torch.long
        )
        return item

    def __len__(self):
        return len(self.texts)

train_dataset = TweetDataset(train_df)
test_dataset = TweetDataset(test_df)

def getSampler(dataset):
    labels = torch.tensor(dataset.labels)
    class_counts = torch.bincount(labels)
    class_weights = 1.0 / class_counts.float()
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

def getLoader():
    sampler = getSampler(train_dataset)      

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,                     
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, test_loader