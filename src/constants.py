import torch


MODEL_NAME = "vinai/bertweet-base"

MAX_LENGTH = 128

BATCH_SIZE = 16

EPOCHS = 1

LEARNING_RATE = 2e-5

TRAIN_TEST_SPLIT = 0.2

RANDOM_SEED = 42

NUM_LABELS = 3

TEST_SIZE = 0.2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CSV_PATH = "data/train.csv"

MODEL_SAVE_PATH = "bertweet_model.pt"