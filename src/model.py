import torch.nn as nn

from transformers import AutoModel

from src.constants import *


class BERTweetClassifier(nn.Module):

    def __init__(self):

        super(BERTweetClassifier, self).__init__()

        self.bert = AutoModel.from_pretrained(MODEL_NAME)

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(
            self.bert.config.hidden_size,
            NUM_LABELS
        )

    def forward(self, input_ids, attention_mask):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        pooled_output = outputs.last_hidden_state[:, 0]

        pooled_output = self.dropout(pooled_output)

        logits = self.fc(pooled_output)

        return logits