
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from torch.optim import AdamW

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocessing import load_and_prepare_data


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "spam.csv"
MODEL_PATH = PROJECT_DIR / "models" / "distilbert_spam"

MODEL_NAME = "distilbert-base-uncased"

BATCH_SIZE = 8
EPOCHS = 1
MAX_LENGTH = 96
LEARNING_RATE = 2e-5

DEVICE = torch.device("cpu")

print("Using device:", DEVICE)


# ==========================================
# 2. DATASET PYTORCH
# ==========================================

class SMSDataset(Dataset):

    def __init__(self, messages, labels, tokenizer):

        self.encodings = tokenizer(
            messages,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }

        item["labels"] = self.labels[index]

        return item


# ==========================================
# 3. PREPARATION DES DONNEES
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset introuvable : {DATA_PATH}"
    )

X_train, X_test, y_train, y_test = load_and_prepare_data(
    DATA_PATH
)

train_dataset = None
test_dataset = None


# ==========================================
# 4. CHARGEMENT DE DISTILBERT
# ==========================================

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("Loading pre-trained DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "HAM",
        1: "SPAM"
    },
    label2id={
        "HAM": 0,
        "SPAM": 1
    }
)

model.to(DEVICE)


# ==========================================
# 5. TOKENISATION
# ==========================================

print("\nTokenizing messages...")

train_dataset = SMSDataset(
    X_train,
    y_train,
    tokenizer
)

test_dataset = SMSDataset(
    X_test,
    y_test,
    tokenizer
)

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


# ==========================================
# 6. FINE-TUNING
# ==========================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nStarting Transfer Learning...")
print("Number of epochs:", EPOCHS)

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for step, batch in enumerate(train_loader):

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        if (step + 1) % 50 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"| Step {step + 1}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    average_loss = total_loss / len(train_loader)

    print(
        f"\nEpoch {epoch + 1} completed."
        f" Average Loss: {average_loss:.4f}"
    )


# ==========================================
# 7. EVALUATION
# ==========================================

print("\nEvaluating the model...")

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for batch in test_loader:

        labels = batch["labels"]

        inputs = {
            key: value.to(DEVICE)
            for key, value in batch.items()
            if key != "labels"
        }

        outputs = model(**inputs)

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )


accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\n========== RESULTS ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["HAM", "SPAM"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        all_labels,
        all_predictions
    )
)


# ==========================================
# 8. SAVE THE TRAINED MODEL
# ==========================================

MODEL_PATH.mkdir(
    parents=True,
    exist_ok=True
)

model.save_pretrained(MODEL_PATH)
tokenizer.save_pretrained(MODEL_PATH)

print("\nModel saved successfully!")
print("Location:", MODEL_PATH)
