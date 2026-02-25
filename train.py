import pandas as pd
import torch
import joblib
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
import matplotlib.pyplot as plt
import seaborn as sns

# ======================
# CONFIG
# ======================
DATA_PATH = "ielts_bot_dataset_expanded.csv"
MODEL_NAME = "/mnt/pool1/sharehome/laman/workspace/project_chatbox/distilbert_files"
SAVE_DIR = "./ielts_bot_model_retrained"
EPOCHS = 10  # Increase epochs
BATCH_SIZE = 16  # Increase batch size
LR = 5e-5  # Increase learning rate
MAX_LEN = 128  # Increase max length
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Path(SAVE_DIR).mkdir(exist_ok=True)

print(f"Device: {device}")
print(f"Training on: {device}")

# ======================
# 1. Load and Augment Dataset
# ======================
print(f"\nLoading dataset from {DATA_PATH}...")
df = pd.read_csv(DATA_PATH)

# Check if we need to augment the dataset
print(f"Original dataset size: {len(df)}")
print("\nOriginal distribution:")
print(df['intent'].value_counts())

# Data augmentation function
def augment_text(text):
    """Simple data augmentation by adding variations"""
    variations = []
    
    # Add question mark if not present
    if not text.endswith('?'):
        variations.append(text + '?')
    
    # Add please
    if 'please' not in text.lower():
        variations.append(f"Please {text.lower()}")
    
    # Add I want
    if not text.startswith(('i want', 'can you', 'could you')):
        variations.append(f"I want {text.lower()}")
    
    return variations[:2]  # Return max 2 variations

# Augment the dataset to have more examples
augmented_rows = []
for idx, row in df.iterrows():
    variations = augment_text(row['text'])
    for var in variations:
        augmented_rows.append({'text': var, 'intent': row['intent']})

if augmented_rows:
    aug_df = pd.DataFrame(augmented_rows)
    df = pd.concat([df, aug_df], ignore_index=True)

print(f"\nAfter augmentation: {len(df)} samples")
print("\nNew distribution:")
print(df['intent'].value_counts())

# ======================
# 2. Encode Labels
# ======================
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["intent"])
num_labels = len(label_encoder.classes_)

print(f"\nIntents: {label_encoder.classes_.tolist()}")
joblib.dump(label_encoder, f"{SAVE_DIR}/label_encoder.pkl")

# ======================
# 3. Train / Val / Test Split
# ======================
train_texts, temp_texts, train_labels, temp_labels = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.3,
    stratify=df["label"],
    random_state=42
)

val_texts, test_texts, val_labels, test_labels = train_test_split(
    temp_texts,
    temp_labels,
    test_size=0.5,
    stratify=temp_labels,
    random_state=42
)

print(f"\nTrain size: {len(train_texts)}")
print(f"Validation size: {len(val_texts)}")
print(f"Test size: {len(test_texts)}")

# ======================
# 4. Load Model & Tokenizer
# ======================
print(f"\nLoading model from {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels
)
model.to(device)

# ======================
# 5. Tokenization
# ======================
def tokenize(texts):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors=None
    )

print("Tokenizing texts...")
train_enc = tokenize(train_texts)
val_enc = tokenize(val_texts)
test_enc = tokenize(test_texts)

class IeltsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

train_loader = DataLoader(IeltsDataset(train_enc, train_labels), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(IeltsDataset(val_enc, val_labels), batch_size=BATCH_SIZE)
test_loader = DataLoader(IeltsDataset(test_enc, test_labels), batch_size=BATCH_SIZE)

# ======================
# 6. Optimizer & Scheduler
# ======================
optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)

total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps
)

# ======================
# 7. Training Loop with Metrics
# ======================
best_val_loss = float("inf")
best_val_acc = 0
patience = 5
patience_counter = 0

train_losses = []
val_losses = []
val_accuracies = []

print("\nStarting training...")
print("=" * 60)

for epoch in range(EPOCHS):
    # Training
    model.train()
    train_loss = 0
    
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    train_losses.append(train_loss)
    
    # Validation
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0
    val_preds = []
    val_true = []
    
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            val_loss += outputs.loss.item()
            
            preds = torch.argmax(outputs.logits, dim=1)
            val_correct += (preds == batch["labels"]).sum().item()
            val_total += len(batch["labels"])
            
            val_preds.extend(preds.cpu().numpy())
            val_true.extend(batch["labels"].cpu().numpy())
    
    val_loss /= len(val_loader)
    val_accuracy = val_correct / val_total
    
    val_losses.append(val_loss)
    val_accuracies.append(val_accuracy)
    
    print(f"Epoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f}")
    
    # Save best model
    if val_accuracy > best_val_acc:
        best_val_acc = val_accuracy
        best_val_loss = val_loss
        model.save_pretrained(SAVE_DIR)
        tokenizer.save_pretrained(SAVE_DIR)
        print(f"  ✅ New best model saved! (Accuracy: {val_accuracy:.4f})")
        patience_counter = 0
    else:
        patience_counter += 1
    
    if patience_counter >= patience:
        print(f"\nEarly stopping triggered after {epoch+1} epochs")
        break

print(f"\n✅ Training complete! Best validation accuracy: {best_val_acc:.4f}")

# ======================
# 8. Test Evaluation
# ======================
print("\n" + "=" * 60)
print("TEST SET EVALUATION")
print("=" * 60)

model.eval()
all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        preds = torch.argmax(outputs.logits, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch["labels"].cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))

# Calculate confidence statistics
confidences = [max(probs) for probs in all_probs]
avg_confidence = np.mean(confidences)
print(f"\nAverage confidence on test set: {avg_confidence:.4f}")
print(f"Min confidence: {min(confidences):.4f}")
print(f"Max confidence: {max(confidences):.4f}")

# Find optimal threshold
thresholds = np.arange(0.1, 1.0, 0.05)
best_threshold = 0.5
best_f1 = 0

for thresh in thresholds:
    correct = 0
    total = 0
    for pred, label, prob in zip(all_preds, all_labels, all_probs):
        if max(prob) >= thresh:
            total += 1
            if pred == label:
                correct += 1
    
    if total > 0:
        acc = correct / total
        if acc > best_f1 and total > len(all_preds) * 0.5:  # At least 50% predictions
            best_f1 = acc
            best_threshold = thresh

print(f"\nRecommended confidence threshold: {best_threshold:.2f}")
print(f"With this threshold, {sum(1 for p in all_probs if max(p) >= best_threshold)}/{len(all_probs)} predictions would be accepted")

# ======================
# 9. Save config with optimal threshold
# ======================
with open(f"{SAVE_DIR}/config.txt", "w") as f:
    f.write(f"CONFIDENCE_THRESHOLD={best_threshold}\n")
    f.write(f"MAX_LEN={MAX_LEN}\n")
    f.write(f"MODEL_NAME={MODEL_NAME}\n")
    f.write(f"BEST_VAL_ACC={best_val_acc:.4f}\n")

print(f"\n✅ Configuration saved to {SAVE_DIR}/config.txt")