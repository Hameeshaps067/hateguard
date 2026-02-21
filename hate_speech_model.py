"""
╔══════════════════════════════════════════════════════════════════╗
║     HATE SPEECH DETECTION — FULL ENSEMBLE PIPELINE              ║
║     FastText + CNN + BiLSTM + Attention + XGBoost + LightGBM    ║
║     Run in Google Colab (GPU recommended)                        ║
╚══════════════════════════════════════════════════════════════════╝

SETUP (run this cell first in Colab):
    !pip install torch xgboost lightgbm scikit-learn pandas numpy tqdm
    
USAGE:
    1. Upload your CSV files to Colab
    2. Update FILE_EN and FILE_HI paths below
    3. Run all cells — models saved as .pt / .pkl
    4. Use predict() for inference
"""

# ─────────────────────────────────────────────────────────────────
# SECTION 1: IMPORTS & CONFIG
# ─────────────────────────────────────────────────────────────────
import os, re, time, pickle, random
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import LabelEncoder
import scipy.sparse as sp

import xgboost as xgb
import lightgbm as lgb

# ── Configuration ──────────────────────────────────────────────
FILE_EN   = "labeled_data__4_.csv"           # ← update path if needed
FILE_HI   = "Hindi_hate_speech_multi-labeled__4_.csv"

SEED      = 42
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model hyperparameters
VOCAB_SIZE    = 50000     # top N tokens in vocabulary
EMBED_DIM     = 128       # FastText-style embedding dimension
MAX_LEN       = 40        # max tweet length (tokens)
MIN_FREQ      = 1         # minimum token frequency (1 = include all)
SUBWORD_NGRAM = 3         # character n-gram size for subword embedding

# CNN
CNN_KERNELS   = [2, 3, 4, 5]   # multi-kernel sizes
CNN_FILTERS   = 128             # filters per kernel

# BiLSTM
LSTM_HIDDEN   = 128
LSTM_LAYERS   = 2
LSTM_DROPOUT  = 0.3

# Training
BATCH_SIZE    = 256
EPOCHS        = 20
LR            = 1e-3
WEIGHT_DECAY  = 1e-4
PATIENCE      = 4          # early stopping patience

# Ensemble weights
W_DEEP = 0.60
W_XGB  = 0.20
W_LGB  = 0.20

# Label mapping
LABEL2ID = {"abusive": 0, "offensive": 1, "neither": 2}
ID2LABEL = {0: "abusive", 1: "offensive", 2: "neither"}

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print(f"✅ Device: {DEVICE}")
print(f"✅ Config loaded")


# ─────────────────────────────────────────────────────────────────
# SECTION 2: TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r'RT\s+@\w+:\s*', '', text)    # remove retweet prefix
    text = re.sub(r'@\w+', '@user', text)          # normalize mentions
    text = re.sub(r'http\S+|www\S+', '', text)     # remove URLs
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()


def tokenize(text: str) -> list:
    """Simple whitespace + punctuation tokenizer."""
    tokens = re.findall(r"[\w']+|[^\w\s]", text)
    return tokens


def get_subword_tokens(token: str, n: int = SUBWORD_NGRAM) -> list:
    """
    FastText-style: add character n-grams as extra vocabulary items.
    e.g. 'hate' with n=3 → ['<ha', 'hat', 'ate', 'te>']
    """
    padded = f"<{token}>"
    return [padded[i:i+n] for i in range(len(padded) - n + 1)]


# ─────────────────────────────────────────────────────────────────
# SECTION 3: VOCABULARY BUILDER (FastText style)
# ─────────────────────────────────────────────────────────────────
class Vocabulary:
    def __init__(self, max_size=VOCAB_SIZE, min_freq=MIN_FREQ,
                 use_subwords=True, subword_ngram=SUBWORD_NGRAM):
        self.max_size    = max_size
        self.min_freq    = min_freq
        self.use_subwords= use_subwords
        self.ngram       = subword_ngram
        self.token2id    = {"<PAD>": 0, "<UNK>": 1}
        self.id2token    = {0: "<PAD>", 1: "<UNK>"}
        self.freq        = Counter()

    def build(self, texts: list):
        print("📖 Building vocabulary...")
        for text in tqdm(texts, desc="  Counting tokens"):
            tokens = tokenize(text)
            self.freq.update(tokens)
            if self.use_subwords:
                for tok in tokens:
                    self.freq.update(get_subword_tokens(tok, self.ngram))

        # Keep top max_size tokens above min_freq
        valid = [(t, f) for t, f in self.freq.items() if f >= self.min_freq]
        valid = sorted(valid, key=lambda x: -x[1])[:self.max_size - 2]

        for token, _ in valid:
            idx = len(self.token2id)
            self.token2id[token] = idx
            self.id2token[idx]   = token

        print(f"  Vocabulary size: {len(self.token2id):,} tokens")

    def encode(self, text: str, max_len: int = MAX_LEN) -> list:
        tokens = tokenize(text)[:max_len]
        ids = []
        for tok in tokens:
            if tok in self.token2id:
                ids.append(self.token2id[tok])
            elif self.use_subwords:
                # Average subword ids as fallback
                sub_ids = [self.token2id.get(s, 1)
                           for s in get_subword_tokens(tok, self.ngram)]
                ids.append(sub_ids[0] if sub_ids else 1)
            else:
                ids.append(1)   # <UNK>
        # Pad / truncate
        ids = ids[:max_len]
        ids += [0] * (max_len - len(ids))
        return ids

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)


# ─────────────────────────────────────────────────────────────────
# SECTION 4: PYTORCH DATASET
# ─────────────────────────────────────────────────────────────────
class TweetDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=MAX_LEN):
        self.encodings = [vocab.encode(t, max_len) for t in texts]
        self.labels    = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.encodings[idx], dtype=torch.long),
            torch.tensor(self.labels[idx],    dtype=torch.long)
        )


# ─────────────────────────────────────────────────────────────────
# SECTION 5: DEEP MODEL ARCHITECTURE
#
#   FastText Embedding (scratch)
#        ↓
#   Parallel CNN (kernels: 2,3,4,5) ──→ concat ──→ MaxPool
#        ↓
#   BiLSTM (2 layers)
#        ↓
#   Self-Attention
#        ↓
#   Dense → BatchNorm → Dropout → Softmax
# ─────────────────────────────────────────────────────────────────
class SelfAttention(nn.Module):
    """Scaled dot-product self-attention over sequence."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (batch, seq_len, hidden_dim)
        scores  = self.attn(x).squeeze(-1)          # (batch, seq_len)
        weights = F.softmax(scores, dim=-1)          # (batch, seq_len)
        context = (x * weights.unsqueeze(-1)).sum(1) # (batch, hidden_dim)
        return context, weights


class HateSpeechModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, cnn_kernels, cnn_filters,
                 lstm_hidden, lstm_layers, lstm_dropout, num_classes,
                 pad_idx=0):
        super().__init__()

        # ── 1. FastText-style Embedding (trained from scratch) ──
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        nn.init.xavier_uniform_(self.embedding.weight)

        # ── 2. Parallel CNN Block (multi-kernel) ──
        # Each kernel uses padding=k//2; even kernels (k=2,4) produce seq_len+1
        # We trim to seq_len in forward() to keep all outputs aligned
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(embed_dim, cnn_filters, kernel_size=k, padding=k//2),
                nn.BatchNorm1d(cnn_filters),
                nn.GELU()
            )
            for k in cnn_kernels
        ])
        cnn_out_dim = cnn_filters * len(cnn_kernels)  # concat all kernels

        # ── 3. BiLSTM Block ──
        self.bilstm = nn.LSTM(
            input_size  = cnn_out_dim,
            hidden_size = lstm_hidden,
            num_layers  = lstm_layers,
            batch_first = True,
            bidirectional = True,
            dropout     = lstm_dropout if lstm_layers > 1 else 0.0
        )
        lstm_out_dim = lstm_hidden * 2   # bidirectional

        # ── 4. Self-Attention Layer ──
        self.attention = SelfAttention(lstm_out_dim)

        # ── 5. Dense + BatchNorm + Dropout ──
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
            # ── 6. Softmax applied in loss (CrossEntropyLoss) ──
        )

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)                    # (batch, seq_len, embed_dim)
        emb = emb.permute(0, 2, 1)                 # (batch, embed_dim, seq_len) for Conv1d

        # Parallel CNN — trim all outputs to same seq_len before concat
        seq_len   = emb.size(2)
        conv_outs = [conv(emb)[:, :, :seq_len] for conv in self.convs]  # trim to seq_len
        cnn_out   = torch.cat(conv_outs, dim=1)          # (batch, filters*n_kernels, seq_len)
        cnn_out   = cnn_out.permute(0, 2, 1)             # (batch, seq_len, cnn_out_dim)

        # BiLSTM
        lstm_out, _ = self.bilstm(cnn_out)         # (batch, seq_len, lstm_hidden*2)

        # Self-Attention
        context, attn_weights = self.attention(lstm_out)  # (batch, lstm_hidden*2)

        # Classifier
        logits = self.classifier(context)          # (batch, num_classes)
        return logits, attn_weights


# ─────────────────────────────────────────────────────────────────
# SECTION 6: TRAINING UTILITIES
# ─────────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits, _ = model(X)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += len(y)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels, all_probs = [], [], []

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits, _ = model(X)
        loss = criterion(logits, y)

        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(1)

        total_loss += loss.item() * len(y)
        correct    += (preds == y).sum().item()
        total      += len(y)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return (total_loss / total, correct / total,
            np.array(all_preds), np.array(all_labels), np.array(all_probs))


def get_probs(model, loader, device):
    """Return softmax probabilities for ensemble."""
    model.eval()
    all_probs = []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            logits, _ = model(X)
            probs = F.softmax(logits, dim=-1)
            all_probs.extend(probs.cpu().numpy())
    return np.array(all_probs)


# ─────────────────────────────────────────────────────────────────
# SECTION 7: TF-IDF FEATURE BUILDER (for XGBoost + LightGBM)
# ─────────────────────────────────────────────────────────────────
def build_tfidf_features(X_train, X_test):
    """
    Word n-grams (1,3) + Char n-grams (2,5) combined.
    Returns sparse matrices.
    """
    print("  Fitting word TF-IDF...")
    word_tf = TfidfVectorizer(
        analyzer='word', ngram_range=(1, 3),
        max_features=80000, sublinear_tf=True, min_df=2
    )
    print("  Fitting char TF-IDF...")
    char_tf = TfidfVectorizer(
        analyzer='char_wb', ngram_range=(2, 5),
        max_features=80000, sublinear_tf=True, min_df=3
    )

    X_tr_word = word_tf.fit_transform(X_train)
    X_te_word = word_tf.transform(X_test)

    X_tr_char = char_tf.fit_transform(X_train)
    X_te_char = char_tf.transform(X_test)

    X_tr = sp.hstack([X_tr_word, X_tr_char])
    X_te = sp.hstack([X_te_word, X_te_char])

    print(f"  TF-IDF feature shape: {X_tr.shape}")
    return X_tr, X_te, word_tf, char_tf


# ─────────────────────────────────────────────────────────────────
# SECTION 8: XGBoost + LightGBM TRAINING
# ─────────────────────────────────────────────────────────────────
def train_xgboost(X_train, y_train, X_val, y_val):
    print("\n🌲 Training XGBoost...")
    model = xgb.XGBClassifier(
        n_estimators     = 500,
        max_depth        = 7,
        learning_rate    = 0.1,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        use_label_encoder= False,
        eval_metric      = 'mlogloss',
        random_state     = SEED,
        n_jobs           = -1,
        tree_method      = 'hist',   # fast histogram method
        early_stopping_rounds = 20
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50
    )
    val_preds = model.predict(X_val)
    acc = accuracy_score(y_val, val_preds)
    print(f"  XGBoost Val Accuracy: {acc*100:.2f}%")
    return model, acc


def train_lightgbm(X_train, y_train, X_val, y_val):
    print("\n⚡ Training LightGBM...")
    model = lgb.LGBMClassifier(
        n_estimators     = 500,
        max_depth        = 7,
        learning_rate    = 0.1,
        num_leaves       = 63,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        random_state     = SEED,
        n_jobs           = -1,
        verbose          = -1
    )
    callbacks = [lgb.early_stopping(20, verbose=False), lgb.log_evaluation(50)]
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=callbacks
    )
    val_preds = model.predict(X_val)
    acc = accuracy_score(y_val, val_preds)
    print(f"  LightGBM Val Accuracy: {acc*100:.2f}%")
    return model, acc


# ─────────────────────────────────────────────────────────────────
# SECTION 9: MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────────
def run_pipeline(dataset_name: str, filepath: str, save_prefix: str):
    print(f"\n{'═'*65}")
    print(f"  📂  {dataset_name}")
    print(f"{'═'*65}")

    # ── Load & clean ──
    df = pd.read_csv(filepath)
    df['clean'] = df['tweet'].apply(clean_text)
    X_all = df['clean'].values
    y_all = df['class'].values    # 0=abusive, 1=offensive, 2=neither

    # ── Split ──
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.20, random_state=SEED, stratify=y_all
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.10, random_state=SEED, stratify=y_train
    )
    print(f"\n  Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    # ════════════════════════════════════════
    # BLOCK A: DEEP MODEL (FastText+CNN+BiLSTM+Attention)
    # ════════════════════════════════════════
    print(f"\n{'─'*50}")
    print("  🧠  BLOCK A: Deep Model Training")
    print(f"{'─'*50}")

    # Build vocabulary
    vocab = Vocabulary(max_size=VOCAB_SIZE, min_freq=MIN_FREQ,
                       use_subwords=True, subword_ngram=SUBWORD_NGRAM)
    vocab.build(X_train.tolist())
    vocab.save(f"{save_prefix}_vocab.pkl")

    # Datasets & loaders
    train_ds = TweetDataset(X_train, y_train, vocab)
    val_ds   = TweetDataset(X_val,   y_val,   vocab)
    test_ds  = TweetDataset(X_test,  y_test,  vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # Model
    model = HateSpeechModel(
        vocab_size  = len(vocab.token2id),
        embed_dim   = EMBED_DIM,
        cnn_kernels = CNN_KERNELS,
        cnn_filters = CNN_FILTERS,
        lstm_hidden = LSTM_HIDDEN,
        lstm_layers = LSTM_LAYERS,
        lstm_dropout= LSTM_DROPOUT,
        num_classes = 3
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Model parameters: {total_params:,}")

    # Class weights (balanced)
    class_counts = np.bincount(y_train)
    class_weights = torch.tensor(
        len(y_train) / (3 * class_counts), dtype=torch.float
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    # Training loop with early stopping
    best_val_acc = 0.0
    patience_counter = 0

    print(f"\n  {'Epoch':>6} {'Train Loss':>12} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>10}")
    print(f"  {'─'*55}")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        vl_loss, vl_acc, _, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        print(f"  {epoch:>6} {tr_loss:>12.4f} {tr_acc*100:>9.2f}% {vl_loss:>10.4f} {vl_acc*100:>9.2f}%  ({time.time()-t0:.1f}s)")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            patience_counter = 0
            torch.save(model.state_dict(), f"{save_prefix}_deep_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n  ⏹  Early stopping at epoch {epoch} (patience={PATIENCE})")
                break

    # Load best model
    model.load_state_dict(torch.load(f"{save_prefix}_deep_model.pt", map_location=DEVICE))
    _, test_acc, test_preds, test_labels, deep_probs = evaluate(model, test_loader, criterion, DEVICE)
    print(f"\n  ✅ Deep Model Test Accuracy: {test_acc*100:.2f}%")

    # ════════════════════════════════════════
    # BLOCK B: XGBoost + LightGBM (TF-IDF)
    # ════════════════════════════════════════
    print(f"\n{'─'*50}")
    print("  📊  BLOCK B: Gradient Boosting Training")
    print(f"{'─'*50}")

    X_tr_tfidf, X_te_tfidf, word_tf, char_tf = build_tfidf_features(
        np.concatenate([X_train, X_val]), X_test
    )
    y_tr_combined = np.concatenate([y_train, y_val])

    # Split for early stopping
    X_tr_sp, X_val_sp, y_tr_sp, y_val_sp = train_test_split(
        X_tr_tfidf, y_tr_combined, test_size=0.1, random_state=SEED, stratify=y_tr_combined
    )

    xgb_model, xgb_acc = train_xgboost(X_tr_sp, y_tr_sp, X_val_sp, y_val_sp)
    lgb_model, lgb_acc = train_lightgbm(X_tr_sp, y_tr_sp, X_val_sp, y_val_sp)

    # Get test probabilities from boosting models
    xgb_probs = xgb_model.predict_proba(X_te_tfidf)   # (n_test, 3)
    lgb_probs = lgb_model.predict_proba(X_te_tfidf)   # (n_test, 3)

    xgb_test_acc = accuracy_score(test_labels, xgb_probs.argmax(1))
    lgb_test_acc = accuracy_score(test_labels, lgb_probs.argmax(1))
    print(f"\n  XGBoost Test Accuracy : {xgb_test_acc*100:.2f}%")
    print(f"  LightGBM Test Accuracy: {lgb_test_acc*100:.2f}%")

    # Save boosting models
    with open(f"{save_prefix}_xgb.pkl", 'wb') as f:
        pickle.dump(xgb_model, f)
    with open(f"{save_prefix}_lgb.pkl", 'wb') as f:
        pickle.dump(lgb_model, f)
    with open(f"{save_prefix}_tfidf.pkl", 'wb') as f:
        pickle.dump({'word': word_tf, 'char': char_tf}, f)

    # ════════════════════════════════════════
    # BLOCK C: WEIGHTED SOFT VOTING ENSEMBLE
    #   Deep: 60%  |  XGBoost: 20%  |  LightGBM: 20%
    # ════════════════════════════════════════
    print(f"\n{'─'*50}")
    print("  🎯  BLOCK C: Weighted Soft Voting Ensemble")
    print(f"{'─'*50}")
    print(f"  Weights → Deep: {W_DEEP*100:.0f}%  XGB: {W_XGB*100:.0f}%  LGB: {W_LGB*100:.0f}%")

    ensemble_probs = (W_DEEP * deep_probs +
                      W_XGB  * xgb_probs  +
                      W_LGB  * lgb_probs)

    ensemble_preds = ensemble_probs.argmax(1)
    ensemble_acc   = accuracy_score(test_labels, ensemble_preds)
    ensemble_f1    = f1_score(test_labels, ensemble_preds, average='macro')

    print(f"\n  🏆 Ensemble Test Accuracy : {ensemble_acc*100:.2f}%")
    print(f"  🏆 Ensemble Macro F1      : {ensemble_f1*100:.2f}%")

    # Detailed report
    print(f"\n  Classification Report:")
    print(classification_report(
        test_labels, ensemble_preds,
        target_names=['abusive', 'offensive', 'neither']
    ))

    # ── Per-class accuracy ──
    print(f"  {'─'*45}")
    print(f"  Individual Model Comparison:")
    print(f"  {'Model':<22} {'Accuracy':>10}")
    print(f"  {'─'*35}")
    print(f"  {'Deep (CNN+BiLSTM+Attn)':<22} {test_acc*100:>9.2f}%")
    print(f"  {'XGBoost (TF-IDF)':<22} {xgb_test_acc*100:>9.2f}%")
    print(f"  {'LightGBM (TF-IDF)':<22} {lgb_test_acc*100:>9.2f}%")
    print(f"  {'─'*35}")
    print(f"  {'Ensemble (60/20/20)':<22} {ensemble_acc*100:>9.2f}%  ← FINAL")
    print(f"  {'─'*45}")

    return {
        'dataset'         : dataset_name,
        'deep_acc'        : test_acc,
        'xgb_acc'         : xgb_test_acc,
        'lgb_acc'         : lgb_test_acc,
        'ensemble_acc'    : ensemble_acc,
        'ensemble_f1'     : ensemble_f1,
        'model'           : model,
        'vocab'           : vocab,
        'word_tf'         : word_tf,
        'char_tf'         : char_tf,
        'xgb_model'       : xgb_model,
        'lgb_model'       : lgb_model,
    }


# ─────────────────────────────────────────────────────────────────
# SECTION 10: INFERENCE FUNCTION
# ─────────────────────────────────────────────────────────────────
class HateSpeechPredictor:
    """
    Load all saved models and run inference on new text.
    
    Usage:
        predictor = HateSpeechPredictor.load('en')  # or 'hi'
        result = predictor.predict("Your tweet text here")
        print(result)
        # {'label': 'offensive', 'confidence': 0.91, 'probabilities': {...}}
    """
    def __init__(self, deep_model, vocab, word_tf, char_tf, xgb_model, lgb_model, device):
        self.deep_model = deep_model.eval()
        self.vocab      = vocab
        self.word_tf    = word_tf
        self.char_tf    = char_tf
        self.xgb_model  = xgb_model
        self.lgb_model  = lgb_model
        self.device     = device

    @classmethod
    def load(cls, prefix: str):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vocab  = Vocabulary.load(f"{prefix}_vocab.pkl")

        model = HateSpeechModel(
            vocab_size  = len(vocab.token2id),
            embed_dim   = EMBED_DIM,
            cnn_kernels = CNN_KERNELS,
            cnn_filters = CNN_FILTERS,
            lstm_hidden = LSTM_HIDDEN,
            lstm_layers = LSTM_LAYERS,
            lstm_dropout= LSTM_DROPOUT,
            num_classes = 3
        ).to(device)
        model.load_state_dict(torch.load(f"{prefix}_deep_model.pt", map_location=device))

        with open(f"{prefix}_xgb.pkl", 'rb') as f:
            xgb_model = pickle.load(f)
        with open(f"{prefix}_lgb.pkl", 'rb') as f:
            lgb_model = pickle.load(f)
        with open(f"{prefix}_tfidf.pkl", 'rb') as f:
            tfidf = pickle.load(f)

        return cls(model, vocab, tfidf['word'], tfidf['char'], xgb_model, lgb_model, device)

    def predict(self, text: str) -> dict:
        text_clean = clean_text(text)

        # Deep model
        ids = self.vocab.encode(text_clean)
        x   = torch.tensor([ids], dtype=torch.long).to(self.device)
        with torch.no_grad():
            logits, attn = self.deep_model(x)
            deep_prob = F.softmax(logits, dim=-1).cpu().numpy()[0]

        # TF-IDF boosting models
        word_feat = self.word_tf.transform([text_clean])
        char_feat = self.char_tf.transform([text_clean])
        feat      = sp.hstack([word_feat, char_feat])

        xgb_prob = self.xgb_model.predict_proba(feat)[0]
        lgb_prob = self.lgb_model.predict_proba(feat)[0]

        # Weighted ensemble
        final_prob = W_DEEP * deep_prob + W_XGB * xgb_prob + W_LGB * lgb_prob
        pred_id    = final_prob.argmax()

        return {
            'label'        : ID2LABEL[pred_id],
            'confidence'   : float(final_prob[pred_id]),
            'probabilities': {
                'abusive'  : float(final_prob[0]),
                'offensive': float(final_prob[1]),
                'neither'  : float(final_prob[2])
            }
        }

    def predict_batch(self, texts: list) -> list:
        return [self.predict(t) for t in texts]


# ─────────────────────────────────────────────────────────────────
# SECTION 11: RUN EVERYTHING
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    start = time.time()

    # Train English
    result_en = run_pipeline(
        dataset_name = "English Hate Speech",
        filepath     = FILE_EN,
        save_prefix  = "en"
    )

    # Train Hindi
    result_hi = run_pipeline(
        dataset_name = "Hindi Hate Speech",
        filepath     = FILE_HI,
        save_prefix  = "hi"
    )

    # Final summary
    total_time = time.time() - start
    print(f"\n{'═'*65}")
    print("  🎯  FINAL RESULTS — BOTH DATASETS")
    print(f"{'═'*65}")
    print(f"\n  {'Dataset':<28} {'Deep':>8} {'XGB':>8} {'LGB':>8} {'Ensemble':>10}")
    print(f"  {'─'*65}")
    for r in [result_en, result_hi]:
        print(f"  {r['dataset']:<28} "
              f"{r['deep_acc']*100:>7.2f}% "
              f"{r['xgb_acc']*100:>7.2f}% "
              f"{r['lgb_acc']*100:>7.2f}% "
              f"{r['ensemble_acc']*100:>9.2f}%")
    print(f"\n  ⏱  Total runtime: {total_time/60:.1f} minutes")
    print(f"\n  📦  Saved files:")
    print(f"      en_deep_model.pt, en_vocab.pkl, en_xgb.pkl, en_lgb.pkl, en_tfidf.pkl")
    print(f"      hi_deep_model.pt, hi_vocab.pkl, hi_xgb.pkl, hi_lgb.pkl, hi_tfidf.pkl")
    print(f"\n  🔍  Quick inference test:")
    predictor = HateSpeechPredictor(
        result_en['model'], result_en['vocab'],
        result_en['word_tf'], result_en['char_tf'],
        result_en['xgb_model'], result_en['lgb_model'],
        DEVICE
    )
    test_texts = [
        "You are such a disgusting person, get out!",
        "That was a pretty bad idea honestly",
        "Have a great day, hope things go well!"
    ]
    print(f"\n  {'Text':<45} {'Label':>12} {'Confidence':>12}")
    print(f"  {'─'*72}")
    for txt in test_texts:
        res = predictor.predict(txt)
        print(f"  {txt[:44]:<45} {res['label']:>12} {res['confidence']:>11.1%}")

    print(f"\n{'═'*65}")
    print("  ✅  Pipeline complete! All models saved.")
    print(f"{'═'*65}\n")
