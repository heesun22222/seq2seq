from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from data.data import load_multi30k_like
from utils.tokenizer import Language, MultiDataset
from utils.dataloader import collate_fn, batch_sampling
from Rnn_train import train_seq2seq
from Rnn_test import TestDataset, collate_fn_test, greedy_decode_seq2seq, tokens_to_sentence
from models.encoder import EncoderRNN
from models.decoder import DecoderRNN
from models.seq2seq import Seq2Seq

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import itertools
import wandb
import numpy as np
import sacrebleu
from tqdm import tqdm
import os
import json 

# =========================================
# Device
# =========================================
device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================
# Load Dataset
# =========================================
multi_train, multi_valid, multi_test = load_multi30k_like()

en_tokenizer = get_tokenizer("spacy", "en_core_web_sm")
de_tokenizer = get_tokenizer("spacy", "de_core_news_sm")

# =========================================
# Build Vocabulary (TRAIN ONLY)
# =========================================
en_vocab = build_vocab_from_iterator(
    map(en_tokenizer, [en for en, _ in multi_train]),
    min_freq=2,
    specials=["<unk>", "<sos>", "<eos>", "<pad>"]
)

de_vocab = build_vocab_from_iterator(
    map(de_tokenizer, [de for _, de in multi_train]),
    min_freq=2,
    specials=["<unk>", "<sos>", "<eos>", "<pad>"]
)

en_token2id = en_vocab.get_stoi()
de_token2id = de_vocab.get_stoi()
en_id2token = en_vocab.get_itos()
de_id2token = de_vocab.get_itos()

# # DE -> EN Translation
# language = Language(
#     src_tokenizer=de_tokenizer,

#     tgt_tokenizer=en_tokenizer,
#     src_token2id=de_token2id,
#     tgt_token2id=en_token2id,
#     src_id2token=de_id2token,
#     tgt_id2token=en_id2token
# )

# multi_train_dataset = MultiDataset(multi_train, language, direction="de2en")
# multi_val_dataset   = MultiDataset(multi_valid, language, direction="de2en")
# multi_test_dataset  = MultiDataset(multi_test,  language, direction="de2en")


# EN -> DE Translation
language = Language(
    src_tokenizer=en_tokenizer,
    tgt_tokenizer=de_tokenizer,
    src_token2id=en_token2id,
    tgt_token2id=de_token2id,
    src_id2token=en_id2token,
    tgt_id2token=de_id2token
)

multi_train_dataset = MultiDataset(multi_train, language, direction="en2de")
multi_val_dataset = MultiDataset(multi_valid, language, direction="en2de")
multi_test_dataset = MultiDataset(multi_test, language, direction="en2de")

src_vocab_size = len(language.src_id2token)
tgt_vocab_size = len(language.tgt_id2token)

PAD_ID = 3
SOS_ID = 1
EOS_ID = 2

# =========================================
# Grid Search Config
# =========================================
param_grid = {
    "lr": [0.001, 0.0002],
    "batch_size": [256, 512, 768],
    "emb_dim": [512, 768],
    "hid_dim": [512, 768],
    "dropout": [0.1]
}

grid = list(itertools.product(
    param_grid["lr"],
    param_grid["batch_size"],
    param_grid["emb_dim"],
    param_grid["hid_dim"],
    param_grid["dropout"]
))

BEST_CFG_PATH = "en2de_best_config5.json"


# =========================================
# Single Experiment Function
# =========================================
def run_experiment(lr, batch_size, emb_dim, hid_dim, dropout):

    # -------------------------------
    # DataLoader
    # -------------------------------
    seq_lens = list(map(lambda x: (len(x[0]), len(x[1])), multi_train_dataset))
    batch_sampler = batch_sampling(seq_lens, batch_size)

    train_loader = DataLoader(
        multi_train_dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        multi_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    # -------------------------------
    # Model
    # -------------------------------
    encoder = EncoderRNN(
        input_dim=src_vocab_size,
        emb_dim=emb_dim,
        hid_dim=hid_dim,
        dropout=dropout,
        bidirectional=True
    )

    decoder = DecoderRNN(
        output_dim=tgt_vocab_size,
        emb_dim=emb_dim,
        hid_dim=hid_dim,
        dropout=dropout
    )

    model = Seq2Seq(encoder, decoder, device).to(device)

    # -------------------------------
    # W&B
    # -------------------------------
    wandb.init(
        project="seq2seq-rnn-multi30k-en2de-grid5",
        name=f"lr{lr}_bs{batch_size}_emb{emb_dim}_hid{hid_dim}_drop{dropout}",
        config={
            "lr": lr,
            "batch_size": batch_size,
            "emb_dim": emb_dim,
            "hid_dim": hid_dim,
            "dropout": dropout
        },
        reinit=True
    )

    wandb.watch(model, log="all", log_freq=100)

    # -------------------------------
    # Train
    # -------------------------------
    best_val_loss = train_seq2seq(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        pad_id=PAD_ID,
        sos_id=SOS_ID,
        eos_id=EOS_ID,
        vocab_size=tgt_vocab_size,
        num_epochs=15,   # Grid search는 짧게 해서 경향 보는게 좋음.
        lr=lr,
        save_path=None
    )

    wandb.finish()
    return best_val_loss

# =========================================
# Run Grid Search
# =========================================
results = []

for lr, batch_size, emb_dim, hid_dim, dropout in grid:
    print(f"\n[RUN] lr={lr}, bs={batch_size}, emb={emb_dim}, hid={hid_dim}, drop={dropout}")

    val_loss = run_experiment(
        lr=lr,
        batch_size=batch_size,
        emb_dim=emb_dim,
        hid_dim=hid_dim,
        dropout=dropout
    )

    results.append({
        "lr": lr,
        "batch_size": batch_size,
        "emb_dim": emb_dim,
        "hid_dim": hid_dim,
        "dropout": dropout,
        "val_loss": val_loss
    })


# =========================================
# Best Result
# =========================================
valid_results = [
    r for r in results if np.isfinite(r["val_loss"])
]

best_run = min(valid_results, key=lambda x: x["val_loss"])

print("\n===== BEST CONFIG =====")
for k, v in best_run.items():
    print(f"{k}: {v}")
# =========================================
# Save Best Config
# =========================================
with open(BEST_CFG_PATH, "w") as f:
    json.dump(best_run, f, indent=4)

print(f"\n Best config saved to {BEST_CFG_PATH}")