# =========================================
# train_best.py
# Final training with best hyperparameters
# =========================================

# --------- Imports ---------
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from data.data import load_multi30k_like
from utils.tokenizer import Language, MultiDataset
from utils.dataloader import collate_fn, batch_sampling
from Rnn_train import train_seq2seq
from models.encoder import EncoderRNN
from models.decoder import DecoderRNN
from models.seq2seq import Seq2Seq

import argparse
import torch
from torch.utils.data import DataLoader
import json
import wandb
import os

# --------- Argument Parser ---------
parser = argparse.ArgumentParser(description="Final training with best hyperparameters")

parser.add_argument(
    "--config_path",
    type=str,
    default="en2de_best_config5.json",
    help="Path to best config JSON"
)

parser.add_argument(
    "--epochs",
    type=int,
    default=None,
    help="Override number of epochs"
)

args = parser.parse_args()

# --------- Device ---------
device = "cuda" if torch.cuda.is_available() else "cpu"

# --------- Load Best Config ---------
MODEL_SAVE_PATH = "en2de_best_seq2seq_en2de_model5.pth"
BEST_CFG_PATH = args.config_path

assert os.path.exists(BEST_CFG_PATH), f"{BEST_CFG_PATH} not found"

with open(BEST_CFG_PATH, "r") as f:
    best_cfg = json.load(f)

# --------- Override epochs if provided ---------
if args.epochs is not None:
    best_cfg["num_epochs"] = args.epochs

print("\nLoaded best config:")
for k, v in best_cfg.items():
    print(f"{k}: {v}")

# --------- Load Dataset ---------
multi_train, multi_valid, multi_test = load_multi30k_like()

en_tokenizer = get_tokenizer("spacy", "en_core_web_sm")
de_tokenizer = get_tokenizer("spacy", "de_core_news_sm")

# --------- Build Vocabulary (TRAIN ONLY) ---------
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

# --------- DataLoader ---------
seq_lens = list(map(lambda x: (len(x[0]), len(x[1])), multi_train_dataset))
batch_sampler = batch_sampling(seq_lens, best_cfg["batch_size"])

train_loader = DataLoader(
    multi_train_dataset,
    batch_sampler=batch_sampler,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    multi_val_dataset,
    batch_size=best_cfg["batch_size"],
    shuffle=False,
    collate_fn=collate_fn
)

# --------- Model ---------
encoder = EncoderRNN(
    input_dim=src_vocab_size,
    emb_dim=best_cfg["emb_dim"],
    hid_dim=best_cfg["hid_dim"],
    dropout=best_cfg["dropout"],
    bidirectional=True
)

decoder = DecoderRNN(
    output_dim=tgt_vocab_size,
    emb_dim=best_cfg["emb_dim"],
    hid_dim=best_cfg["hid_dim"],
    dropout=best_cfg["dropout"]
)

model = Seq2Seq(encoder, decoder, device).to(device)

# --------- W&B ---------
wandb.init(
    project="seq2seq-rnn-multi30k-en2de_final",
    name=f"final_epochs_{best_cfg.get('num_epochs', 50)}",
    config=best_cfg
)

wandb.watch(model, log="all", log_freq=100)

# --------- Final Training ---------
train_seq2seq(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    pad_id=PAD_ID,
    sos_id=SOS_ID,
    eos_id=EOS_ID,
    vocab_size=tgt_vocab_size,
    num_epochs=best_cfg.get("num_epochs", 50),
    lr=best_cfg["lr"],
    save_path=MODEL_SAVE_PATH
)

wandb.finish()

print("\nTraining finished.")
print(f"Best model saved to: {MODEL_SAVE_PATH}")
