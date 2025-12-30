# =========================================
# test.py
# Evaluate best seq2seq model on test set
# =========================================

# --------- Imports ---------
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from data.data import load_multi30k_like
from utils.tokenizer import Language, MultiDataset
from utils.dataloader import collate_fn
from Rnn_test import TestDataset, greedy_decode_seq2seq, tokens_to_sentence, collate_fn_test
from models.encoder import EncoderRNN
from models.decoder import DecoderRNN
from models.seq2seq import Seq2Seq

import torch
from torch.utils.data import DataLoader
import sacrebleu
from utils.BLEU import compute_bleu_scores
import numpy as np
from tqdm import tqdm
import os
import json

# --------- Device ---------
device = "cuda" if torch.cuda.is_available() else "cpu"

# --------- Paths ---------
MODEL_PATH = "en2de_best_seq2seq_en2de_model5.pth"
assert os.path.exists(MODEL_PATH), "Model file not found!"

CONFIG_PATH = "en2de_best_config5.json"

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)
# =========================================
# Load Dataset
# =========================================
multi_train, _, multi_test = load_multi30k_like()

en_tokenizer = get_tokenizer("spacy", "en_core_web_sm")
de_tokenizer = get_tokenizer("spacy", "de_core_news_sm")

# =========================================
# Build Vocabulary (TRAIN ONLY)
# 반드시 train 기준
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

# =========================================
# Dataset / Loader
# =========================================

# # DE -> EN Translation
# language = Language(
#     src_tokenizer=de_tokenizer,
#     tgt_tokenizer=en_tokenizer,
#     src_token2id=de_token2id,
#     tgt_token2id=en_token2id,
#     src_id2token=de_id2token,
#     tgt_id2token=en_id2token
# )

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

multi_test_dataset = MultiDataset(multi_test, language, direction="en2de")
direction = multi_test_dataset.direction

if direction == "en2de":
    src_lang = "EN"
    tgt_lang = "DE"
    src_idx = 0
    tgt_idx = 1
elif direction == "de2en":
    src_lang = "DE"
    tgt_lang = "EN"
    src_idx = 1
    tgt_idx = 0
else:
    raise ValueError("Unknown direction")


test_src_list = [src for src, _ in multi_test_dataset]
test_dataset = TestDataset(test_src_list)

test_loader = DataLoader(
    test_dataset,
    batch_size=config["batch_size"],
    shuffle=False,
    collate_fn=collate_fn_test
)

# =========================================
# Model
# train_best.py와 구조 동일해야 함
# =========================================
src_vocab_size = len(language.src_id2token)
tgt_vocab_size = len(language.tgt_id2token)

encoder = EncoderRNN(
    input_dim=src_vocab_size,
    emb_dim=config["emb_dim"],
    hid_dim=config["hid_dim"],
    dropout=config["dropout"],
    bidirectional=True
)

decoder = DecoderRNN(
    output_dim=tgt_vocab_size,
    emb_dim=config["emb_dim"],
    hid_dim=config["hid_dim"],
    dropout=config["dropout"]
)


model = Seq2Seq(encoder, decoder, device).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# =========================================
# Decoding
# =========================================
SOS_ID = 1
EOS_ID = 2
all_predictions = []
all_references = []

print("\nDecoding test set...")

for batch_idx, src_batch in tqdm(enumerate(test_loader), total=len(test_loader)):
    src_batch = src_batch.to(device)

    pred_ids_batch = greedy_decode_seq2seq(
        model,
        src_batch,
        sos_id=SOS_ID,
        eos_id=EOS_ID,
        max_len=50,
        device=device
    )

    for i, pred_ids in enumerate(pred_ids_batch):
        pred_sentence = tokens_to_sentence(pred_ids, language)
        all_predictions.append(pred_sentence)

        global_idx = batch_idx * test_loader.batch_size + i
        tgt_sentence = multi_test[global_idx][1]
        all_references.append(tgt_sentence)

        if global_idx < 3:
            print(f"\nSample {global_idx}")
            print(f"Target : {tgt_sentence}")
            print(f"Predict: {pred_sentence}")

# =========================================
# BLEU Evaluation
# =========================================
print("\nComputing BLEU Scores...")
formatted_references = [all_references]
compute_bleu_scores(all_predictions, formatted_references)

# =========================================
# Sentence-level BLEU
# =========================================
print("\nFinding best translations...")
sentence_scores = [
    sacrebleu.sentence_bleu(h, [r]).score
    for h, r in zip(all_predictions, all_references)
]

max_idx = np.argmax(sentence_scores)
print(f"\nBEST TRANSLATION (Index: {max_idx})")
print(f"Sentence BLEU: {sentence_scores[max_idx]:.2f}")
print(f"Source ({src_lang}) : {multi_test[max_idx][src_idx]}")
print(f"Target ({tgt_lang}) : {all_references[max_idx]}")
print(f"Predict({tgt_lang}) : {all_predictions[max_idx]}")

# =========================================
# Best translations 
# =========================================
top_3 = np.argsort(sentence_scores)[-3:][::-1]

print("\nTop-3 High BLEU Samples:")
for rank, idx in enumerate(top_3, 1):
    print(f"\n[{rank}] BLEU={sentence_scores[idx]:.2f}")
    print(f"Source ({src_lang}) : {multi_test[idx][src_idx]}")
    print(f"Target ({tgt_lang}) : {all_references[idx]}")
    print(f"Predict({tgt_lang}) : {all_predictions[idx]}")


# =========================================
# Worst translations 
# =========================================
bottom_3 = np.argsort(sentence_scores)[:3] 

print("\nBottom-3 Low BLEU Samples :")
for rank, idx in enumerate(bottom_3, 1):
    print(f"\n[{rank}] BLEU={sentence_scores[idx]:.2f}")
    print(f"Source ({src_lang}) : {multi_test[idx][src_idx]}")
    print(f"Target ({tgt_lang}) : {all_references[idx]}")
    print(f"Predict({tgt_lang}) : {all_predictions[idx]}")

