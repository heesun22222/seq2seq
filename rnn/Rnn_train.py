from utils.tokenizer import Language, MultiDataset
from utils.dataloader import collate_fn, batch_sampling
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import wandb
import os
from models.encoder import EncoderRNN
from models.decoder import DecoderRNN
from models.seq2seq import Seq2Seq
import random
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from data.data import read_gz, ParallelDataset, load_multi30k_like


def prepare_seq2seq_batch(src_batch, tgt_batch, pad_id, sos_id, eos_id, device):
    batch_size = src_batch.size(0)
    
    decoder_inputs = []
    decoder_targets = []

    for i in range(batch_size):
        tgt = tgt_batch[i]
        
        # 실제 문장(SOS ~ EOS)의 위치 찾기
        eos_indices = (tgt == eos_id).nonzero(as_tuple=True)[0]
        if len(eos_indices) > 0:
            eos_pos = eos_indices[0].item()
            content = tgt[:eos_pos + 1] # [SOS, ..., EOS]
        else:
            content = tgt[tgt != pad_id]

        # 슬라이싱
        dec_inp = content[:-1] # [SOS, ..., 단어] (EOS 제외)
        dec_tar = content[1:]  # [단어, ..., EOS] (SOS 제외)

        decoder_inputs.append(dec_inp)
        decoder_targets.append(dec_tar)

    # batch 단위로 padding 정렬
    decoder_inputs = pad_sequence(decoder_inputs, batch_first=True, padding_value=pad_id).to(device)
    decoder_targets = pad_sequence(decoder_targets, batch_first=True, padding_value=pad_id).to(device)
    # # return 직전에 넣어서 eos sos 토큰 재대로 되는지 확인하는 과정
    # print(f"Original TGT: {tgt_batch[0]}")
    # print(f"Dec Input: {decoder_inputs[0]}")
    # print(f"Dec Target: {decoder_targets[0]}")

    return src_batch.to(device), decoder_inputs, decoder_targets

# -------------------------------
# Train
# -------------------------------
def train_seq2seq(
    model,
    train_loader,
    val_loader,
    pad_id,
    sos_id,
    eos_id,
    vocab_size,
    num_epochs,
    lr=0.001,
    plot_loss=True,
    save_path=None        
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")  

    train_losses = []
    val_losses = []

    for ep in range(num_epochs):
        model.train()
        total_loss = 0.0

        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {ep+1}/{num_epochs} - Training",
            leave=True
        )

        for src_batch, tgt_batch in train_bar:
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)

            encoder_inputs, decoder_inputs, decoder_targets = prepare_seq2seq_batch(
                src_batch, tgt_batch, pad_id, sos_id, eos_id, device
            )

            logits = model(encoder_inputs, decoder_inputs)
            logits = logits[:, 1:, :]
            targets = decoder_targets[:, :logits.size(1)]

            loss = criterion(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        val_loss = validate_seq2seq(
            model, val_loader, pad_id, sos_id, eos_id, vocab_size, device
        )

        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        print(
            f"Epoch {ep+1}/{num_epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f}"
        )

        # -------- wandb log --------
        wandb.log({
            "epoch": ep + 1,
            "train/loss": avg_train_loss,
            "val/loss": avg_val_loss
        })

        # -------- Best val loss update --------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss

            if save_path is not None:
                torch.save(model.state_dict(), save_path)
                print(f" New best model saved → {save_path}")

            wandb.log({"best/val_loss": best_val_loss})

    return best_val_loss  



# -------------------------------
# Validation
# -------------------------------
def validate_seq2seq(model, val_loader, pad_id, sos_id, eos_id, vocab_size, device):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    total_loss = 0.0

    with torch.no_grad():
        for src_batch, tgt_batch in val_loader:
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)
            
            encoder_inputs, decoder_inputs, decoder_targets = prepare_seq2seq_batch(
                src_batch, tgt_batch, pad_id, sos_id, eos_id, device
            )

            logits = model(encoder_inputs, decoder_inputs)
            
            # 차원 맞추기
            logits = logits[:, 1:, :] # 첫 번째 SOS 출력 제외
            targets = decoder_targets[:, :logits.size(1)]

            loss = criterion(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1)
            )
            total_loss += loss.item()

    return total_loss / len(val_loader)

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    
    # -------------------------------
    # DataLoader
    # -------------------------------
    batch_size = 5
    sequence_lengths = list(map(lambda x: (len(x[0]), len(x[1])), multi_train_dataset))
    batch_sampler = batch_sampling(sequence_lengths, batch_size)

    train_loader = DataLoader(
        multi_train_dataset,
        collate_fn=collate_fn,
        batch_sampler=batch_sampler
    )

    val_sequence_lengths = list(map(lambda x: (len(x[0]), len(x[1])), multi_val_dataset))
    val_batch_sampler = batch_sampling(val_sequence_lengths, batch_size)

    val_loader = DataLoader(
        multi_val_dataset,
        batch_size=batch_size, # batch_sampler 대신 batch_size 사용
        shuffle=False,         # 검증 시 셔플 불필요
        collate_fn=collate_fn  # 기존에 수정한 (EOS 처리된) collate_fn 사용
    )

    wandb.init(
        project="seq2seq-rnn-multi30k",
        name="baseline-bidir-encoder",
        config={
            "batch_size": batch_size,
            "emb_dim": 128,
            "hid_dim": 256,
            "dropout": 0.1,
            "bidirectional": True,
            "lr": 0.001,
            "num_epochs": 20,
            "model": "Seq2Seq-RNN"
        }
    )

    src_vocab_size = len(multi_train_dataset.language.src_id2token)
    tgt_vocab_size = len(multi_train_dataset.language.tgt_id2token)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    encoder = EncoderRNN(
        input_dim=src_vocab_size,
        emb_dim=128,
        hid_dim=256,
        dropout=0.1,
        bidirectional=True
    )

    decoder = DecoderRNN(
        output_dim=tgt_vocab_size,
        emb_dim=128,
        hid_dim=256,
        dropout=0.1
    )

    model = Seq2Seq(encoder, decoder, device).to(device)

    # wandb에 모델/gradient 추적
    wandb.watch(model, log="all", log_freq=100)

    train_seq2seq(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        pad_id=3,
        sos_id=1,
        eos_id=2,
        vocab_size=tgt_vocab_size,
        num_epochs=50,
        lr=0.001
    )

    wandb.finish()


# -------------------------------
# 메인 실행 (과적합 코드)
# -------------------------------
# if __name__ == "__main__":
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     # --- 샘플 30개만 사용하는 과적합 테스트용 DataLoader ---
#     subset_train_dataset = Subset(multi_train_dataset, range(30))
    
#     # Train batch_sampler 적용
#     train_seq_lens = [(len(x[0]), len(x[1])) for x in subset_train_dataset]
#     train_batch_sampler = batch_sampling(train_seq_lens, batch_size=5)
#     subset_train_loader = DataLoader(subset_train_dataset, collate_fn=collate_fn, batch_sampler=train_batch_sampler)

#     subset_val_dataset = Subset(multi_val_dataset, range(30))
    
#     # Val batch_sampler 적용
#     val_seq_lens = [(len(x[0]), len(x[1])) for x in subset_val_dataset]
#     val_batch_sampler = batch_sampling(val_seq_lens, batch_size=5)
#     subset_val_loader = DataLoader(subset_val_dataset, collate_fn=collate_fn, batch_sampler=val_batch_sampler)

#     # --- vocab size ---
#     src_vocab_size = len(multi_train_dataset.language.src_id2token)
#     tgt_vocab_size = len(multi_train_dataset.language.tgt_id2token)

#     # --- Seq2Seq 모델 정의 ---
#     encoder = EncoderRNN(input_dim=src_vocab_size, emb_dim=128, hid_dim=256, dropout=0.1, bidirectional=True)
#     decoder = DecoderRNN(output_dim=tgt_vocab_size, emb_dim=128, hid_dim=256, dropout=0.1)
#     model = Seq2Seq(encoder, decoder, device).to(device)

#     # --- 학습 ---
#     train_seq2seq(
#         model=model,
#         train_loader=subset_train_loader,
#         val_loader=subset_val_loader,
#         pad_id=multi_train_dataset.language.pad_token_id,
#         sos_id=multi_train_dataset.language.sos_token_id,
#         eos_id=multi_train_dataset.language.eos_token_id,
#         vocab_size=tgt_vocab_size,
#         num_epochs=100,
#         lr=0.001
#     )




