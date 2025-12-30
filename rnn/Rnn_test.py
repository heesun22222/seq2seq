from utils.tokenizer import Language, MultiDataset
from utils.dataloader import collate_fn, batch_sampling
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from models.encoder import EncoderRNN
from models.decoder import DecoderRNN
from models.seq2seq import Seq2Seq
from data.data import read_gz, ParallelDataset, load_multi30k_like
from tqdm import tqdm
from utils.BLEU import compute_bleu_scores
# --- Dataset & DataLoader ---
class TestDataset(Dataset):
    def __init__(self, test_src_list):
        self.test_src_list = test_src_list

    def __len__(self):
        return len(self.test_src_list)

    def __getitem__(self, idx):
        src_ids = self.test_src_list[idx]
        return torch.tensor(src_ids)

def collate_fn_test(batch):
    # batch 단위로 길이 맞추기 위해 패딩
    return pad_sequence(batch, batch_first=True, padding_value=3)

# --- Greedy decoding for Seq2Seq ---
def greedy_decode_seq2seq(model, src_batch, sos_id, eos_id, max_len=50, device="cpu"):
    model.eval()
    batch_size = src_batch.size(0)
    src_batch = src_batch.to(device)

    with torch.no_grad():
        # Encoder가 hidden 하나만 리턴하므로 하나만 받음.
        hidden = model.encoder(src_batch) 

        # 첫 번째 입력으로 <SOS> 토큰 (batch_size 크기)
        current_input = torch.full((batch_size,), sos_id, dtype=torch.long, device=device)
        
        all_outputs = []

        for t in range(max_len):
            # 디코더 호출 (이때 hidden은 인코더에서 넘겨받은 초기 hidden부터 시작하여 계속 업데이트됨)
            logits, hidden = model.decoder(current_input, hidden)
            
            # 가장 확률 높은 다음 토큰 예측
            next_token = logits.argmax(dim=-1)
            all_outputs.append(next_token.unsqueeze(1))
            
            # 다음 타임스텝의 입력은 이번에 예측한 토큰
            current_input = next_token

        # 리스트를 텐서로 변환 (batch, max_len)
        outputs = torch.cat(all_outputs, dim=1)
        return outputs.tolist()

# --- ID to sentence ---
def tokens_to_sentence(token_ids, language):
    tokens = []
    for tid in token_ids:
        if tid >= len(language.tgt_id2token):
            token = "<unk>"
        else:
            token = language.tgt_id2token[tid]

        if token in ["<pad>", "<sos>"]:
            continue
        if token == "<eos>":
            break

        tokens.append(token)
    return " ".join(tokens)

if __name__ == "__main__":

    multi_train, multi_valid, multi_test = load_multi30k_like()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 테스트 데이터 준비 ---
    test_src_list = [src for src, tgt in multi_test_dataset]  # 토큰 ID
    test_dataset = TestDataset(test_src_list)
    test_loader = DataLoader(test_dataset, batch_size=5, collate_fn=collate_fn_test, shuffle=False)

    # --- 모델 정의 ---
    src_vocab_size = len(multi_train_dataset.language.src_id2token)
    tgt_vocab_size = len(multi_train_dataset.language.tgt_id2token)

    encoder = EncoderRNN(input_dim=src_vocab_size, emb_dim=128, hid_dim=256, dropout=0.1, bidirectional=True)
    decoder = DecoderRNN(output_dim=tgt_vocab_size, emb_dim=128, hid_dim=256, dropout=0.1)
    model = Seq2Seq(encoder, decoder, device).to(device)
    model.load_state_dict(torch.load("best_seq2seq_model.pth", map_location=device))
    model.eval()

    sos_id = 1
    eos_id = 2
    pad_id = 3

    all_predictions = []
    all_references = []

    print("Decoding test set...")
    for batch_idx, src_batch in tqdm(enumerate(test_loader), total=len(test_loader)):
        predicted_ids_batch = greedy_decode_seq2seq(model, src_batch, sos_id=1, eos_id=2, max_len=50, device=device)

        for i, pred_ids in enumerate(predicted_ids_batch):
            # 1. 예측 문장 생성
            pred_sentence = tokens_to_sentence(pred_ids, multi_train_dataset.language)
            all_predictions.append(pred_sentence)

            # 2. 정답 문장 가져오기 (multi_test의 실제 텍스트 데이터 사용) 
            global_idx = batch_idx * test_loader.batch_size + i
            tgt_sentence = multi_test[global_idx][0] 
            all_references.append(tgt_sentence)

            # 샘플 출력 (처음 몇 개만 확인)
            if global_idx < 3:
                print(f"\nSample {global_idx}")
                print(f"Target : {tgt_sentence}")
                print(f"Predict: {pred_sentence}")

    # --- BLEU Score 계산 ---
    print("\n" + "="*30)
    print("Computing BLEU Scores...")
    # sacrebleu 포맷팅: references는 List[List[str]] 형태여야 함
    formatted_references = [all_references] 
    
    compute_bleu_scores(all_predictions, formatted_references)
        
