import torch
import torch.nn as nn

class EncoderRNN(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, dropout, bidirectional=True):
        super().__init__() #nn.Module  초기화
        self.embedding = nn.Embedding(input_dim, emb_dim) #입력 토큰 id를  emd_dim 차원의 벡터로 변환
        self.rnn = nn.RNN(
            emb_dim, # 임베딩 차원
            hid_dim, # RNN fidden state 차원
            batch_first=True, #입력 shape를 (batch, seq_len, feature)로 사용
            bidirectional=bidirectional #양방향 RNN 사용 여부
        )
        self.dropout = nn.Dropout(dropout) # 과적합 방지
        self.bidirectional = bidirectional # forward에서 양방향 여부를 확인하기 위해 저장
m 
        if bidirectional:
            self.fc = nn.Linear(hid_dim * 2, hid_dim) #양방향 RNN의 hidden (hid_dim*2)을 디코더에 넘기기 위해 hid_dim으로 줄임

    def forward(self, src): # src: 소스 문장 토큰 id # shape: (batch_size, src_len)
        embedded = self.dropout(self.embedding(src)) #(batch, src_len) -> (batch, src_len, emb_dim)
        outputs, hidden = self.rnn(embedded) # outputs: 각 time step의 hidden state, hidden: 마지막 time step의 hiddenstate
        # hidden: (num_layers * num_directions, batch, hid_dim)

        if self.bidirectional:
            # forward + backward concat
            h_fwd = hidden[0]      # (batch, hid)
            h_bwd = hidden[1]      # (batch, hid)
            hidden = torch.cat([h_fwd, h_bwd], dim=1)  # (batch, hid*2)
            hidden = torch.tanh(self.fc(hidden))       # (batch, hid)
            hidden = hidden.unsqueeze(0)               # (1, batch, hid)

        return hidden #디코더의 초기 hidden state로 사용




