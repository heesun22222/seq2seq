import torch
import torch.nn as nn

class DecoderRNN(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, dropout):
        super().__init__()
        self.output_dim = output_dim # 타겟 언어 vocab 크기
        self.embedding = nn.Embedding(output_dim, emb_dim) # 디코더 입력 토큰 id -> 임베딩 벡터 (batch, 1) -> (batch, 1 , emb_dim)
        self.rnn = nn.RNN(emb_dim, hid_dim, batch_first=True) # 디코더 RNN - 입력: 이전 시점의 단어 임베딩 , hidden: 인코더에서 넘어온 문장 정보 or 이전 hidden
        self.fc_out = nn.Linear(hid_dim, output_dim) # RNN hidden state -> vocab 크기로 변환 , 각 단어에 대한 logit(점수) 생성
        self.dropout = nn.Dropout(dropout) # 과적합 방지

    def forward(self, input, hidden):
        # input shape: [batch size, 1] 현재 시점에 디코더로 들어가는 토큰 id, <sos> 또는 이전 시점의 예측 단어
        # hidden shape: [1, batch_size, hid_dim]: 이전 시점의 hidden state , 첫 시점에서는 encoder의 hidden 
        input = input.unsqueeze(1) # [batch size, 1, 1] 입력 차원 맞춰주기
        
        embedded = self.dropout(self.embedding(input))
        # embedded shape: [batch size, 1, emb dim]
        
        # output shape: [batch size, 1, hid dim] 현재 step의 hidden state
        # hidden shape: [1, batch size, hid dim]
        output, hidden = self.rnn(embedded, hidden) 
        
        # prediction shape: [batch size, output dim]
        prediction = self.fc_out(output.squeeze(1)) # 각 단어에 대한 점수 logit 
        return prediction, hidden # prediction: 현재 시점에서 예측한 단어 분포, hidden: 다음 시점 디코딩에서 사용할 hidden state
