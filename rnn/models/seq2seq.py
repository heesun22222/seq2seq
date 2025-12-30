import torch
import torch.nn as nn
import random
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder # 인코더 RNN (소스 문장을 hidden으로 요약)
        self.decoder = decoder # 디코더 RNN (hidden을 받아서 한 단어씩 생성)
        self.device = device
        
    def forward(self, src, decoder_inputs): # src: 소스 문장(encoder 입력), decoder_inputs: 디코더에 들어갈 정답 문장 <sos> + target 문장
        batch_size, tgt_len = decoder_inputs.shape
        vocab_size = self.decoder.output_dim # 타겟 언어 vocab 크기

        outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(self.device) # 디코더의 모든 time step을 저장할 텐서

        hidden = self.encoder(src) # 인코더 실행: 소스 문장 전체를 읽고 디코더의 초기 hidden_state 셍성
        input = decoder_inputs[:, 0]  # 디코더의 첫 입력, 모든 문장에 대해 <sos> 토큰 의미

        for t in range(1, tgt_len): # t: 현재 디코딩 time step, 1부터 시작하는 이유는 t=0은 <sos>토큰이기 때문
            output, hidden = self.decoder(input, hidden) # output: 현재 time step에서의 단어 예측 결과 shape: (batch_size, vocab_size) 
                                                         # hidden: 다음 step으로 넘길 hiddenstate
            outputs[:, t] = output # 현재 step의 예측 결과를 outputs에 저장
            input = decoder_inputs[:, t] # 다음 time step에 들어갈 입력 단어, teacher forcing 적용

        return outputs # 전체 타겟 문장에 대한 예측 결과 shape: (batch_size, tgt_len, vocab_size) 

