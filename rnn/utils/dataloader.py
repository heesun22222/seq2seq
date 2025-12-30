from torch.nn.utils.rnn import pad_sequence
import random
import torch
from torch.utils.data import DataLoader
#Dataload 하기
"""
배치 안에 존재하는 sequence 길이가 모두 다르기 때문에 padding을 이용하여 크기를 맞춰줘야함.
collate_fn은 Dataloader 내에서 원하는 형태의 Batch로 가공하기 위해 사용되는 함수임.

torch.nn.utils.rnn.pad_sequence를 활용하여 sequence에 padding을 추가하고 collate_fn 함수를 
활용하여 배치내 sequence의 길이를 맞추는 작업을 한다.

-pad_sequence는 padding을 뒤부터 채워넣는다.
"""

def collate_fn(batch_samples):
    # Language 클래스에 정의된 pad_token_id(<pad>의 정수 ID)를 불러옴
    pad_token_id = 3

    # src만 꺼내서 리스트 만들고 torch.tensor로 변환
    # pad_sequence가 자동으로 가장 긴 문장 길이에 맞춰 패딩함
    src_sentences = pad_sequence([torch.tensor(src) for src, _ in batch_samples], #src 리스트 텐서로 변환
                                    batch_first=True, #(batch, seq_len) 형태
                                    padding_value=pad_token_id) #빈자리를 pad_token_id로 채움
    # target도 동일하게 처리
    tgt_sentences = pad_sequence([torch.tensor(tgt) for _, tgt in batch_samples], batch_first=True, padding_value=pad_token_id)

    return src_sentences, tgt_sentences

"""
<batch_sampler>

padding을 채울 때 비슷한 길이의 sequence들이 하나의 Bacth안에 있을수록 더 적은
Padding을 사용할 수 있을 것이다.
-> sequence bucketing이라고도 불린다.

batch_sampler는 Batch를 구성하는 방법을 가리키고 collate_fn은 구성된 Batch를 가공하는 역할이라고
보면 된다.

기계번역은 하나의 sample안에 Source와 Target이 존재하므로 2개의 문장을 모두 고려해야한다.
쉬운 방법으로 Source에 맞춰 sampling을 하는 것이다. Source와 Target의 길이가 대체로 비슷하기 때문에
Source나 Target을 기준으로 sampling을 구성하면 된다.

여기서는 source에 맞춰 bucketing을 간단하게 구현하겠다.
마지막으로 모델이 길이에 편향되어 학습하지 않도록 shuffle 해주는 것도 중요하다.
"""

def batch_sampling(sequence_lengths, batch_size):
    '''
    sequence_length: (source 길이, target 길이)가 담긴 리스트이다. # [(src_len, tgt_len), (src_len, tgt_len), ...]
    batch_size: batch 크기
    '''

    seq_lens = [(i, seq_len, tgt_len) for i,(seq_len, tgt_len) in enumerate(sequence_lengths)]
    # 문장 길이 기준 오름차순 정렬
    seq_lens = sorted(seq_lens, key=lambda x: x[1])
    # 정렬된 순서에서 데이터 인덱스만 추출
    seq_lens = [sample[0] for sample in seq_lens]
    # 길이가 비슷한 것끼리 batch_size만큼 묶기
    sample_indices = [seq_lens[i:i+batch_size] for i in range(0,len(seq_lens), batch_size)]

    random.shuffle(sample_indices) # 모델의 길이에 편향되지 않도록 섞는다.

    return sample_indices



# if __name__ == "__main__":
#     batch_size = 5
#     sequence_lengths = list( map(lambda x: (len(x[0]), len(x[1])), multi_train_dataset))

#     batch_sampler = batch_sampling(sequence_lengths, batch_size)

#     train_loader = DataLoader(multi_train_dataset, collate_fn=collate_fn, batch_sampler = batch_sampler)

#     #테스트 해보기(다하고 나면 주석 처리하기)
#     for src, tgt in train_loader:
#         print(src) #패딩된 source_batch 
#         print(tgt)
#         break



