from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator 
from data.data import load_multi30k_like, ParallelDataset, read_gz
from torch.utils.data import Dataset

class Language:
    unk_token_id = 0
    sos_token_id = 1
    eos_token_id = 2
    pad_token_id = 3

    def __init__(self, src_tokenizer, tgt_tokenizer,
                 src_token2id, tgt_token2id,
                 src_id2token, tgt_id2token):
        self.src_tokenizer = src_tokenizer  # source tokenizer
        self.tgt_tokenizer = tgt_tokenizer  # target tokenizer

        self.src_token2id = src_token2id  # 단어 -> 정수 ID 딕셔너리
        self.tgt_token2id = tgt_token2id  

        self.src_id2token = src_id2token  # 정수 -> 단어 리스트
        self.tgt_id2token = tgt_id2token

    # Source 문장 인코딩
    # 문장을 토큰화 후, 각 토큰을 정수 ID 로 변환
    # 없는 단어는 <unk> ID로 처리
    def src_encode(self, src_text):
        source_sentence = [
            self.src_token2id.get(token, self.src_token2id['<unk>'])
            for token in self.src_tokenizer(src_text)
        ]
        return source_sentence

    # Target 문장 인코딩
    # target 문장 앞에 <sos>, 뒤에 <eos> 추가
    def tgt_encode(self, tgt_text):
        target_sentence = (
            [self.tgt_token2id['<sos>']] +
            [
                self.tgt_token2id.get(token, self.tgt_token2id['<unk>'])
                for token in self.tgt_tokenizer(tgt_text)
            ] +
            [self.tgt_token2id['<eos>']]
        )
        return target_sentence

    # Source 디코딩 : 숫자 리스트 -> 문자열
    def src_decode(self, ids):
        sentence = list(map(lambda x: self.src_id2token[x], ids))
        return " ".join(sentence)

    # Target 디코딩 : 숫자 리스트 -> 문자열
    def tgt_decode(self, ids):
        sentence = list(map(lambda x: self.tgt_id2token[x], ids))[1:-1]
        return " ".join(sentence)


#--------------------------------------------------------------------------------------
# custom dataset 생성

class MultiDataset(Dataset):
    def __init__(self, data, language, direction="en2de"):
        self.data = data
        self.language = language
        self.direction = direction
        self.sentences = self.preprocess()

    def preprocess(self):
        # dataset 안에 길이가 0인 문장이 존재한다..
        # 영어, 독일어 문장을 모두 숫자 ID로 변환함

        # 영어 -> 독일어
        if self.direction == "en2de":
            sentences = [
                (self.language.src_encode(eng), self.language.tgt_encode(de))
                for eng, de in self.data if len(eng) > 0 and len(de) > 0
            ]

        # 독일어 -> 영어
        elif self.direction == "de2en":
            sentences = [
                (self.language.src_encode(de), self.language.tgt_encode(eng))
                for eng, de in self.data if len(eng) > 0 and len(de) > 0
            ]
        else:
            raise ValueError("direction must be 'en2de' or 'de2en'")

        return sentences

    def __getitem__(self, idx):
        """
        PyTorch DataLoader가 i번째 데이터를 요청할 때 실행됨.
        self.sentences는 이미 (src_ids, tgt_ids) 구조이므로
        그 중 idx번째 샘플을 반환.
        """
        return self.sentences[idx]

    def __len__(self):
        """
        전체 데이터 개수를 반환.
        DataLoader가 epoch 크기를 결정할 때 사용함.
        """
        return len(self.sentences)

