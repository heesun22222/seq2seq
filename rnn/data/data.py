#영어 -> 독일어 변환
import gzip #압축 파일 읽어오는 모듈
import os

# read_gz: .gz 형식이 압축된 파일인데, 이거를 읽어서 문자열 리스트로 반환하는 함수
def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [line.strip() for line in f.readlines()]
    
#'rt'로 읽어오는게 압축을 풀어서 텍스트로 읽는 것임.
# readlines(): 파일의 모든 줄을 리스트로 반환함.
# line.strip(): 각 줄의 끝에 있는 \n 제거.

#데이터 로딩
#Parallel: 코퍼스를 저장하는 간단한 Dataset 클래스임.
class ParallelDataset:
    def __init__(self, src_list, trg_list):
        self.src = src_list #source 문장 리스트
        self.trg = trg_list #target 문장 리스트
    
    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        return self.src[idx], self.trg[idx]


def load_multi30k_like(root="/home/heesun/rnn/dataset/data/task1/raw"):
    # train
    train_en = read_gz(os.path.join(root, "train.en.gz"))
    train_de = read_gz(os.path.join(root, "train.de.gz"))

    # val
    val_en = read_gz(os.path.join(root, "val.en.gz"))
    val_de = read_gz(os.path.join(root, "val.de.gz"))

    # test
    test_en = read_gz(os.path.join(root, "test_2018_flickr.en.gz"))
    test_de = read_gz(os.path.join(root, "test_2018_flickr.de.gz"))

    # 각 데이터를 parallel 데이터셋으로 묶기
    multi_train = ParallelDataset(train_en, train_de)
    multi_valid = ParallelDataset(val_en, val_de)
    multi_test  = ParallelDataset(test_en, test_de)

    return multi_train, multi_valid, multi_test

if __name__ == "__main__":

    multi_train, multi_valid, multi_test = load_multi30k_like()

    print(len(multi_train))
    print(multi_train[0])

    print(len(multi_valid)) 
    print(multi_valid[0])

    print(len(multi_test))
    print(multi_test[0])
