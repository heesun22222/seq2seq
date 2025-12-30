import sacrebleu

def compute_bleu_scores(predictions, references):
    """
    hypotheses: List[str] 예측
    references: List[List[str]] (정답 리스트를 한 번 더 감싼 형태)
    """
    bleu = sacrebleu.corpus_bleu(
        predictions,
        references,
        smooth_method="exp"
    )

    # 전체 점수 
    print(f"Total BLEU Score: {bleu.score:.2f}")
    
    # n-gram별 정확도(Precisions) 확인
    # bleu.precisions: [1-gram, 2-gram, 3-gram, 4-gram] 순서의 리스트
    print(f"n-gram precisions: {bleu.precisions}")

    # 개별적으로 출력
    print(f"BLEU-1: {bleu.precisions[0]:.2f}")
    print(f"BLEU-2: {bleu.precisions[1]:.2f}")
    print(f"BLEU-4: {bleu.precisions[3]:.2f}")

    return {
        "BLEU-Total": bleu.score,
        "Precisions": bleu.precisions
    }