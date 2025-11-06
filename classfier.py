import torch
from transformers import ElectraForSequenceClassification, Trainer, TrainingArguments, TrainerCallback
import numpy as np
from torch.nn.functional import softmax
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import os
import argparse

# 감정 레이블 정의 (중립/혐오 제외 5가지 감정)
emotion_labels = ["공포", "놀람", "분노", "슬픔", "행복"]
label2id = {label: i for i, label in enumerate(emotion_labels)}


def load_koelectra_model(num_labels=len(emotion_labels), use_saved=True, model_path="./finetuned_kcelectra"):
    from transformers import ElectraForSequenceClassification, ElectraConfig, BertTokenizer
    if use_saved and os.path.exists(model_path):
        model = ElectraForSequenceClassification.from_pretrained(model_path)
        tokenizer = BertTokenizer.from_pretrained(model_path)
        print(f"모델을 {model_path}에서 불러왔습니다.")
    else:
        model_name = "beomi/KcELECTRA-base-v2022"
        tokenizer = BertTokenizer.from_pretrained(model_name)
        config = ElectraConfig.from_pretrained(model_name, num_labels=num_labels)
        model = ElectraForSequenceClassification.from_pretrained(model_name, config=config)
        print(f"사전 학습된 KoELECTRA 모델을 불러왔습니다.")
    return model, tokenizer

def predict_emotion(text, model, tokenizer):
    """입력된 텍스트의 감정을 예측합니다."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
    probs = softmax(logits, dim=1).squeeze().numpy()
    predicted_class = np.argmax(probs)
    predicted_emotion = emotion_labels[predicted_class]
    confidence = probs[predicted_class]

    emotion_probs = {emotion: float(prob) for emotion, prob in zip(emotion_labels, probs)}

    return {
        "emotion": predicted_emotion,
        "confidence": float(confidence),
        "all_probabilities": emotion_probs
    }

class EmotionDataset(Dataset):
    def __init__(self, sentences, labels, tokenizer, max_len=128):
        self.sentences = sentences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        text = self.sentences[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(
            text, truncation=True, padding='max_length', max_length=self.max_len, return_tensors='pt'
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label)
        return item

class PrintProgressCallback(TrainerCallback):
    def on_epoch_begin(self, args, state, control, **kwargs):
        print(f"\n==== Epoch {int(state.epoch)+1} 시작 ====")
    
    def on_epoch_end(self, args, state, control, **kwargs):
        print(f"==== Epoch {int(state.epoch)+1} 종료 ====")

def finetune_and_save():
    # 1. 데이터 로드
    file_path = r'c:/Users/nohyunwoo/Desktop/AI/data set/한국어 감정 정보가 포함된 단발성 대화 데이터셋/한국어_단발성_대화_데이터셋.xlsx'
    df = pd.read_excel(file_path)

    # 중립 및 기타 불필요한 레이블 제거
    df['Emotion'] = df['Emotion'].astype(str).str.strip()
    valid_emotions = set(label2id.keys())
    before_filter = len(df)
    df = df[df['Emotion'].isin(valid_emotions)].copy()
    removed_rows = before_filter - len(df)
    if removed_rows:
        print(f"\n제거된 중립/기타 레이블 샘플 수: {removed_rows}")
    print("\n=== 필터링 후 레이블 분포 ===")
    print(df['Emotion'].value_counts())
    
    def ensure_valid_labels(split_df, split_name):
        filtered_df = split_df[split_df['Emotion'].isin(valid_emotions)].copy()
        dropped = len(split_df) - len(filtered_df)
        if dropped:
            print(f"{split_name} 세트에서 제외된 중립/기타 레이블 샘플 수: {dropped}")
        return filtered_df
    
    # 2. 데이터를 학습(70%), 검증(15%), 테스트(15%)로 분할
    train_val_df, test_df = train_test_split(df, test_size=0.15, random_state=42, stratify=df['Emotion'])
    test_df = ensure_valid_labels(test_df, "테스트")
    train_val_df = ensure_valid_labels(train_val_df, "학습/검증")
    train_df, val_df = train_test_split(train_val_df, test_size=0.176, random_state=42, stratify=train_val_df['Emotion'])
    train_df = ensure_valid_labels(train_df, "학습")
    val_df = ensure_valid_labels(val_df, "검증")
    
    # 3. 개선된 데이터 증강
    print("\n=== 개선된 데이터 증강 적용 ===")
    
    class_counts = train_df['Emotion'].value_counts()
    target_size = int(class_counts.max() * 0.95)
    
    print(f"목표 클래스 크기: {target_size}")
    print("클래스별 현재 데이터 개수:")
    print(class_counts)
    
    import random
    def advanced_augment(text, label=None):
        techniques = []
 
        # 1️⃣ 반말 어미 변경 (80% 확률로 반말로 바꿔주기)
        if random.random() < 0.8:
            plain_endings = ["다.", "네.", "야.", "어.", "지.", "라.", "구나.", "군.", "네?"]
            polite_endings = ["요.", "네요.", "습니다.", "에요.", "예요."]

            # 문장의 끝 어미가 일반적인 종결어로 끝날 때만 교체
            if any(text.endswith(e) for e in polite_endings + ["다.", "어."]):
                for e in polite_endings + ["다.", "어."]:
                    if text.endswith(e):
                        techniques.append(text[:-len(e)] + random.choice(plain_endings))
                        break
        else:
            # 20% 확률로 존댓말 유지 → 어미만 살짝 변형
            polite_variants = ["요.", "네요.", "에요.", "예요.", "습니다."]
            if any(text.endswith(e) for e in polite_variants):
                techniques.append(text)

        # 2️⃣ 감정 강화 표현 추가 (감정이 강한 반말체에 어울리게)
        intensifiers = [" 진짜", " 너무", " 완전", " 진심", " 좀", " 되게", " 엄청"]
        if random.random() < 0.4 and " " in text:
            words = text.split()
            insert_pos = random.randint(0, len(words)-1)
            words.insert(insert_pos, random.choice(intensifiers).strip())
            techniques.append(" ".join(words))

        # 3️⃣ 감탄사 추가 (반말 화법용)
        exclamations = ["아 ", "어 ", "와 ", "헐 ", "오 ", "음 ", "에휴 ", "야 "]
        if random.random() < 0.3:
            techniques.append(random.choice(exclamations) + text)

        # 4️⃣ 문장 어조 변화 (느낌표/마침표 변형)
        if text.endswith("!") and random.random() < 0.5:
            techniques.append(text[:-1] + ".")
        elif text.endswith(".") and random.random() < 0.5:
            techniques.append(text[:-1] + "!")

        # 5️⃣ 감정 어투 표현 추가 (감정 문장용)
        mood_suffix = ["ㅎㅎ", "ㅋㅋ", "ㅠㅠ", "…", "!!"]
        if random.random() < 0.25:
            techniques.append(text + random.choice(mood_suffix))

        # 6. 감정별 키워드 강화
        base = text.rstrip("!. ")
        if label == "공포":
            fear_suffixes = [
                " 괜히 불안해서 마음이 조마조마하다.",
                " 뭔가 불길한 예감이 들어서 무섭다.",
                " 너무 긴장돼서 심장이 두근거린다.",
                " 혹시 잘못된 걸까봐 걱정된다.",
                " 진짜 무서워서 손이 떨린다.",
                " 괜히 불안해서 잠이 안 온다.",
                " 불길한 생각이 자꾸 머릿속을 맴돈다.",
                " 너무 무서워서 아무것도 못 하겠다.",
                " 가슴이 답답하고 불안하다.",
                " 뭔가 잘못될 것 같은 느낌이 든다.",
                " 갑자기 소름이 돋을 만큼 무섭다.",
                " 숨이 막힐 정도로 긴장된다.",
                " 계속 불안한 생각이 머릿속을 떠나지 않는다.",
                " 너무 무서워서 눈물이 날 것 같다.",
                " 몸이 굳을 만큼 두려움을 느낀다."
            ]
            if random.random() < 0.75:
                techniques.append(base + random.choice(fear_suffixes))
                
        elif label == "놀람":
            surprise_suffixes = [
                " 진짜 깜짝 놀랐어!",
                " 와... 이건 완전 예상 밖이야!",
                " 헐, 믿기지가 않아. 너무 당황스러워.",
                " 세상에, 이렇게 될 줄은 몰랐어!",
                " 진짜 충격적이야!",
                " 순간 심장이 쿵 내려앉았어.",
                " 너무 놀라서 손이 멈췄어.",
                " 이런 일은 처음이라서 진짜 놀랐어.",
                " 머릿속이 하얘질 정도로 놀랐어.",
                " 상상도 못 했던 일이야. 깜짝 놀랐어!"
            ]
            if random.random() < 0.7:
                techniques.append(base + random.choice(surprise_suffixes))
                
        elif label == "슬픔":
            sorrow_suffixes = [
                " 너무 아파서 눈물이 멈추지 않는다.",
                " 마음이 무너지는 것 같아.",
                " 잊으려 해도 자꾸 생각나서 괴롭다.",
                " 견디기 힘들 만큼 외롭다.",
                " 정말 소중했던 걸 잃은 느낌이다.",
                " 아무도 내 마음을 몰라주는 것 같아 슬프다.",
                " 하루하루가 너무 힘들고 지친다.",
                " 그냥 모든 게 허무하게 느껴진다.",
                " 이별의 아픔이 아직도 마음속에 남아 있다.",
                " 눈물이 저절로 흘러내린다."
            ]
            if random.random() < 0.7:
                techniques.append(base + random.choice(sorrow_suffixes))
                
        elif label == "분노":
            anger_suffixes = [
                " 진짜 너무 화난다.",
                " 도대체 왜 이런 일이 생기는 거야?",
                " 미쳐버릴 것 같아, 너무 짜증나.",
                " 진짜 말도 안 돼, 어이가 없다.",
                " 아니 도대체 왜 저래!",
                " 너무 답답하고 화가 치밀어 오른다.",
                " 이런 건 정말 용서가 안 돼.",
                " 화나서 손이 덜덜 떨린다.",
                " 짜증나서 말이 안 나온다.",
                " 진짜 열받아서 미치겠다."
            ]
            if random.random() < 0.7:
                techniques.append(base + random.choice(anger_suffixes))
            
        elif label == "행복":
            happy_suffixes = [
                " 정말 기분이 좋아!",
                " 너무 행복하다.",
                " 오늘은 왠지 모든 게 잘 될 것 같아.",
                " 웃음이 절로 난다.",
                " 진짜 즐겁고 신난다!",
                " 마음이 따뜻해지고 설렌다.",
                " 너무 좋아서 기분이 날아갈 것 같아.",
                " 행복해서 계속 웃음이 나온다.",
                " 이렇게 기쁠 수가 있나!",
                " 세상이 다 예뻐 보인다."
            ]
            if random.random() < 0.7:
                techniques.append(base + random.choice(happy_suffixes))

        return random.choice(techniques) if techniques else text
    
    # 클래스별 데이터 증강
    augmented_dfs = []
    for emotion in emotion_labels:
        emotion_df = train_df[train_df['Emotion'] == emotion]
        current_size = len(emotion_df)
        
        if current_size < target_size:
            additional_needed = target_size - current_size

            if emotion == '분노':
                multiplier = 1.2
                print(f"{emotion}: {current_size} → {target_size} (강화 증강: +{int(additional_needed * multiplier)})")
            else:
                multiplier = 1.0
                print(f"{emotion}: {current_size} → {target_size} (일반 증강: +{additional_needed})")

            additional = emotion_df.sample(n=int(additional_needed * multiplier), replace=True).copy()
            additional['Sentence'] = additional.apply(lambda row: advanced_augment(row['Sentence'], row['Emotion']), axis=1)
            
            augmented_dfs.append(pd.concat([emotion_df, additional]))
        else:
            augmented_dfs.append(emotion_df)
            print(f"{emotion}: {current_size} (변화 없음)")
    
    train_df = pd.concat(augmented_dfs, ignore_index=True)
    
    print("\n=== 증강 후 학습 데이터셋 레이블 분포 ===")
    print(train_df['Emotion'].value_counts())
    print(f"총 학습 데이터 개수: {len(train_df)}")
    
    print("\n=== 데이터셋 분할 결과 ===")
    print(f"학습: {len(train_df)}, 검증: {len(val_df)}, 테스트: {len(test_df)}")
    
    # 4. 클래스 가중치 설정 (분노 리콜 보강)
    manual_weights = {
        '공포': 1.35,   # 유지
        '놀람': 1.35,   # ↑ Recall 보강
        '분노': 1.05,   # ↓ 이미 충분히 강함
        '슬픔': 1.20,   # 유지
        '행복': 0.90    # ↓ 강한 클래스 완화
    }

    weights = torch.tensor([manual_weights[label] for label in emotion_labels])

    print("\n=== 개선된 클래스별 가중치 ===")
    for label in emotion_labels:
        print(f"{label}: {manual_weights[label]:.2f}")
    
    # 5. 학습/검증용 데이터셋 준비
    train_texts = train_df['Sentence'].tolist()
    train_labels = train_df['Emotion'].map(label2id).tolist()
    val_texts = val_df['Sentence'].tolist()
    val_labels = val_df['Emotion'].map(label2id).tolist()
    
    test_df.to_csv('./test_data.csv', index=False)
    print("\n테스트 데이터가 'test_data.csv'에 저장되었습니다.")
    
    # 6. 토크나이저 및 데이터셋 생성
    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained("beomi/KcELECTRA-base-v2022")
    train_dataset = EmotionDataset(train_texts, train_labels, tokenizer)
    val_dataset = EmotionDataset(val_texts, val_labels, tokenizer)
    
    # 7. 모델 준비
    from transformers import ElectraForSequenceClassification
    model = ElectraForSequenceClassification.from_pretrained(
        "beomi/KcELECTRA-base-v2022",
        num_labels=len(emotion_labels),
        hidden_dropout_prob=0.2,
        attention_probs_dropout_prob=0.2
    )
    
    # Focal Loss를 적용한 Trainer
    class FocalLossTrainer(Trainer):
        def __init__(self, *args, alpha=1.0, gamma=2.0, **kwargs):
            super().__init__(*args, **kwargs)
            self.alpha = alpha
            self.gamma = gamma
        
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            
            ce_loss = torch.nn.functional.cross_entropy(
                logits, labels, weight=weights.to(model.device), reduction='none'
            )
            pt = torch.exp(-ce_loss)
            focal_loss = (self.alpha * (1-pt)**self.gamma * ce_loss).mean()
            
            return (focal_loss, outputs) if return_outputs else focal_loss
    
    # 8. 학습 설정
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=6,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=200,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        report_to="none",
        learning_rate=1.6e-5,
        warmup_ratio=0.1,
        lr_scheduler_type='cosine',
        fp16=True,
        max_grad_norm=0.8,
        save_safetensors=True,
        label_smoothing_factor=0.03,
    )
    print("eval_strategy:", training_args.eval_strategy)
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        
        accuracy = np.mean(predictions == labels)
        
        from sklearn.metrics import f1_score, precision_score, recall_score
        macro_f1 = f1_score(labels, predictions, average='macro')
        macro_precision = precision_score(labels, predictions, average='macro', zero_division=0)
        macro_recall = recall_score(labels, predictions, average='macro', zero_division=0)
        
        class_f1 = f1_score(labels, predictions, average=None, zero_division=0)
        class_f1_dict = {f"{emotion}_f1": f1 for emotion, f1 in zip(emotion_labels, class_f1)}
        
        return {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            **class_f1_dict
        }
    
    from transformers import EarlyStoppingCallback
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=3,
        early_stopping_threshold=0.001
    )
    
    trainer = FocalLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[PrintProgressCallback(), early_stopping],
        alpha=0.25,
        gamma=2.0
    )
    
    print("처음부터 학습을 시작합니다...")
    trainer.train()
    
    # 9. 모델 저장
    model.save_pretrained('./finetuned_kcelectra')
    tokenizer.save_pretrained('./finetuned_kcelectra')
    print("모델과 토크나이저가 './finetuned_kcelectra'에 저장되었습니다.")

def evaluate_on_test_data(model_path="./finetuned_kcelectra", dataset_path="./test_data.csv"):
    """저장된 테스트 데이터로 모델 성능을 평가합니다."""
    print("\n저장된 테스트 데이터에서 모델 성능을 평가합니다...\n")

    model, tokenizer = load_koelectra_model(use_saved=True, model_path=model_path)
    test_df = pd.read_csv(dataset_path)
    test_df = test_df[test_df['Emotion'].isin(label2id)]

    print("테스트 데이터의 감정 분포:")
    print(test_df['Emotion'].value_counts())

    true_labels = test_df['Emotion'].map(label2id).tolist()
    pred_labels = []

    print("\n평가 진행 중...")
    for idx, sentence in enumerate(test_df['Sentence'].tolist()):
        result = predict_emotion(sentence, model, tokenizer)
        pred_emotion = result['emotion']
        pred_labels.append(label2id[pred_emotion])

        if idx % 500 == 0:
            print(f"진행률: {idx}/{len(test_df)}")

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    accuracy = accuracy_score(true_labels, pred_labels)
    macro_f1 = f1_score(true_labels, pred_labels, average='macro')
    report = classification_report(true_labels, pred_labels, target_names=emotion_labels)
    conf_matrix = confusion_matrix(true_labels, pred_labels)

    print(f"\n=== 테스트 세트 최종 평가 결과 ===")
    print(f"정확도: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print("\n분류 리포트:")
    print(report)
    print("\n혼동 행렬:")
    print(conf_matrix)

def _collect_probability_table(df, model, tokenizer, max_length=128, batch_size=32, logit_bias=None):
    """모든 샘플에 대한 softmax 확률과 상위 2개 정보를 DataFrame으로 반환합니다."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    all_probs = []
    sentences = df["Sentence"].tolist()

    for start in range(0, len(sentences), batch_size):
        batch_texts = sentences[start : start + batch_size]
        encodings = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        encodings = {key: tensor.to(device) for key, tensor in encodings.items()}
        with torch.no_grad():
            logits = model(**encodings).logits
            if logit_bias is not None:
                logits = logits + logit_bias.to(device)
        probs = softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)

    prob_matrix = np.concatenate(all_probs, axis=0)
    sorted_indices = np.argsort(prob_matrix, axis=1)
    top1_idx = sorted_indices[:, -1]
    top2_idx = sorted_indices[:, -2]

    top1_prob = prob_matrix[np.arange(prob_matrix.shape[0]), top1_idx]
    top2_prob = prob_matrix[np.arange(prob_matrix.shape[0]), top2_idx]

    prob_df = pd.DataFrame(
        {
            "true_label": df["Emotion"].tolist(),
            "top1_idx": top1_idx,
            "top1_label": [emotion_labels[i] for i in top1_idx],
            "top1_prob": top1_prob,
            "top2_idx": top2_idx,
            "top2_label": [emotion_labels[i] for i in top2_idx],
            "top2_prob": top2_prob,
        }
    )
    prob_df["margin"] = prob_df["top1_prob"] - prob_df["top2_prob"]

    return prob_df, prob_matrix

def _grid_search_thresholds(prob_df, t1_values=None, t2_values=None):
    """최대 확률(t1)과 상위-2위 차이(t2)의 격자를 탐색하여 메트릭을 계산합니다."""
    if t1_values is None:
        t1_values = np.arange(0.55, 0.71, 0.01)
    if t2_values is None:
        t2_values = np.arange(0.05, 0.21, 0.01)

    label_counts = prob_df["true_label"].value_counts()
    pred_correct = prob_df["top1_label"] == prob_df["true_label"]

    results = []
    for t1 in t1_values:
        for t2 in t2_values:
            accept_mask = (prob_df["top1_prob"] >= t1) & (prob_df["margin"] >= t2)
            accepted = prob_df[accept_mask]
            accepted_count = int(accept_mask.sum())
            coverage = accepted_count / len(prob_df)
            undefined_rate = 1.0 - coverage

            if accepted_count == 0:
                accuracy = np.nan
            else:
                accuracy = (accepted["top1_label"] == accepted["true_label"]).mean()

            per_class_recall = {}
            for label in emotion_labels:
                total = label_counts.get(label, 0)
                if total == 0:
                    per_class_recall[label] = np.nan
                    continue
                correct = ((accept_mask) & (prob_df["true_label"] == label) & pred_correct).sum()
                per_class_recall[label] = correct / total

            macro_recall = np.nanmean(list(per_class_recall.values()))
            score = macro_recall * coverage if not np.isnan(macro_recall) else np.nan

            results.append(
                {
                    "t1": round(float(t1), 3),
                    "t2": round(float(t2), 3),
                    "accepted_count": accepted_count,
                    "coverage": coverage,
                    "undefined_rate": undefined_rate,
                    "accuracy_on_accepted": accuracy,
                    "macro_recall": macro_recall,
                    "score_macro_recall_x_coverage": score,
                    **{f"{label}_recall": per_class_recall[label] for label in emotion_labels},
                }
            )

    results_df = pd.DataFrame(results)
    results_df.sort_values(
        by=["score_macro_recall_x_coverage", "coverage"],
        ascending=[False, False],
        inplace=True,
    )
    return results_df

def analyze_thresholds(
    model_path="./finetuned_kcelectra",
    dataset_path="./test_data.csv",
    save_matrix=True,
    output_prefix="threshold_analysis",
    logit_bias=None,
):
    """임계값 탐색 과정을 실행하고 요약을 출력합니다."""
    print("\n=== 임계값 분석을 위한 확률 표 구성 ===")
    model, tokenizer = load_koelectra_model(use_saved=True, model_path=model_path)

    df = pd.read_csv(dataset_path)
    df = df[df["Emotion"].isin(label2id)].reset_index(drop=True)
    print(f"분석 대상 샘플 수: {len(df)}")

    prob_df, prob_matrix = _collect_probability_table(
        df, model, tokenizer, logit_bias=logit_bias
    )

    if save_matrix:
        prob_df.to_csv(f"{output_prefix}_prob_table.csv", index=False)
        np.save(f"{output_prefix}_prob_matrix.npy", prob_matrix)
        print(f"- 확률 표: {output_prefix}_prob_table.csv 저장")
        print(f"- 원시 확률 행렬: {output_prefix}_prob_matrix.npy 저장")

    print("\n=== 기본 성능 (임계값 없이) ===")
    baseline_accuracy = (prob_df["top1_label"] == prob_df["true_label"]).mean()
    per_label_baseline = prob_df.groupby("true_label").apply(
        lambda grp: (grp["top1_label"] == grp["true_label"]).mean()
    )
    for label, val in per_label_baseline.items():
        print(f"{label}: {val:.4f}")
    print(f"전체 정확도: {baseline_accuracy:.4f}")

    print("\n=== 임계값 격자 탐색 ===")
    grid_df = _grid_search_thresholds(prob_df)
    grid_path = f"{output_prefix}_grid_search.csv"
    grid_df.to_csv(grid_path, index=False)
    print(f"- 격자 탐색 결과: {grid_path} 저장")
    print("\n상위 10개 조합:")
    preview_cols = [
        "t1",
        "t2",
        "coverage",
        "undefined_rate",
        "accuracy_on_accepted",
        "macro_recall",
        "공포_recall",
        "놀람_recall",
        "슬픔_recall",
    ]
    print(grid_df[preview_cols].head(10).to_string(index=False))

def interactive_inference():
    print("\n=== KoELECTRA 감정 실시간 예측 ===")
    model, tokenizer = load_koelectra_model(use_saved=True, model_path="./finetuned_kcelectra")

    print("\n명령어:")
    print("  - 'exit': 종료\n")

    while True:
        text = input("\n문장 입력: ")

        if text.strip().lower() == 'exit':
            print("종료합니다.")
            break

        result = predict_emotion(text, model, tokenizer)

        print(f"\n예측 감정: {result['emotion']} (신뢰도: {result['confidence']:.4f})")

        print("\n모든 감정 확률:")
        for emotion, prob in sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 30)
            print(f"  {emotion:4s}: {prob:.4f} {bar}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KoELECTRA 감정 분류 유틸리티")
    parser.add_argument(
        "--mode",
        choices=["finetune", "evaluate", "interactive", "thresholds"],
        default="evaluate",
        help="실행할 기능을 선택합니다.",
    )
    parser.add_argument(
        "--model-path",
        default="./finetuned_kcelectra",
        help="사전 학습 또는 파인튜닝된 모델 경로",
    )
    parser.add_argument(
        "--dataset-path",
        default="./test_data.csv",
        help="평가/분석용 CSV 데이터 경로",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="임계값 분석 시 CSV/NPY 저장을 생략합니다.",
    )
    args = parser.parse_args()

    if args.mode == "finetune":
        finetune_and_save()
    elif args.mode == "evaluate":
        evaluate_on_test_data(model_path=args.model_path, dataset_path=args.dataset_path)
    elif args.mode == "interactive":
        interactive_inference()
    elif args.mode == "thresholds":
        analyze_thresholds(
            model_path=args.model_path,
            dataset_path=args.dataset_path,
            save_matrix=not args.no_save,
        )
