***공주대학교 인공지능학부 2026 2학기 음성인식 과제***

---

## `make_scp.py`

다운로드한 AudioMNIST의 `./data` 폴더를 여기에 옮긴 후 사용한다.
`./data` 폴더의 학습 데이터를 `<audio_file_id>\t<path>`의 형태로 저장한다.

---

## `extract_feat.py`

만들어진 `./scp/wav_audiomnist.scp` 를 통해 멜 스펙토그램의 형태로 추출, `feat/xxx/xxx.npy` 파일로 저장 후,

`./scp/` 에 관련 scp 파일을 저장한다

---

## `split_subset.py`

만들어진 `./scp/mfbank40_audiomnist.scp` 를 화자와 세션 기준으로 `train`, `dev`, `eval` 로 분할하여 `./scp/` 에 각각의 scp 파일로 저장한다.

---

## `./exp/train_model.py`

분할된 `train`, `dev` scp 파일을 이용해 모델을 학습하고 검증한다.
검증 정확도가 가장 높은 모델 가중치는 `./models/best_model.pth` 에, 학습 과정의 loss 및 정확도 그래프는 `./plots/` 에 저장한다.

---

## `./exp/eval_model.py`

`./models/best_model.pth` 에 저장된 모델 가중치를 불러와 분할된 `eval` scp 파일을 기준으로 모델을 평가한다.
평가 결과인 loss 와 정확도를 출력한다.

