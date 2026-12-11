# overthinking penalty GRPO

## 배경
이전 [프로젝트](https://github.com/sehyunpark73/multilingual-reasoning-quantization)를 하며 읽은 [quantized reasoning models ...](https://arxiv.org/abs/2606.00206)에서, 양자화한 reasoning 모델이 overthinking 단어를 더 많이 쓰며 reasoning이 길어진다는 것을 확인했다.
강화학습 과목의 과제로, overthinking 단어에 penalty를 주면 이를 줄일 수 있는지 GRPO로 확인한다.

## 실험
<details><summary>공통 설정</summary>

#### 용어
- BF16은 양자화하지 않은 원래 모델이다.
- NVFP4는 NVFP4로 양자화한 모델이다.
- reasoning은 thinking mode에서 쓴 text다.
- response는 reasoning 뒤 text다.
- overthinking 단어는 wait, but, however, hmm, wrong, alternatively, maybe, perhaps다.
- 잘림은 최대 생성 길이에 닿은 것이다.
#### 모델
- Qwen3.5-2B를 thinking mode로 쓴다.
- language model layer의 linear weight만 NVFP4로 양자화한다.
#### 생성
- vLLM 0.30.0으로, Qwen 권장 설정(temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5)을 따른다.
- 최대 생성 길이는 16384다.
#### 평가
- 학습 문제와 겹치지 않는 GSM8K test 1319문제를 zero-shot으로 푼다.
- response의 "Answer:" 뒤 숫자를 채점한다.
#### 학습
- GSM8K train 앞 800문제를 섞어 학습한다.
- step마다 8문제를 8번씩 생성하고 한 번 업데이트한다.
- QAT로, forward는 NVFP4로 양자화한 weight를 쓴다.
- backward는 양자화하지 않은 원래 weight를 업데이트한다.
- optimizer는 AdamW(weight decay 0)다.
- 최대 생성 길이는 8192다.
- 200문제마다 NVFP4로 양자화한 checkpoint를 저장한다.
</details>

### NVFP4 reasoning 경향
> 학습 전에, BF16과 비교해 NVFP4의 reasoning 경향을 확인한다.
- NVFP4는 정확도가 88.9%에서 78.5%로 떨어진다.
- 잃은 문제는 대부분 잘린 문제다.
- NVFP4는 overthinking 단어를 더 쓴다.
- NVFP4는 마무리 단어(answer, final)를 덜 쓴다.
- NVFP4는 BF16과 비슷한 시점에 정답을 처음 쓴다.
- 그러나 NVFP4는 정답을 쓴 뒤 reasoning이 더 길다.
- 정답을 쓴 뒤에는 NVFP4가 overthinking 단어를 더 자주 쓴다.
<details><summary>그림 및 설정</summary>

![](figures/Qwen3.5-2B/gsm8k_words.png)
![](figures/Qwen3.5-2B/gsm8k_positions.png)
- seed 0만 비교한다.
- 단어 빈도는 BF16이 맞히고 NVFP4가 잘리지 않은 문제에서 센다.
- 정답 위치는 둘 다 맞히고 정답 숫자가 문제에 없는 문제에서 찾는다.
- 정답 위치는 정답 숫자가 reasoning에 처음 나온 token으로 정한다.
</details>
