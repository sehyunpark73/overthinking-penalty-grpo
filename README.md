# overthinking penalty GRPO

## 배경
이전 [프로젝트](https://github.com/sehyunpark73/multilingual-reasoning-quantization)에서 읽은 [논문](https://arxiv.org/abs/2606.00206)에서는, 양자화한 reasoning 모델이 overthinking 단어를 더 많이 쓰며 reasoning이 길어진다고 보고했다.
강화학습 과목의 과제로, overthinking 단어에 penalty를 주면 overthinking 단어와 reasoning 길이를 줄일 수 있는지 GRPO로 확인한다.

## 실험
<details><summary>공통 설정</summary>

#### 용어
- BF16은 양자화하지 않은 원래 모델이다.
- NVFP4는 NVFP4로 양자화한 모델이다.
- GRPO는 NVFP4를 overthinking 단어 하나당 penalty로 GRPO 학습한 모델이다.
- problem은 GSM8K 샘플 하나(question, answer)다.
- question은 GSM8K 문제 본문이고, answer는 정답 숫자다.
- instruction은 풀이 뒤 마지막 줄에 "Answer:"로 답하라는 문장이다.
- prompt는 instruction 뒤에 question을 붙인 text다.
- completion은 생성한 token 전체(reasoning, response)다.
- reasoning은 thinking mode에서 쓴 text다.
- response는 reasoning 뒤 text다.
- prediction은 response의 "Answer:" 뒤 숫자다.
- truncated는 최대 생성 길이에 닿은 completion이다.
- repeat은 끝에서 200~150번째 글자 50개가 그 앞에 5번 이상 나오는 truncated completion이다.
- overthinking 단어는 wait, but, however, hmm, wrong, alternatively, maybe, perhaps다.
- 단어 빈도는 reasoning 1000 token당 그 단어가 나온 횟수다.
#### 모델
- Qwen3.5-2B를 thinking mode로 쓴다.
- language model layer의 linear weight만 NVFP4로 양자화한다.
#### 생성
- vLLM 0.30.0으로, Qwen 권장 설정(temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5)을 따른다.
- 최대 생성 길이는 평가와 학습 모두 16384다.
#### 평가
- GSM8K test 1319 problem을 zero-shot으로, seed 0에서 한 번씩 푼다.
- prediction이 answer와 같으면 맞힌 것이다.
- truncated 제외 정확도는 그림의 모든 모델이 truncated 되지 않은 problem에서 잰 정확도다.
- 늘어난/줄어든 단어와 overthinking 단어 횟수는 기준 모델이 맞히고 비교 모델이 truncated 되지 않은 problem에서 센다.
- 첫 answer 위치는 answer가 reasoning에 처음 나온 token이다.
- 첫 answer 위치는 그림의 모든 모델이 맞히고, question에 answer가 없고, reasoning에 answer가 있는 problem에서 찾는다.
  - question에 answer가 있으면 question을 옮겨 적을 때 위치가 잡힌다.
- overthinking 단어 위치는 250 token 구간마다, 그 구간을 끝까지 채운 reasoning의 overthinking 단어 빈도 평균이다.
- `</think>` 확률은 줄 시작에서, overthinking 단어 확률은 문장 시작에서 잰다.
  - format은 answer 형식을 말하는 줄이고, overthinking 단어 확률에서 뺀다.
  - 확률은 첫 answer 후 500 token 구간마다 평균 낸다.
  - 확률은 BF16이 맞히고, question에 answer가 없는 problem에서 비교한다.
- reasoning이 50개 미만인 구간은 그리지 않는다.
#### 학습
- GSM8K train 앞 200 problem을 섞어 한 번씩 학습하고, NVFP4로 양자화해 저장한다.
  - 시간과 자원(colab)이 부족해 200 problem만 학습했다.
- step마다 problem 8개에 completion을 8개씩 생성하고 한 번 update한다.
- QAT로, forward는 NVFP4로 양자화한 weight를 쓰고, backward는 양자화하지 않은 원래 weight를 update한다.
- optimizer는 AdamW, weight decay 0, learning rate 1e-7이다.
</details>

#### NVFP4 reasoning 경향
> 학습 전에, BF16과 비교해 NVFP4의 reasoning 경향을 확인한다.

![](figures/Qwen3.5-2B/nvfp4_words.png)
![](figures/Qwen3.5-2B/nvfp4_accuracy.png)
- NVFP4는 BF16보다 정확도가 떨어진다.
- 잃은 problem의 completion은 대부분 truncated다.
- NVFP4는 BF16과 비슷한 시점에 answer를 처음 쓴다.
- 그러나 그 뒤 reasoning이 더 길다.
- 그 뒤 reasoning에서 overthinking 단어를 더 자주 쓴다.
- 마무리 단어 "answer", "final"은 덜 쓴다.
- **따라서 NVFP4는 answer를 찾은 뒤에도 확인을 끝내지 못해 truncated 되는 것일 수 있다.**

#### GRPO 학습
> NVFP4 모델에 overthinking 단어 수만큼 penalty를 주고 GRPO로 학습한다. 비교군 GRPO word_penalty=0은 penalty 없이 같은 설정으로 학습한다.

![](figures/Qwen3.5-2B/grpo_words.png)
![](figures/Qwen3.5-2B/grpo_accuracy.png)
- GRPO word_penalty=0은 NVFP4보다 truncated가 줄고 정확도가 오른다.
- 다만 truncated 제외 정확도는 오르지 않는다.
- 즉 정확도가 오른 것은 truncated가 줄어서다.
- penalty를 0.001, 0.005로 높일수록 overthinking 단어와 첫 answer 후 reasoning이 더 준다.
- 그러나 truncated 제외 정확도도 더 떨어져, 0.001도 penalty가 없을 때보다 정확도가 낮다.
- **따라서 penalty를 준 모델은 overthinking 단어와 reasoning 길이가 줄었지만, 약한 penalty로도 정확도를 잃었다.**
<details><summary>설정</summary>

$$
\begin{aligned}&
R_{i,j} = \begin{cases} 1 - \min(\lambda\,n_{i,j},\ 0.5) & \text{if correct} \\ 0 & \text{otherwise} \end{cases} \\&
A_{i,j} = R_{i,j} - \text{mean}_j(R_{i,j}) \\&
\mathcal{L} = -\frac{1}{T} \sum_{i}\sum_{j} A_{i,j} \log \pi_\theta(\mathcal{C}_{i,j} \mid \mathcal{P}_i)
\end{aligned}
$$
| 기호 | 뜻 |
|---|---|
| $i$ | step의 problem 번호 (1~8) |
| $j$ | problem마다 completion 번호 (1~8) |
| $\mathcal{P}_i$ | problem $i$의 prompt token (chat template 적용) |
| $\mathcal{C}_{i,j}$ | problem $i$의 $j$번째 completion token |
| $n_{i,j}$ | $\mathcal{C}_{i,j}$ reasoning의 overthinking 단어 수 |
| $\lambda$ | overthinking 단어 하나당 penalty (0.001, 0.005) |
| $T$ | step의 전체 completion token 수 |
- $\lambda$는 0.005로 정했고, 정확도를 크게 잃어 더 약한 0.001도 학습했다.
  - 0.01이면 overthinking 단어 50개부터 penalty가 상한 0.5에 닿는데, 학습 전 NVFP4가 맞힌 completion의 32%가 50개 이상이다.
- advantage는 표준편차로 나누지 않는다.
  - 나누면 completion 8개를 모두 맞힌 problem에서도 overthinking 단어 수 차이가 맞힘 여부만큼 크게 반영되어, 정확도보다 단어를 줄이는 쪽으로 학습될 수 있다.
</details>

#### 같은 reasoning에서 확률 비교
> GRPO 학습이 정확도를 크게 잃어서, 다음 학습 전에 NVFP4의 reasoning이 BF16과 어디서 달라지는지 먼저 확인한다. NVFP4가 쓴 같은 reasoning을 두 모델에 넣고, 첫 answer 후 확률을 비교한다.

![](figures/Qwen3.5-2B/nvfp4_branch.png)
- 첫 answer 직후에는 두 모델이 reasoning을 끝낼 확률(\</think>)이 비슷하다.
- 그러나 reasoning이 길어질수록 NVFP4가 reasoning을 끝낼 확률은 BF16보다 더 낮아진다.
- overthinking 단어 확률은 reasoning이 길어질수록 두 모델 모두 높아진다.
- overthinking 단어 확률은 NVFP4가 조금 더 높다.
- 그러나 BF16과의 비율 차이는 reasoning을 끝낼 확률보다 작다.
- **따라서 NVFP4는 overthinking 단어를 더 쓰는 것보다 reasoning을 끝내지 못하는 쪽으로 BF16과 더 크게 달라진다.**

#### GRPO 학습 후 확률 비교
> 앞에서 NVFP4는 BF16보다 reasoning을 끝낼 확률이 낮았다. 그런데 비교군인 GRPO word_penalty=0은 맞혔는지만 보상으로 주었는데도 truncated가 크게 줄었다. 이 GRPO가 reasoning을 끝낼 확률을 BF16만큼 되돌렸는지 확인한다. BF16이 쓴 같은 reasoning을 세 모델에 넣고, 첫 answer 후 확률을 비교한다.

![](figures/Qwen3.5-2B/grpo_branch.png)
- GRPO가 reasoning을 끝낼 확률은 초반에는 BF16과 비슷하다.
- 그러나 reasoning이 길어지면 BF16보다 낮아져 NVFP4에 가까워진다.
- GRPO의 overthinking 단어 확률은 NVFP4뿐 아니라 BF16보다도 낮다.
- **따라서 맞혔는지만 보상으로 주면 overthinking 단어 확률은 낮아지지만, reasoning을 끝낼 확률은 일부만 돌아온다.**

#### 생성할 때 logit 변경
> 학습 없이 생성할 때 overthinking 단어의 logit을 1 낮추거나(word_logit_penalty=1) \</think>의 logit을 1 높여(reasoning_end_logit_bonus=1), 어느 쪽이 truncated를 줄이는지 확인한다.

![](figures/Qwen3.5-2B/logit_accuracy.png)
- NVFP4에서 \</think>의 logit을 높이면 truncated가 조금만 준다.
- overthinking 단어의 logit을 낮추면 truncated가 절반으로 줄고, 그만큼 정확도가 오른다.
- BF16도 overthinking 단어의 logit을 낮추면 truncated가 줄고 정확도가 오른다.
- **따라서 같은 크기로 logit을 바꾸면, \</think>를 높이는 것보다 overthinking 단어를 낮추는 것이 truncated를 더 줄인다.**
