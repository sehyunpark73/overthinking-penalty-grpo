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
- completion은 생성한 token 전체(reasoning, response)다.
- 잘림은 최대 생성 길이에 닿은 것이다.
#### 모델
- Qwen3.5-2B를 thinking mode로 쓴다.
- language model layer의 linear weight만 NVFP4로 양자화한다.
#### 생성
- vLLM 0.30.0으로, Qwen 권장 설정(temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5)을 따른다.
- 평가 최대 생성 길이는 16384다.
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

#### NVFP4 reasoning 경향
> 학습 전에, BF16과 비교해 NVFP4의 reasoning 경향을 확인한다.
- NVFP4는 BF16보다 정확도가 떨어지고, 잃은 문제는 대부분 잘린 문제다.
- NVFP4는 overthinking 단어를 더 쓰고, 마무리 단어(answer, final)는 덜 쓴다.
- NVFP4는 BF16과 비슷한 시점에 정답을 처음 쓰지만, 그 뒤 reasoning이 더 길다.
- **따라서 NVFP4는 정답을 찾은 뒤에도 확인을 끝내지 못해 잘리는 것일 수 있다.**
<details><summary>그림 및 설정</summary>

![](figures/Qwen3.5-2B/nvfp4_words.png)
![](figures/Qwen3.5-2B/nvfp4_accuracy.png)
- seed 0만 비교한다.
- 단어 빈도는 BF16이 맞히고 NVFP4가 잘리지 않은 문제에서 센다.
- 정답 위치는 둘 다 맞히고 정답 숫자가 문제에 없는 문제에서 찾는다.
- 정답 위치는 정답 숫자가 reasoning에 처음 나온 token으로 정한다.
</details>

#### GRPO 학습
> NVFP4 모델에 overthinking 단어 수만큼 penalty를 주고 GRPO로 학습한다.
- GRPO는 overthinking 단어를 덜 쓰고, 정답을 쓴 뒤 reasoning이 짧아진다.
- 그래서 잘림이 크게 준다.
- 그러나 잘리지 않은 답을 더 틀려, 정확도는 오히려 조금 떨어진다.
- **따라서 overthinking 단어 penalty는 정답 뒤 확인을 줄이지만, 필요한 확인까지 줄일 수 있다.**
<details><summary>그림 및 설정</summary>

![](figures/Qwen3.5-2B/grpo_words.png)
![](figures/Qwen3.5-2B/grpo_accuracy.png)
$$
\begin{aligned}&
R_{i,j} = \begin{cases} 1 - \min(\lambda\,n_{i,j},\ 0.5) & \text{if correct} \\ 0 & \text{otherwise} \end{cases} \\&
A_{i,j} = R_{i,j} - \operatorname{mean}_j(R_{i,j}) \\&
\mathcal{L} = -\frac{1}{T} \sum_{i}\sum_{j} A_{i,j} \log \pi_\theta(\mathcal{C}_{i,j} \mid \mathcal{P}_i)
\end{aligned}
$$
| 기호 | 뜻 |
|---|---|
| $i$ | step의 문제 번호 (1~8) |
| $j$ | 문제마다 생성 번호 (1~8) |
| $\mathcal{P}_i$ | 문제 $i$의 prompt token (chat template 적용) |
| $\mathcal{C}_{i,j}$ | 문제 $i$의 $j$번째 completion token |
| $n_{i,j}$ | $\mathcal{C}_{i,j}$ reasoning의 overthinking 단어 수 |
| $\lambda$ | overthinking 단어 하나당 penalty (0.005) |
| $T$ | step의 전체 completion token 수 |
- 학습 정확도가 떨어져, 200문제 checkpoint로 평가한다.
- learning rate 1e-6은 무너져, 1e-7로 줄인다.
- $\lambda$ 0.01은 단어 50개부터 penalty가 상한 0.5가 된다. 학습 전 NVFP4가 맞힌 답의 29%는 overthinking 단어가 50개 이상이었다. 따라서 0.005로 줄여 상한에 덜 닿도록 한다.
- advantage를 표준편차로 나누면 8번 생성 모두 맞힌 문제에서 overthinking 단어 수 차이가 정답 여부만큼 크게 반영되어, 정확도보다 단어를 줄이는 쪽으로 학습될 수 있다. 따라서 표준편차로 나누지 않는다.
</details>
