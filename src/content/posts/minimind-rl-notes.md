---
title: 'LLM RL 学习笔记：DPO / PPO / GRPO'
pubDate: 2026-12-24
categories: ['LLM', 'RL']
description: '记录学习 LLM 后训练 RL（DPO、PPO、GRPO）的核心思路、数学推导与源码实现对照。'
---

> 记录学习 LLM 后训练（Post-Training / RL）的笔记，代码对照参考 [MiniMind](https://github.com/jingyaogong/minimind) 的实现。

## 总览

| 算法 | 源码文件 | 离线 / 在线 | 同时维护的模型 | 核心信号来源 | KL 约束方式 |
|---|---|---|---|---|---|
| **DPO** | `trainer/train_dpo.py` | 离线（固定偏好对） | Policy + Ref（2 个） | 偏好对 `(chosen, rejected)` | 隐式融入 `log(π/π_ref)` |
| **PPO** | `trainer/train_ppo.py` | 在线采样（Rollout） | Actor + Critic + Ref + RM（4 个） | Critic 预测价值 $V(s_t)$ + GAE | 显式 KL 惩罚 + `early_stop_kl` |
| **GRPO** | `trainer/train_grpo.py` | 在线采样（Rollout） | Policy + Ref + RM（3 个） | 同 prompt 采样 $G$ 条，组内归一化 | 显式加 `beta * per_token_kl` |

---

## 一、DPO（Direct Preference Optimization）

### 1.1 背景：从 SFT 到偏好对齐

大语言模型在完成预训练（Pretrain）和监督微调（SFT）之后，已经具备了基础的语言能力和指令遵循能力。但 SFT 本质上只给模型看“正样本”——告诉它标准答案该怎么写，却没有明确告诉它哪些回答是不好的。

举个直观的例子：问模型“怎么在 Python 里对列表去重？”，回答 A 直接给出 `list(dict.fromkeys(lst))` 并说明保持顺序；回答 B 写了一大段绕弯子的废话，或者用 `set()` 却没提醒会打乱顺序。只靠 SFT，模型往往会给这两类语法都通顺的回答分配差不多的概率。

为了进一步对齐人类偏好，就需要引入“好坏对比”的反馈信号。在开放式对话里，让人给单条回答打绝对分数（比如 7.3 分还是 7.8 分）很难定标准，但把同一问题的两个回答放在一起做二选一比较（A 比 B 更好）就容易得多。这种成对数据就是**偏好对（Preference Pair）**：

```json
{
  "chosen": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "更偏好的回答 y_w"}
  ],
  "rejected": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "较差的回答 y_l"}
  ]
}
```

### 1.2 优化目标：奖励最大化与 KL 约束的权衡

拿到偏好对 `(问题 x, 好回答 y_w, 差回答 y_l)` 后，最直观的想法是调整模型参数：让好回答的输出概率变高、差回答的输出概率变低。

但如果只朝这一个方向无限制地优化，模型很容易学偏：

- **灾难性遗忘**：为了迎合几千条偏好样本，把原本预训练和 SFT 学来的知识、推理和代码能力覆盖破坏掉。
- **Reward Hacking**：假设偏好数据里恰好有很多“礼貌但很长”的回答，如果不加约束，模型为了刷高分，可能学会不管问什么问题都先输出一大段客套话，甚至退化为复读。

解决办法很直接：保留一份**冻结不动的初始 SFT 模型作为参考模型（Reference Model，记为 $\pi_{\text{ref}}$）**，在最大化奖励的同时，加上一项 **KL 散度惩罚** $D_{\text{KL}}(\pi \,\|\, \pi_{\text{ref}})$，用来衡量新模型 $\pi$ 偏离原始模型 $\pi_{\text{ref}}$ 的程度：

$$
\max_{\pi} \; \mathbb{E}_{x \sim \mathcal{D}} \left[ \underbrace{\mathbb{E}_{y \sim \pi(\cdot \mid x)}\big[r(x, y)\big]}_{\text{尽量拿高分}} - \beta \cdot \underbrace{D_{\text{KL}}\!\left(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\right)}_{\text{别偏离原来的自己太远}} \right]
$$

其中各个符号的含义如下：

- $x \sim \mathcal{D}$：从训练数据集 $\mathcal{D}$ 中采样得到的问题（prompt）。
- $\pi(\cdot \mid x)$：当前正在训练的策略模型（给定问题 $x$ 时，输出不同回答的概率分布）；$y \sim \pi(\cdot \mid x)$ 表示由该模型生成一条回答 $y$。
- $\pi_{\text{ref}}(\cdot \mid x)$：冻结不动的初始 SFT 模型（参考模型）。
- $r(x, y)$：奖励函数，表示“针对问题 $x$，回答 $y$ 的质量打分”（分越高越好）。
- $D_{\text{KL}}\!\left(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\right)$：KL 散度，衡量 $\pi$ 与 $\pi_{\text{ref}}$ 在问题 $x$ 上输出概率分布的差异，值越大说明偏离越远。
- $\beta$：超参数，控制 KL 惩罚的权重。

这里的 KL 散度在定义上是针对**整条回答 $y$ 的概率分布**计算的：

$$
D_{\text{KL}}\!\left(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\right) = \mathbb{E}_{y \sim \pi(\cdot \mid x)}\left[\log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right]
$$

而自回归语言模型生成整句话的概率等于每个位置 token 概率的连乘 $\pi(y \mid x) = \prod_{t=1}^{T} \pi(y_t \mid x, y_{<t})$，放进对数里后，**连乘自然拆成逐个 token 的连加**：

$$
\log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \sum_{t=1}^{T} \Big(\log \pi(y_t \mid x, y_{<t}) - \log \pi_{\text{ref}}(y_t \mid x, y_{<t})\Big)
$$

也就是说，概念上是在比较“整句话”的输出分布，实际计算时则是把回答中每一个 token 位置上两个模型的对数概率差加起来（这也对应后面代码里的 `.sum(dim=1)`）。

**为什么写成 $D_{\text{KL}}(\pi \,\|\, \pi_{\text{ref}})$ 而不是反过来？**

将期望展开为求和 $D_{\text{KL}}(p \,\|\, q) = \sum_y p(y)\log\frac{p(y)}{q(y)}$（其中 $p=\pi, q=\pi_{\text{ref}}$），会发现 KL 散度具有不对称性：

- **当 $p$ 大、$q$ 小时（重罚）**：如果新模型给某句话分配了较高概率，但原始模型认为这句话极不合理（$q \approx 0$），$\log\frac{p}{q}$ 会急剧增大，从而严格防止模型退化为乱码或胡言乱语。
- **当 $p$ 小、$q$ 大时（宽容）**：由于 $p \to 0$ 的速度比 $\log p$ 快，单项 $p\log\frac{p}{q} \to 0$。这意味着如果原始模型原本会生成多种风格的回答（礼貌的、啰嗦的、冷淡的），新模型可以放弃其中较差的风格、把概率集中到最好的那一种上（即 Mode-Seeking 特性）。同时因为所有回答的概率总和必须为 1，压低某类回答的概率必然流向其他回答，只要流向的仍是原始模型认可的合理回答，KL 惩罚就会保持温和；若流向离谱输出，则立刻触发第一条的重罚。

反过来，如果写成 $D_{\text{KL}}(\pi_{\text{ref}} \,\|\, \pi)$，只要原始模型原本给过较高概率的回答，新模型就不敢将其概率压低（否则 $\log\frac{q}{p} \to +\infty$），反而难以改掉原始模型的坏习惯。

这两项构成一个权衡（trade-off）：左边推着模型向人类偏好移动，右边拉着模型保住原本的能力分布。这也是 `train_dpo.py` 默认学习率极小（`4e-8`）的原因——对齐阶段只需要在原有分布上做微调，而不是推倒重来。

### 1.3 从 RLHF 到 DPO：如何省去 Reward Model？

上面目标函数中的奖励函数 $r(x, y)$ 并不是现成的。传统的两阶段做法是：先拿偏好对单独训练一个打分模型（Reward Model）来拟合 $r(x, y)$，再冻结它、用强化学习去优化策略模型 $\pi$，整个流程需要维护多个模型，链路较长。

DPO 的核心问题是：**既然 1.2 节的优化目标已经写清楚了，能不能直接解出最优策略 $\pi^*$ 和奖励 $r$ 的数学关系，从而跳过独立的 Reward Model，直接用偏好对优化 $\pi$？**

整个推导分 4 步：

#### Step 1：求出最优策略 $\pi^*$ 的闭式解

所谓“闭式解”，就是不靠迭代猜测，直接通过求极值把最优模型 $\pi^*$ 写成一个明确的等式：

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \cdot \exp\!\left(\frac{r(x, y)}{\beta}\right)
$$

这个式子的物理意义非常直观：在原始模型概率 $\pi_{\text{ref}}(y \mid x)$ 的基础上，如果某个回答的奖励 $r(x, y)$ 高，就乘一个大于 1 的系数把它放大；奖励低就乘一个小于 1 的系数把它缩小。

分母 $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{r(x, y)}{\beta}\right)$ 只是归一化常数，作用是让所有可能回答的概率加起来重新等于 1。这里有一个决定后续推导的关键性质：**$Z(x)$ 只依赖输入问题 $x$，与具体回答 $y$ 无关**。

#### Step 2：用策略概率反解隐式奖励 $r(x, y)$

对 Step 1 的等式两边取对数并移项，把 $r(x, y)$ 单独表示出来：

$$
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

这一步相当于做了一次“换元”：不再需要额外的打分模型来表示 $r(x, y)$，只需要看**新模型相比原始模型，有多愿意输出这句话**（即对数概率比 $\log \frac{\pi^*}{\pi_{\text{ref}}}$）。唯一麻烦的是尾巴上的 $\beta \log Z(x)$——因为所有可能的回答有无穷多个，$Z(x)$ 实际上算不出来。

#### Step 3：代入偏好比较模型，消去 $Z(x)$

偏好对数据给出的是“$y_w$ 优于 $y_l$”的相对比较。统计学里常用 **Bradley-Terry 模型**（本质就是逻辑回归的 sigmoid）把两个回答的分差转成胜率：

$$
P(y_w \succ y_l \mid x) = \sigma\!\big(r(x, y_w) - r(x, y_l)\big)
$$

比如好回答得分 $3$、差回答得分 $1$，分差为 $+2$，经过 $\sigma(2) \approx 0.88$，表示模型认为好回答有 88% 的概率胜过差回答；分差越大，胜率越接近 1。

现在把 Step 2 的 $r(x, y_w)$ 和 $r(x, y_l)$ 直接代入相减：

$$
\begin{aligned}
r(x, y_w) - r(x, y_l)
&= \left(\beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} + \beta \log Z(x)\right) - \left(\beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} + \beta \log Z(x)\right) \\
&= \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
\end{aligned}
$$

因为好回答 $y_w$ 和差回答 $y_l$ 回答的是**同一个问题 $x$**，它们的 $\beta \log Z(x)$ 完全相同，一减就正好抵消了。

#### Step 4：写出最终的 DPO Loss

为了最大化“好回答胜出”的概率，取负对数似然（交叉熵损失），并将理想的最优策略 $\pi^*$ 换成正在训练的模型 $\pi_\theta$，就得到 DPO Loss：

$$
\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]
$$

直观地看这个损失函数：
- 括号里算的是“好回答相对原始模型的涨幅”减去“差回答相对原始模型的涨幅”；
- 只要这个净优势越正，$\sigma(\cdot)$ 就越接近 1，loss 越接近 0，同时梯度自然变小，避免对已经区分得很清楚的样本过度更新；
- KL 约束并没有消失，而是通过 $\beta \log(\pi_\theta / \pi_{\text{ref}})$ 隐式留在了公式里。

---

### 1.4 从公式到代码：数据与训练实现

把上面的公式写成代码，只需要解决两个工程问题：
1. **数据怎么对齐**：公式里的 $\log \pi(y \mid x)$ 只统计 assistant 回复部分 $y$ 的概率，不能把 user 提问 $x$ 和末尾 padding 算进去（对应 `DPODataset`）。
2. **前向与 Loss 怎么算**：如何高效算出 `model` 和 `ref_model` 的序列对数概率并代入公式（对应 `train_dpo.py`）。

#### (1) 数据构造：`DPODataset`

源码位置：`dataset/lm_dataset.py` 中的 `DPODataset`，负责将每条 `(chosen, rejected)` 对话加工成 6 个张量（`x_chosen / y_chosen / mask_chosen` 与 `x_rejected / y_rejected / mask_rejected`）：

1. **Chat 模板与格式对齐**：用 `apply_chat_template` 拼接对话；随机决定一次 `remove_empty_think` 并同时应用到 `chosen` 和 `rejected`，保证两边 `<think>` 格式对称。
2. **分词与定长 Padding**：截断并补齐到 `max_length`。
3. **构造 `loss_mask`**：`generate_loss_mask()` 扫描整个 token 序列，只把 `<|im_start|>assistant\n` 到 `<|im_end|>\n` 之间的回复标为 `1`，prompt 和 padding 标为 `0`。
4. **自回归错位 1 位**：语言模型用第 $t$ 个位置的输入预测第 $t+1$ 个位置的 token，因此输入 `x`、目标 `y` 和 `mask` 需要错位对齐。用一个极简对话举例：

```text
原序列:   [<|im_start|>, user, 1+1?, <|im_end|>, <|im_start|>, assistant, 2, <|im_end|>]
原 mask:  [      0     ,  0  ,  0  ,     0     ,       0     ,     0    , 1,     1     ]
----------------------------------------------------------------------------------------
输入 x:   [<|im_start|>, user, 1+1?, <|im_end|>, <|im_start|>, assistant, 2]            (input_ids[:-1])
目标 y:   [    user    , 1+1?, <|im_end|>, <|im_start|>, assistant,  2  , <|im_end|>]   (input_ids[1:])
mask:     [      0     ,  0  ,     0     ,       0     ,     0    ,  1  ,     1     ]   (loss_mask[1:])
```

可以看到，错位之后 `mask == 1` 的位置正好对应目标 `y` 里的 `2` 和 `<|im_end|>`，不多不少就是模型要生成的回复。对应代码：

```python
x_chosen    = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
y_chosen    = torch.tensor(chosen_input_ids[1:],  dtype=torch.long)
mask_chosen = torch.tensor(chosen_loss_mask[1:],  dtype=torch.long)
```

#### (2) 训练主循环：`train_dpo.py`

1. **拼接为 `2B` 批量前向**：把 `chosen` 和 `rejected` 沿 batch 维拼成 `[2B, L]`，这样 `ref_model` 和 `model` 各只需跑 1 次前向，前一半是 `chosen`，后一半是 `rejected`：

```python
x = torch.cat([x_chosen, x_rejected], dim=0)
y = torch.cat([y_chosen, y_rejected], dim=0)
mask = torch.cat([mask_chosen, mask_rejected], dim=0)
```

2. **提取目标 Token 的对数概率**：模型输出的 `logits` 形状是 `[2B, L, vocab_size]`，先做 `log_softmax` 得到每个词的对数概率，再用 `torch.gather` 按 `labels` 索引取出真实出现的那个 token 的对数概率 $\log \pi(y_t \mid x_{\le t})$：

```python
def logits_to_log_probs(logits, labels):
    # logits: [2B, L, vocab_size], labels: [2B, L]
    log_probs = F.log_softmax(logits, dim=2)
    log_probs_per_token = torch.gather(
        log_probs, dim=2, index=labels.unsqueeze(2)
    ).squeeze(-1)  # [2B, L]
    return log_probs_per_token
```

3. **计算 DPO Loss**：因为整条回复的联合概率等于各 token 概率的乘积，取对数后就变成各 token 对数概率的**求和**（乘上 `mask` 只加 assistant 回复部分）：

```python
def dpo_loss(ref_log_probs, policy_log_probs, mask, beta):
    # 1. 只对 assistant 回复 token 求和，得到整条回复的 log P(y|x)
    ref_log_probs = (ref_log_probs * mask).sum(dim=1)
    policy_log_probs = (policy_log_probs * mask).sum(dim=1)

    # 2. 拆回 chosen（前一半）和 rejected（后一半）
    batch_size = ref_log_probs.shape[0]
    chosen_ref_log_probs = ref_log_probs[:batch_size // 2]
    reject_ref_log_probs = ref_log_probs[batch_size // 2:]
    chosen_policy_log_probs = policy_log_probs[:batch_size // 2]
    reject_policy_log_probs = policy_log_probs[batch_size // 2:]

    # 3. 与公式数学等价：(a - c) - (b - d) == (a - b) - (c - d)
    pi_logratios = chosen_policy_log_probs - reject_policy_log_probs
    ref_logratios = chosen_ref_log_probs - reject_ref_log_probs
    logits = pi_logratios - ref_logratios
    loss = -F.logsigmoid(beta * logits)
    return loss.mean()
```

代码里写的是 `(chosen_policy - reject_policy) - (chosen_ref - reject_ref)`，和推导公式里的 `(chosen_policy - chosen_ref) - (reject_policy - reject_ref)` 只是加减法交换律，数学上完全等价。

4. **首步 Loss 初值验证**：训练第 1 步开始前，`model` 和 `ref_model` 加载的是同一份 SFT 权重，所以两者的对数概率完全相等：

$$
\text{pi\_logratios} = \text{ref\_logratios} \implies \text{logits} = 0 \implies \mathcal{L}_{\text{DPO}} = -\log \sigma(0) = \ln 2 \approx 0.6931
$$

实测第 1 步打印出的 `dpo_loss` 恰好是 `0.6931`，随后逐步下降，可以用来验证前向、错位和 mask 逻辑是否正确。

---

## 二、PPO（Proximal Policy Optimization）

### 2.1 从离线到在线：把“写回答”翻译成 RL 语言

DPO 是**离线（Offline）**对齐：只看固定数据集里的偏好对，模型自己不生成回答。**在线（Online）RL** 则只提供问题 $x$（如 `rlaif.jsonl`），每一步都让模型现场生成回答 $y$（称为 **Rollout**），实时交给打分器评分，再用反馈更新自己。

把“大模型逐词生成回答”映射成强化学习（RL）的标准术语，后面所有公式用到的核心符号如下：

| RL 概念 | 符号 | 在 LLM 中的含义 |
|---|---|---|
| **状态（State）** | $s_t$ | 截至第 $t$ 步已出现的全部文本：$s_t = (x, y_{<t})$ |
| **动作（Action）** | $a_t$ | 模型在第 $t$ 步选出的下一个 token $y_t$ |
| **策略（Policy）** | $\pi_\theta(a_t \mid s_t)$ | 参数为 $\theta$ 的大模型，在当前上文 $s_t$ 下输出词表的概率分布 |
| **即时奖励（Reward）** | $r_t$ | 执行 $a_t$ 后**当场**拿到的分。LLM 里前 $T-1$ 步为 `0`，最后一步由打分器给出整条回答的总分 $R$ |
| **真实累计回报（Return）** | $G_t$ | 从第 $t$ 步到结尾实际落袋的总分：$G_t = \sum_{k=0}^{T-1-t}\gamma^k r_{t+k}$（$\gamma \in (0, 1]$ 为折扣因子；$\gamma = 1$ 时 $G_t = R$） |
| **状态价值（Value）** | $V_\phi(s_t)$ | 参数为 $\phi$ 的价值模型预测的**事前平均预期**：$V_\phi(s_t) = \mathbb{E}[G_t \mid s_t]$ |
| **目标回报（$\lambda$-Return）** | $\hat{G}_t$ | GAE 构造的 $G_t$ 的**平滑估计版**（$\hat{G}_t = A_t + V(s_t)$，用作 Critic 回归标签） |
| **优势（Advantage）** | $A_t$ | 这一步相对预期的超额表现：$A_t = \hat{G}_t - V(s_t)$（正数鼓励，负数抑制） |

> 两组最容易混淆的概念：
> - **$r_t$ vs $G_t$**：$r_t$ 是当场发的小分（前 $T-1$ 步全为 0，末尾发 $R$）；$G_t$ 是直到结束落袋的总分。$V_\phi(s_t)$ 预测的是 $G_t$ 的期望，而不是单步 $r_t$。
> - **$G_t$ vs $V_\phi(s_t)$**：好比抛硬币正面赢 100、反面 0——抛之前算出的平均预期 `50` 是 $V(s_t)$，真抛完落地拿到手的实际结果（`100` 或 `0`）是这一次的 $G_t$。

---

### 2.2 四模型分工与 Critic 的作用

PPO 同时维护 4 个模型：

| 模型 | 代码变量 | 是否更新 | 作用 |
|---|---|---|---|
| **Actor** | `actor_model` | **更新** | 策略模型 $\pi_\theta$，负责 Rollout 生成回答 |
| **Ref** | `ref_model` | 冻结 | 初始 SFT 模型 $\pi_{\text{ref}}$，施加 KL 惩罚防止跑偏 |
| **Reward Model（RM）** | `reward_model` | 冻结 | **终审阅卷老师**：只看最终成品，按固定标准打 1 个总分 $R$（可为神经网络 RM、规则打分或两者叠加） |
| **Critic** | `critic_model` | **更新** | **跟班估分老师**：在每个 token 位置实时估出“当前局面平均能拿几分”$V_\phi(s_t)$ |

**为什么有了 RM 还要多养一个 Critic？**
1. **提供难度及格线（Baseline）**：RM 只给绝对总分。简单题平均都能拿 `+1.5`，拿 `+0.5` 其实低于平均；难题平均 `-1.0`，拿 `-0.2` 其实是超常发挥。Critic 看得见题目 $x$，用 MSE 拟合历史得分后，自然学出每类题的“平均预期分 $V$”，相减后就能消除题目难度偏差。
2. **解决信用分配（Credit Assignment）**：RM 只在结尾给 1 个总分，而 Critic 输出的每个位置 $V(s_t)$ 就像下棋时的**实时胜率条**——把相邻两步的胜率一相减（$V_{t+1} - V_t$），就能看出中间哪个词是“妙手”、哪个词是“臭棋”。

> **为什么 Critic 与 Actor 结构几乎一致？** Critic 同样需要读懂完整的上文 $(x, y_{<t})$ 才能估准分；直接复用 SFT 主干权重、仅把词表输出头 `lm_head` 换成 `value_head: nn.Linear(hidden_size, 1)`，既无需从头学语言，又能与 Actor 在每个 token 位置天然对齐。

---

### 2.3 核心算法拆解

#### (1) GAE：把末尾总分拆到每个 token

GAE（Generalized Advantage Estimation）的输入输出非常清晰（`B` 为样本数，`R` 为回答长度）：

```text
【输入】[B, R] token_rewards（前 T-1 步为 0，末尾为 R） + [B, R] old_resp_values（Critic 估分 V）
   ↓  倒序递推（O(T) 一趟算完）
【输出】
  1. advantages [B, R] ：每个 token 的相对超额表现 A_t ──▶ 白化后喂给 Actor Loss
  2. returns    [B, R] ：每个 token 的目标回报 Ĝ_t     ──▶ 作为标签喂给 Critic Loss
```

具体分两步计算：

1. **单步时序差分误差（TD Error）**，即写完第 $t$ 个词后的新预期减去写之前的老预期（约定终止后 $V(s_T) = 0$）：

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

其中前 $T-1$ 步 $r_t = 0$，最后一步 $r_{T-1} = R$——**终审总分 $R$ 正是从最后一步的 $\delta_{T-1} = R - V(s_{T-1})$ 灌入整个链路的**。

2. **GAE 倒序递推**：

$$
A_t = \delta_t + \gamma \lambda A_{t+1}, \qquad A_T = 0
$$

把递推展开即按距离打折的加权和 $A_t = \delta_t + (\gamma\lambda)\delta_{t+1} + (\gamma\lambda)^2\delta_{t+2} + \cdots$。其中 $\lambda \in [0, 1]$（常取 `0.95`）是在两个极端之间做**偏差-方差权衡**的开关（设 $\gamma = 1$）：

- **$\lambda = 0$（只看当下 1 步）**：$A_t = \delta_t = V_{t+1} - V_t$，完全依赖 Critic 当下眼力，看不到末尾唯一真实的 $R$ 和长远伏笔（**偏差大**）。
- **$\lambda = 1$（不打折看到大结局）**：所有 $\delta$ 相加后中间的 $V$ 裂项相消（如 $\delta_0 + \delta_1 + \delta_2 = (V_1 - V_0) + (V_2 - V_1) + (R - V_2) = R - V_0$）。虽然 100% 基于真实结局，但后面其他词的随机失误也会全算在当前词头上（**方差大**）。
- **$\lambda \approx 0.95$（GAE 折中）**：既把大结局 $R$ 与长远影响传回来，又按距离逐层衰减，避免开头的词替结尾的手滑背全锅。

**目标回报 $\hat{G}_t$（Critic 的监督标签）**：将 $A_t = \hat{G}_t - V(s_t)$ 移项即得 $\hat{G}_t = A_t + V(s_t)$。以 3 个词（$\gamma = 1$）为例，展开并合并同类项：

$$
\begin{aligned}
\hat{G}_0
&= V_0 + (V_1 - V_0) + \lambda(V_2 - V_1) + \lambda^2(R - V_2) \\
&= (1 - \lambda)\, V_1 + \lambda(1 - \lambda)\, V_2 + \lambda^2\, R
\end{aligned}
$$

- 注意权重之和严格为 1：离结尾 $n$ 步时，大结局 $R$ 占 $\lambda^n$，后续 $n$ 步的 Critic 估值共同占 $1 - \lambda^n$。
- 若 $\lambda = 1$，所有位置的标签都直接复制为单次结局 $R$，噪声剧烈震荡导致 Critic 难训稳；取 $\lambda = 0.95$ 掺入平滑的后续 Critic 估值后，标签更平稳、收敛更快。
- 更新 Actor 前，还会对 batch 内有效 token 的 $A_t$ 做白化（减均值除以标准差）以稳定梯度。

---

#### (2) 多轮 Mini-batch 更新与 Actor Clip

大模型自回归 Rollout 很耗时，因此采用**外层大 Batch 采样、内层切小份多轮复用、用完即弃**的双层循环（大 Rollout Batch 既吃满推理并行又让优势白化更稳，小 Mini-batch 既省反向传播显存又能打乱做细腻更新）：

```text
外层循环（取一批新 prompt）:
  1. 用当前 Actor 采样 1 次 Rollout → RM 打分 → GAE 算 advantages 与 returns
  2. 内层复用（for ppo_epoch in range(ppo_update_iters)，不重新采样）:
       打乱数据 → 切为 mini_batch_size 小份 → 逐份更新 Actor & Critic
       （若新旧策略偏离超过 early_stop_kl，提前 break）
  3. 丢弃本批数据（无历史回放池），回到外层取新 prompt 重新采样
```

> PPO 宏观上仍属 **On-policy**（用完即弃、无回放池）；但内层第 2 轮起参数已变，样本变成略微过时的旧策略 $\pi_{\text{old}}$ 生成的，因此需要用重要性采样比值与裁剪来限制单步改幅。

定义新旧策略在每个 token 上的概率比值：

$$
\rho_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{old}}(y_t \mid x, y_{<t})} = \exp\!\Big(\log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_{\text{old}}(y_t \mid x, y_{<t})\Big)
$$

Actor 最小化的 **Clipped Surrogate Loss + KL 惩罚** 为：

$$
\mathcal{L}_{\text{policy}}(\theta) = \mathbb{E}_t \left[ \max\!\Big( -\rho_t(\theta) A_t,\; -\text{clip}\big(\rho_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon\big) A_t \Big) \right] + \beta_{\text{kl}} \, \widehat{D}_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right)
$$

其中：
- $\pi_\theta$ / $\pi_{\text{old}}$：当前更新中的策略 / Rollout 时的旧策略（第 1 步开始前 $\rho_t = 1$）。
- $\epsilon$：裁剪幅度（如 `0.2`，将 $\rho_t$ 限速在 `[0.8, 1.2]`）。
- $\beta_{\text{kl}}$：相对参考模型 $\pi_{\text{ref}}$ 的 KL 系数（`args.kl_coef`）；$\widehat{D}_{\text{KL}, t} = e^{d_t} - d_t - 1 \ge 0$ 为 Schulman 无偏近似，其中 $d_t = \log \pi_{\text{ref}}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$。

**`max` + `clip` 的直觉（以 $\epsilon = 0.2$ 为例）**：
- **往对的方向冲过头 → 断油截断梯度**：好词（$A_t > 0$）涨到 $\rho_t > 1.2$ 或差词（$A_t < 0$）跌破 $\rho_t < 0.8$ 时，`max` 会选中裁剪后的常数项（导数为 0），停止继续猛推。
- **往错的方向跑偏了 → 保留梯度往回拽**：若好词被误伤跌到 $\rho_t < 0.8$，`max` 会选中未裁剪项，放手让梯度赶紧把它拉回来。

---

#### (3) Critic Loss 与稳定性保护

Critic 用均方误差（MSE）拟合目标回报 $\hat{G}_t$，同样加值域裁剪防止单步估分剧烈抖动：

$$
\mathcal{L}_{\text{value}}(\phi) = \frac{1}{2} \, \mathbb{E}_t \left[ \max\!\Big( \big(V_\phi(s_t) - \hat{G}_t\big)^2,\; \big(\text{clip}\big(V_\phi(s_t),\, V_{\text{old}}(s_t) - \epsilon_v,\, V_{\text{old}}(s_t) + \epsilon_v\big) - \hat{G}_t\big)^2 \Big) \right]
$$

其中 $V_\phi(s_t)$ 为当前 Critic 预测，$V_{\text{old}}(s_t)$ 为 Rollout 时的旧预测，$\epsilon_v$ 为裁剪范围（`args.cliprange_value`）。总损失为 $\mathcal{L} = \mathcal{L}_{\text{policy}} + c_v \mathcal{L}_{\text{value}}$（$c_v$ 为 `args.vf_coef`）。

此外，内层循环还会监控两个指标：
- **`approx_kl`**：用 $\frac{1}{2}(\log \pi_\theta - \log \pi_{\text{old}})^2$ 近似新旧策略偏离度，超过 `early_stop_kl` 则触发 `stop_ppo = True` 提前结束本批复用。
- **`clipfrac`**：触发 $|\rho_t - 1| > \epsilon$ 裁剪的 token 比例，用于观察更新是否过于激进。

---

### 2.4 源码对照：`train_ppo.py`

#### (1) `CriticModel`（继承主干 + `value_head`）

```python
class CriticModel(MiniMindForCausalLM):
    def __init__(self, params):
        super().__init__(params)
        self.value_head = nn.Linear(params.hidden_size, 1)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        hidden_states = self.model.norm(outputs[0])
        return self.value_head(hidden_states).squeeze(-1)  # [B, seq_len]
```

#### (2) GAE 递推与优势白化（`with torch.no_grad():`）

```python
# 1. 把 RM 总分加到每个样本最后一个有效 token 上
token_rewards = torch.zeros_like(old_resp_logp)
last_idx = resp_lengths - 1
token_rewards[torch.arange(B, device=args.device)[valid_resp], last_idx[valid_resp]] += rewards[valid_resp]

# 2. GAE 倒序递推（终止状态及 EOS 后的 padding 价值均为 0）
gen_len = old_resp_values.size(1)
lastgaelam = torch.zeros(B, device=args.device)
advs_rev = []
for t in reversed(range(gen_len)):
    nv = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0
    delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]
    lastgaelam = delta + args.gamma * args.lam * lastgaelam
    advs_rev.append(lastgaelam)
advantages = torch.stack(advs_rev[::-1], dim=1)  # [B, R]
returns = advantages + old_resp_values           # [B, R]

# 3. 有效 token 范围内的优势白化
adv_mean = (advantages * resp_policy_mask).sum() / resp_policy_mask.sum().clamp(min=1)
adv_var = ((advantages - adv_mean) ** 2 * resp_policy_mask).sum() / resp_policy_mask.sum().clamp(min=1)
advantages = (advantages - adv_mean) * torch.rsqrt(adv_var + 1e-8) * resp_policy_mask
```

#### (3) 内层 Mini-batch 更新核心

```python
log_ratio = mb_resp_logp - old_resp_logp[inds]
approx_kl = (0.5 * (log_ratio ** 2) * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)
if approx_kl_val > args.early_stop_kl:
    stop_ppo = True

ratio = torch.exp(log_ratio)
kl_ref_penalty = (
    (torch.exp(ref_resp_logp[inds] - mb_resp_logp) - (ref_resp_logp[inds] - mb_resp_logp) - 1.0)
    * resp_policy_mask[inds]
).sum() / resp_policy_mask[inds].sum().clamp(min=1)

policy_loss = (
    (torch.max(
        -advantages[inds] * ratio,
        -advantages[inds] * torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon)
    ) * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)
    + args.kl_coef * kl_ref_penalty
)

value_loss = 0.5 * (
    torch.max(
        (mb_resp_values - returns[inds]) ** 2,
        (torch.clamp(mb_resp_values, old_resp_values[inds] - args.cliprange_value,
                     old_resp_values[inds] + args.cliprange_value) - returns[inds]) ** 2
    ) * resp_value_mask[inds]
).sum() / resp_value_mask[inds].sum().clamp(min=1)

loss = (policy_loss + args.vf_coef * value_loss + aux_loss) / args.accumulation_steps
```

---

## 三、GRPO / CISPO

### 3.1 从 PPO 到 GRPO：为什么可以去掉 Critic？

PPO 为了解决“缺少难度参照系”和“信用分配”两个问题，引入了一个与 Actor 同等规模的 Critic 模型。但维护 Critic 的代价很高：

- **显存开销大**：Critic 不仅需要一份完整的模型权重，还要额外存储梯度与 Adam 优化器状态，几乎让训练阶段的可训练参数显存翻倍。
- **本身难训准**：LLM 中只有末尾 1 个真实总分 $R$，Critic 仅凭稀疏的终点信号去拟合每个 token 位置的预期得分，训练初期估分偏差往往较大，容易反过来拖慢 Actor。

**GRPO（Group Relative Policy Optimization，群组相对策略优化）** 的思路很直接：既然 Critic 最核心的作用之一是提供**难度及格线（Baseline）**，那干脆删掉 Critic，换一种不需要训练额外模型的办法——**让策略模型对同一个问题 $x$ 一次性生成 $G$ 条回答 $\{y_1, y_2, \dots, y_G\}$，用这组回答的平均分作为基准线，在组内横向比较**。

举个直观例子：遇到一道很难的题，模型连续答了 4 份，RM 给的绝对总分都不高：`[-2.0, -1.5, -0.5, 0.0]`。

- 这组回答的平均分是 `-1.0`；
- 哪怕最高分只有 `0.0`，它在组内拔尖，相对优势为正（鼓励）；`-2.0` 在组内垫底，相对优势为负（抑制）。

这样不依赖 Critic，就自然消除了不同题目绝对难度带来的分值偏差。同时，训练链路从 4 个模型精简为 **3 个模型（`Policy + Ref + Reward Model`）**；如果任务本身可以用规则自动判分（如数学验算、代码单测），甚至可以省掉 Reward Model，只保留 2 个模型。

---

### 3.2 核心公式：组内相对优势与 GRPO / CISPO Loss

#### (1) 组内归一化优势（Group-Relative Advantage）

对同一个问题 $x$，先用旧策略 $\pi_{\text{old}}$ 采样 $G$ 条回答 $\{y_1, y_2, \dots, y_G\}$，由打分器给出各自的总分 $\{R_1, R_2, \dots, R_G\}$，再在组内做 Z-score 标准化：

$$
A_i = \frac{R_i - \text{mean}(R_1, \dots, R_G)}{\text{std}(R_1, \dots, R_G) + \epsilon_{\text{norm}}}
$$

其中：
- $G$：每个 prompt 采样的回答数量（`args.num_generations`，默认为 `6`）。
- $R_i$：第 $i$ 条回答 $y_i$ 拿到的总奖励分数。
- $\epsilon_{\text{norm}}$：防止组内所有分数完全相同时分母为 0 的极小常数（代码里取 `1e-4`）。
- $A_i$：第 $i$ 条回答的整句相对优势标量。

**与 PPO 的关键取舍**：没有 Critic 就没有逐 token 的价值估分与 GAE。GRPO 直接把整条回答的标量 $A_i$ **广播复制给该回答中的每一个有效 token**，即对第 $i$ 条回答的第 $t$ 个 token 都取 $A_{i,t} = A_i$。

- 整句得分高于组均值 → 句内所有 token 一起鼓励；
- 整句得分低于组均值 → 句内所有 token 一起抑制。

这相当于**牺牲了 PPO 的 token 级细粒度信用分配，换来了显存大幅下降、无需训练 Critic 与更简洁的训练流程**。

#### (2) KL 散度惩罚项

与 PPO 相同，GRPO 仍需保留冻结的参考模型 $\pi_{\text{ref}}$ 防止模型跑偏，并在每个 token 位置计算 Schulman 无偏近似 KL：

$$
d_{i,t} = \log \pi_{\text{ref}}(y_{i,t} \mid x, y_{i,<t}) - \log \pi_\theta(y_{i,t} \mid x, y_{i,<t}), \qquad
\widehat{D}_{\text{KL}}(i, t) = e^{d_{i,t}} - d_{i,t} - 1
$$

利用不等式 $e^u - u - 1 \ge 0$，该估计在每个 token 位置上**恒非负**，相比直接用 $\log \pi_\theta - \log \pi_{\text{ref}}$ 方差更小、数值更稳。

#### (3) 两种策略损失：GRPO 与 CISPO

记第 $i$ 条回答第 $t$ 个 token 上新旧策略的概率比值为：

$$
\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\text{old}}(y_{i,t} \mid x, y_{i,<t})} = \exp\!\Big(\log \pi_\theta(y_{i,t} \mid x, y_{i,<t}) - \log \pi_{\text{old}}(y_{i,t} \mid x, y_{i,<t})\Big)
$$

`train_grpo.py` 通过 `--loss_type` 支持两种损失函数：

1. **标准 GRPO Loss（`--loss_type grpo`）**：沿用 PPO 的双侧裁剪，对每条回答先按自身有效长度 $|y_i|$ 求平均，再对组内 $G$ 条回答求平均：

$$
\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\Big[\min\!\big(\rho_{i,t}(\theta) A_i,\; \text{clip}\big(\rho_{i,t}(\theta),\, 1-\epsilon,\, 1+\epsilon\big) A_i\big) - \beta \, \widehat{D}_{\text{KL}}(i, t)\Big]
$$

2. **CISPO Loss（`--loss_type cispo`，代码默认）**：

$$
\mathcal{L}_{\text{CISPO}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\Big[\text{sg}\!\big(\min(\rho_{i,t}(\theta),\, \epsilon_{\text{high}})\big) \cdot A_i \log \pi_\theta(y_{i,t} \mid x, y_{i,<t}) - \beta \, \widehat{D}_{\text{KL}}(i, t)\Big]
$$

其中：
- $|y_i|$：第 $i$ 条回答的有效 token 长度（截断到首个 EOS 为止）。
- $\epsilon$：GRPO 双侧裁剪幅度（`args.epsilon`，默认 `0.2`）。
- $\epsilon_{\text{high}}$：CISPO 重要性权重的上界（`args.epsilon_high`，默认 `5.0`）。
- $\beta$：KL 惩罚系数（`args.beta`，默认 `0.1`）。
- $\text{sg}(\cdot)$：停止梯度算子（对应代码中的 `.detach()`），只把截断后的比值当成纯权重系数，不对其求导。

**为什么引入 CISPO？** 标准 PPO / GRPO 的双侧裁剪有一个副作用：一旦某个 token 的 $\rho_{i,t}$ 超出 $[1-\epsilon, 1+\epsilon]$ 区间并被 `min` 选中，该位置的梯度会直接归零（彻底停止学习）。CISPO 改为只对 $\rho_{i,t}$ 做上界截断并 `.detach()`，然后乘在策略梯度项 $A_i \log \pi_\theta$ 上——这样既限制了重要性采样权重爆炸，又不会把关键 token 的梯度直接掐死。

---

### 3.3 源码对照：`train_grpo.py`

#### (1) 组合奖励：`calculate_rewards`

`train_grpo.py` 的总分 $R_i$ 由**规则奖励 + 神经网络 Reward Model 打分**叠加而成：
- **长度奖励**：总长度在 `[20, 800]` 字符内 `+0.5`，否则 `-0.5`；
- **思考格式奖励**：若包含 `</think>`，思考段落长度在 `[20, 300]` 内 `+1.0`，且恰好只出现 1 次 `</think>` 再 `+0.25`；
- **重复惩罚**：减去 `rep_penalty(answer)`，抑制模型复读；
- **RM 打分**：将 `messages` 与剥离思考过程后的 `answer` 喂给 `reward_model.get_score()` 并累加到总分。

#### (2) 组内归一化与 EOS 截断 Mask

```python
# 1. 同 prompt 的 G 条回答分为一组，做组内 Z-score 标准化
grouped_rewards = rewards.view(-1, args.num_generations)  # [B, G]
mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)  # [B*G]
std_r = grouped_rewards.std(dim=1, unbiased=False).repeat_interleave(args.num_generations)  # [B*G]
advantages = (rewards - mean_r) / (std_r + 1e-4)  # [B*G]

# 2. 找到每条回答首个 eos_token_id 的位置，之后的所有 token 全部 mask 掉
completion_pad_mask = rollout_result.completion_mask.to(args.device).bool()
is_eos = (completion_ids == tokenizer.eos_token_id) & completion_pad_mask  # [B*G, R]
eos_idx = torch.full((is_eos.size(0),), is_eos.size(1) - 1, dtype=torch.long, device=args.device)
eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
completion_mask = (
    (torch.arange(is_eos.size(1), device=args.device).expand(is_eos.size(0), -1) <= eos_idx.unsqueeze(1))
    & completion_pad_mask
).int()
```

这里专门做了一次 **EOS 截断**：如果某条回答提前输出了 `eos_token_id`，后续用于对齐 batch 长度的 padding（或偶发残留 token）都不会计入 loss 和 KL 统计。

#### (3) KL 惩罚与 GRPO / CISPO Loss

```python
kl_div = ref_per_token_logps - per_token_logps
per_token_kl = torch.exp(kl_div) - kl_div - 1          # [B*G, R]，恒 >= 0
ratio = torch.exp(per_token_logps - old_per_token_logps)

if args.loss_type == "cispo":
    clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()
    per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - args.beta * per_token_kl)
else:
    clipped_ratio = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)
    per_token_loss1 = ratio * advantages.unsqueeze(1)
    per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
    per_token_loss = -(torch.min(per_token_loss1, per_token_loss2) - args.beta * per_token_kl)

# 先对每条回答按自身有效 token 数求平均，再对 batch 求均值，避免长回答主导梯度
policy_loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp(min=1)).mean()
loss = (policy_loss + aux_loss) / args.accumulation_steps
```

注意倒数第二行的归约顺序：先沿 `dim=1` 除以每条回答自己的长度 `completion_mask.sum(dim=1)`，再 `.mean()`。这样无论某条回答写了 30 个词还是 300 个词，对总梯度的权重都是平等的。

---

### 3.4 小结：DPO vs PPO vs GRPO

| 维度 | DPO | PPO | GRPO |
|---|---|---|---|
| **数据形态** | 离线固定偏好对 `(x, y_w, y_l)` | 仅需 prompt，在线 Rollout | 仅需 prompt，同题在线 Rollout $G$ 条 |
| **模型数量** | 2 个（Policy + Ref） | 4 个（Actor + Critic + Ref + RM） | 3 个（Policy + Ref + RM，规则判分时可缩至 2 个） |
| **优势信号粒度** | 整句隐式奖励差 | Token 级（Critic + GAE） | 整句级（组内标准化后广播到所有 token） |
| **显存与工程复杂度** | 最低，接近 SFT | 最高（多维护 1 个可训练 Critic） | 居中（省去 Critic，增加采样倍增开销） |
| **核心优势** | 无需在线采样与打分器，训练稳 | 细粒度信用分配，通用性强 | 省显存、免训 Critic，天然适配规则可验证任务 |
| **主要局限** | 离线分布偏移，无法探索新回答 | 显存重、Critic 难调、超参多 | 同组回答全对或全错时方差为 0，无学习信号 |

---

## 附：本地调试环境备忘（Apple Silicon MPS）

- **设备**：Apple M4 Pro（24 GB），调试 63.91M 模型（`hidden_size=768, num_hidden_layers=8`），4~8 步耗时约 15~25 秒。
- **MPS 参数**：需显式传 `--device mps`；`train_dpo.py` 保持 `--dtype bfloat16`（避免触发 `torch.cuda.amp.GradScaler`）；macOS 下设为 `--num_workers 0` 以减少进程开销并支持在 `Dataset.__getitem__` 内断点调试。
- **Reward Model**：`internlm2-1_8b-reward`（约 3.6 GB）可从 ModelScope（`Shanghai_AI_Laboratory/internlm2-1_8b-reward`）国内直连下载。
