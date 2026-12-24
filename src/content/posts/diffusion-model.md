---
title: 'Diffusion Model'
pubDate: 2024-10-02
description: 'DDPM 扩散模型前向加噪与反向去噪过程的数学推导笔记。'
---

> 扩散现象是指物质粒子从高浓度区域向低浓度区域移动的过程，如往水中滴入墨水。DDPM受到启发，将前向加噪也看成是扩散过程，逐步将有意义的原图像完全变成无意义的噪声。

## 前向加噪

![](/blog/images/DDPM/forward.png)

对于一张图片X，通过随机采样生成符合标准正态分布的高斯噪声ε，ε具有与X相同的形状大小，然后对它们做加权平均，得到混合后的下一步图像，需要满足它们权重平方和为1，可写为：
$$
\sqrt{\beta} \times \epsilon+\sqrt{1-\beta} \times x
$$

于是乎，
$$
\begin{aligned}& x_1=\sqrt{\beta_1} \times \epsilon_1+\sqrt{1-\beta_1} \times x_0 \\& x_2=\sqrt{\beta_2} \times \epsilon_2+\sqrt{1-\beta_2} \times x_1 \\& x_3=\sqrt{\beta_3} \times \epsilon_3+\sqrt{1-\beta_3} \times x_2\end{aligned}
$$

Generally,
$$
\begin{gathered}x_t=\sqrt{\beta_t} \times \epsilon_t+\sqrt{1-\beta_t} \times x_{t-1} \\\epsilon_t \sim N(0,I) \\0<\beta_1<\beta_2<\beta_3<\beta_{t-1}<\beta_t<1\end{gathered}
$$

可以看到，$\beta$是越来越大，也就是说噪音加的越来越多，到最后接近1（对应于物理现象，扩散速度越来越快）
为了简化后续推导，我们令$\alpha_t=1-\beta_t$, 所以就有：
$$
x_t=\sqrt{1-\alpha_t} \times \epsilon_t+\sqrt{\alpha_t} \times x_{t-1}
$$

现在，我们想能不能有公式可以直接一步到位，从$x_0$到$x_t$，不难想象通过逐步替换$x_{t-1}$为$x_{t-2}$...

于是，$x_t=\sqrt{a_t\left(1-a_{t-1}\right)} \epsilon_{t-1}+\sqrt{1-a_t} \times \epsilon_t+\sqrt{a_t a_{t-1}} \times x_{t-2}$

对于前两项正态分布的和，我们有$N\left(0, \alpha_t-\alpha_t \alpha_{t-1}\right)+N\left(0,1-\alpha_t\right)=N\left(0,1-\alpha_t \alpha_{t-1}\right)$.

从而我们可以改写$x_t$，得到：
$$
x_t=\sqrt{1-\alpha_t \alpha_{t-1}} \times \epsilon+\sqrt{\alpha_t \alpha_{t-1}} \times x_{t-2}
$$

这里的$\epsilon$仍然满足标准正态分布
类似的，我们就能得到，

$$
x_t=\sqrt{1-\alpha_t \alpha_{t-1} \alpha_{t-2}} \times \epsilon+\sqrt{\alpha_t \alpha_{t-1} \alpha_{t-2}} \times x_{t-3}
$$

数学归纳法，可以得到：

$$
\begin{aligned}& x_t=\sqrt{1-a_t a_{t-1} a_{t-2} \ldots a_{t-(k-2)} a_{t-(k-1)}} \epsilon+ \sqrt{a_t a_{t-1} a_{t-2} \ldots a_{t-(k-2)} a_{t-(k-1)}} x_{t-k} \\&\end{aligned}
$$

我们的目标是得到x0到xt的表达，将k换为t，可以得到：
$$
x_t=\sqrt{1-a_t a_{t-1} a_{t-2} a_{t-3} \ldots a_2 a_1} \times \epsilon+\sqrt{a_t a_{t-1} a_{t-2} a_{t-3} \ldots a_2 a_1} \times x_0
$$

我们记$\bar{\alpha}_t=a_t a_{t-1} a_{t-2} a_{t-3} \ldots a_2 a_1$，从而就有：

$$
x_t=\sqrt{1-\bar{\alpha}_t} \times \epsilon+\sqrt{\bar{\alpha}_t} \times x_0
$$

## 反向过程

我们的目标是从最后的$x_T$（标准正态分布）恢复为$x_0$，我们先想想怎么从$x_t$恢复为$x_{t-1}$.

利用贝叶斯公式：

$$
P(A \mid B)=\frac{P(B \mid A) P(A)}{P(B)}
$$

我们可以有

$$
P(x_{t-1} \mid x_t)=\frac{P(x_t \mid x_{t-1}) P(x_{t-1})}{P(x_t)}
$$

注意到，$P(x_{t-1})$和$P(x_{t})$表示的是从x0分别到$x_{t-1}$和$x_{t}$的概率，因此我们可以重写上述式子：

$$
P\left(x_{t-1} \mid x_t, x_0\right)=\frac{P\left(x_t \mid x_{t-1}, x_0\right) P\left(x_{t-1} \mid x_0\right)}{P\left(x_t \mid x_0\right)}
$$

我们先计算$P\left(x_t \mid x_{t-1}, x_0\right)$，由于我们先前已经有：$x_t=\sqrt{1-\alpha_t} \times \epsilon_t+\sqrt{\alpha_t} \times x_{t-1}$，计算$x_t$分布时，$x_{t-1}$是已知的，是一个常数；又因为$\epsilon_t$满足标准正态分布，所以$x_t$分布的均值为: $\sqrt{\alpha_t}x_{t-1}$，方差为$1-\alpha_t$，即$N\left(\sqrt{\alpha_t} x_{t-1}, 1-\alpha_t\right)$.

类似的，我们要计算:

- $P\left(x_t \mid x_0\right)$，就有$N\left(\sqrt{\bar{\alpha}_t} x_0, 1-\bar{\alpha}_t\right)$
- $P\left(x_{t-1} \mid x_0\right)$，就有$N\left(\sqrt{\bar{\alpha}_{t-1}} x_0, 1-\bar{\alpha}_{t-1}\right)$

将分布转化为高斯函数，经化简，可以得到：

$$
P\left(x_{t-1} \mid x_t, x_0\right) \sim N\left(\frac{\sqrt{a_t}\left(1-\bar{a}_{t-1}\right)}{1-\bar{a}_t} x_t+\frac{\sqrt{\bar{a}_{t-1}}\left(1-a_t\right)}{1-\bar{a}_t} x_0,\left(\frac{\sqrt{1-a_t} \sqrt{1-\bar{a}_{t-1}}}{\sqrt{1-\bar{a}_t}}\right)^2\right)
$$

我们是要从$x_T$逐步得到$x_0$，但此时$x_0$竟然出现在式子中，这不是死循环了？别急，我们有：

$$
x_t=\sqrt{1-\bar{\alpha}_t} \times \epsilon+\sqrt{\bar{\alpha}_t} \times x_0
$$

稍加变换，可以得到：

$$
x_0=\frac{x_t-\sqrt{1-\bar{a}_t} \times \epsilon}{\sqrt{\bar{a}_t}}
$$

代入回去，可以得到：

$$
P\left(x_{t-1} \mid x_t, x_0\right) \sim N\left(\frac{\sqrt{a_t}\left(1-\bar{a}_{t-1}\right)}{1-\bar{a}_t} x_t+\frac{\sqrt{\bar{a}_{t-1}}\left(1-a_t\right)}{1-\bar{a}_t} \times \frac{x_t-\sqrt{1-\bar{a}_t} \times \epsilon}{\sqrt{\bar{a}_t}},\left(\sqrt{\frac{\beta_t\left(1-\bar{a}_{t-1}\right)}{1-\bar{a}_t}}\right)^2\right)
$$

好的，现在我们还差最后的 $\epsilon$ 尚未确定。于是乎，利用神经网络 $\epsilon_\theta(x_t, t)$ 预测出当前步的噪声，化简均值后即可按上述高斯分布采样得到 $x_{t-1}$：

$$
x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(x_t,t)\right)+\sigma_t z, \quad z \sim \mathcal{N}(0, I)
$$

如此流程循环往复，从 $t=T$ 一步步迭代到 $t=1$，最终便能得到生成图像 $x_0$。

我们在本节最开始说，从 $x_T$（标准正态分布）恢复为 $x_0$，那为什么 $x_T$ 满足标准正态分布呢？

回顾前向过程的闭式解 $x_T = \sqrt{\bar{\alpha}_T}\,x_0 + \sqrt{1-\bar{\alpha}_T}\,\epsilon$，当时间步 $T$ 足够大时，由于每一步 $\alpha_t < 1$，连乘得到的 $\bar{\alpha}_T = \prod_{i=1}^T \alpha_i \to 0$，从而 $x_T \approx \epsilon \sim \mathcal{N}(0, I)$，也就是说最终的 $x_T$ 近似服从标准正态分布。

上面提到，有神经网络来预测出噪音($\epsilon$)，这篇博客讲的很不错，注释清晰：https://juejin.cn/post/7258069406961352764