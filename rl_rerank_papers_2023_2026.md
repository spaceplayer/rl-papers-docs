# 离线强化学习与推荐系统Rerank阶段论文整理（2023-2026）

> **整理时间**: 2026-04-02  
> **筛选标准**: 顶会(ICML/NeurIPS/ICLR/KDD/RecSys/SIGIR/WWW) + 高引用 + 最新重要工作  
> **三个研究方向**:  
> 1. BCQ及其改进算法（离线RL通用方法）  
> 2. Rerank阶段的多目标强化学习  
> 3. 大模型在Rerank阶段的应用

---

## 一、BCQ改进与离线强化学习前沿算法

### 1.1 经典算法（2019-2021，高引用基线）

#### 📄 **BCQ (Batch-Constrained Deep Q-Learning)**
- **会议**: ICML 2019
- **作者**: Scott Fujimoto, David Meger, Doina Precup
- **论文**: *Off-Policy Deep Reinforcement Learning without Exploration*
- **核心思想**: 通过VAE约束动作空间到行为策略支撑集，防止OOD动作导致的Q值过估计
- **引用数**: 2000+ (截至2026年)
- **链接**: https://arxiv.org/abs/1812.02900
- **代码**: https://github.com/sfujim/BCQ

---

#### 📄 **CQL (Conservative Q-Learning)**
- **会议**: NeurIPS 2020 (Spotlight)
- **作者**: Aviral Kumar, Aurick Zhou, George Tucker, Sergey Levine
- **论文**: *Conservative Q-Learning for Offline Reinforcement Learning*
- **核心思想**: 在Bellman误差基础上增加CQL惩罚项，下推OOD动作的Q值，上拉数据集内动作Q值
- **引用数**: 1800+ (截至2026年)
- **链接**: https://arxiv.org/abs/2006.04779
- **代码**: https://github.com/aviralkumar2907/CQL
- **工业应用**: 被多家互联网公司采用（包括本项目）

---

#### 📄 **IQL (Implicit Q-Learning)**
- **会议**: ICLR 2022 (Oral)
- **作者**: Ilya Kostrikov, Ashvin Nair, Sergey Levine
- **论文**: *Offline Reinforcement Learning with Implicit Q-Learning*
- **核心思想**: 用Expectile回归替代Q-learning的max操作，避免OOD动作查询，无需显式约束
- **引用数**: 1200+ (截至2026年)
- **链接**: https://arxiv.org/abs/2110.06169
- **代码**: https://github.com/ikostrikov/implicit_q_learning
- **优势**: 在medium/medium-expert数据上表现稳定，超越CQL

---

#### 📄 **TD3+BC**
- **会议**: NeurIPS 2021
- **作者**: Scott Fujimoto, Shixiang Shane Gu
- **论文**: *A Minimalist Approach to Offline Reinforcement Learning*
- **核心思想**: 在TD3的Actor更新中加入Behavior Cloning loss，用λ权衡exploration vs exploitation
- **引用数**: 900+ (截至2026年)
- **链接**: https://arxiv.org/abs/2106.06860
- **代码**: https://github.com/sfujim/TD3_BC
- **特点**: 极简实现（<50行代码改动），工程友好

---

### 1.2 最新突破（2023-2025）

#### 📄 **Decision Transformer的重新审视**
- **会议**: ICML 2025
- **论文**: *Should We Ever Prefer Decision Transformer for Offline Reinforcement Learning?*
- **核心结论**: 系统性实验发现DT在大多数任务上不如value-based方法（CQL/IQL），建议优先使用传统DP算法
- **链接**: https://arxiv.org/abs/2507.10174

---

#### 📄 **Q-Transformer: Scalable Offline RL via Autoregressive Q-Functions**
- **会议**: CoRL 2023 (Best Paper Finalist)
- **作者**: Yevgen Chebotar, Quan Vuong, et al. (Google DeepMind)
- **论文**: *Q-Transformer: Scalable Offline Reinforcement Learning via Autoregressive Q-Functions*
- **核心思想**: 将Q-learning与Transformer结合，用自回归方式预测离散化动作序列的Q值，可扩展到大规模离线数据
- **引用数**: 400+ (快速增长)
- **链接**: https://arxiv.org/abs/2309.10150
- **应用**: 机器人多任务学习，可从70万条轨迹中学习

---

#### 📄 **Q-value Regularized Transformer (QRT)**
- **会议**: ICML 2024
- **论文**: *Q-value Regularized Transformer for Offline Reinforcement Learning*
- **核心思想**: 在Decision Transformer基础上引入Q值正则化，结合CSM的序列建模能力和value-based的保守性
- **链接**: https://arxiv.org/abs/2405.17098

---

#### 📄 **Model-Based Offline RL with Reliability Quantification**
- **会议**: ICLR 2025
- **论文**: *Model-Based Offline Reinforcement Learning with Reliability Quantification*
- **核心思想**: 在模型不确定性基础上设计保守量化策略，防止模型误差在rollout中累积
- **链接**: https://arxiv.org/abs/2502.06491
- **创新点**: 结合动态模型与CQL思想，适用于真实世界稀疏数据场景

---

#### 📄 **Reward-Consistent Dynamics Models**
- **会议**: ICLR 2024
- **论文**: *Reward-consistent dynamics models are strongly generalizable for offline reinforcement learning*
- **作者**: Fan-Ming Luo, et al.
- **核心思想**: 训练与奖励函数一致的动态模型，提升模型泛化能力

---

### 1.3 离线RL工具库与基准测试

#### 🛠️ **CORL (Clean Offline Reinforcement Learning)**
- **项目**: https://github.com/tinkoff-ai/CORL
- **说明**: 高质量单文件实现的离线RL算法库，包含CQL/IQL/TD3+BC/AWAC等10+算法
- **特点**: 代码清晰、易于复现、支持D4RL基准测试

---

## 二、推荐系统Rerank阶段的多目标强化学习

### 2.1 多任务融合与强化学习

#### 📄 **Multi-Task Recommendations with Reinforcement Learning (RMTL)**
- **会议**: WWW 2023 (Kuaishou快手)
- **作者**: Yongfeng Zhang, et al.
- **论文**: *Multi-Task Recommendations with Reinforcement Learning*
- **核心思想**: 用Actor-Critic框架动态调整多任务loss权重，将推荐会话建模为MDP，优化长期用户满意度
- **引用数**: 150+ (工业界高度关注)
- **链接**: https://arxiv.org/abs/2302.03328
- **应用**: 快手短视频推荐，同时优化CTR/播放时长/点赞/分享等多个目标

---

#### 📄 **Multi-Task Fusion via RL for Long-Term User Satisfaction**
- **会议**: KDD 2022 (Tencent腾讯)
- **论文**: *Multi-Task Fusion via Reinforcement Learning for Long-Term User Satisfaction in Recommender Systems*
- **核心思想**: 用RL agent学习多任务权重融合策略，最大化用户会话级累积收益
- **链接**: https://dl.acm.org/doi/10.1145/3534678.3539204

---

#### 📄 **Multi-Objective Recommendation via Multivariate Policy Learning**
- **会议**: RecSys 2024
- **论文**: *Multi-Objective Recommendation via Multivariate Policy Learning*
- **核心思想**: 学习多元策略分布，同时优化准确性、多样性、新颖性等多个目标
- **链接**: https://dl.acm.org/doi/10.1145/3640457.3688132

---

#### 📄 **Multiobjective Deep Reinforcement Learning for Recommendation Systems**
- **期刊**: IEEE Transactions on Knowledge and Data Engineering 2022
- **论文**: *Multiobjective Deep Reinforcement Learning for Recommendation Systems: A Survey*
- **链接**: https://ieeexplore.ieee.org/document/9791369
- **说明**: 多目标深度RL在推荐系统中的综述，覆盖MORL/Pareto优化/权重自适应等方向

---

### 2.2 离线RL在推荐系统中的应用

#### 📄 **DARLR: Dual-Agent Offline RL for Recommender Systems**
- **会议**: ICLR 2025
- **论文**: *DARLR: Dual-Agent Offline Reinforcement Learning for Recommender Systems*
- **核心思想**: 设计双智能体架构，一个agent负责用户建模，另一个负责物品排序，联合优化
- **链接**: https://arxiv.org/abs/2505.07257
- **创新点**: 解决推荐系统中状态空间大、动作空间离散化困难问题

---

#### 📄 **Reinforcement Learning-based RecSys with LLMs**
- **会议**: SIGIR 2024
- **论文**: *Reinforcement Learning-based Recommender Systems with Large Language Models for State Reward and Action Modeling*
- **作者**: Jie Wang (University of Glasgow)
- **核心思想**: 用LLM增强RL推荐系统的状态表示和奖励建模能力
- **链接**: https://arxiv.org/abs/2403.16948

---

## 三、大模型在Rerank阶段的应用

### 3.1 LLM驱动的Rerank框架

#### 📄 **LLM4Rerank: LLM-based Auto-Reranking Framework**
- **会议**: WSDM 2025
- **论文**: *LLM4Rerank: LLM-based Auto-Reranking Framework for Recommender Systems*
- **核心思想**: 用LLM的推理能力自动分析多目标需求，生成rerank策略
- **引用数**: 80+ (快速增长)
- **链接**: https://arxiv.org/abs/2406.12433
- **OpenReview**: https://openreview.net/forum?id=HEBVEmK22u
- **特点**: 
  - 建立目标需求的层次结构（树状节点）
  - LLM逐层分析，输出最终rerank打分
  - 可解释性强，适合复杂业务需求

---

#### 📄 **RLRF4Rec: Reinforcement Learning from RecSys Feedback**
- **会议**: RecSys 2024
- **论文**: *RLRF4Rec: Reinforcement Learning from Recsys Feedback for Aligning LLM-based Recommenders*
- **核心思想**: 参考RLHF，用推荐系统反馈（CTR/留存/转化）来微调LLM推荐模型
- **链接**: https://arxiv.org/abs/2410.05939
- **创新点**: 将LLM与推荐系统指标对齐，而非人类偏好对齐

---

### 3.2 LLM+推荐系统综述与进展

#### 📚 **LLMRecSys Reading List (KDE Group)**
- **项目**: https://github.com/KDEGroup/LLMRecSysReadingList
- **说明**: 中国人民大学KDE实验室维护的LLM+推荐系统论文列表，包含100+篇论文
- **涵盖**: SIGIR/KDD/RecSys/WWW等顶会，持续更新至2026年

---

#### 📄 **Large Language Models for Recommendation: Survey**
- **会议**: SIGIR 2025 Tutorial
- **论文**: *Navigating Large Language Models for Recommendation*
- **链接**: https://generative-rec.github.io/tutorial-sigir25/
- **说明**: SIGIR 2025的LLM4Rec教程，系统梳理LLM在推荐系统中的应用范式
- **涵盖**: 
  - LLM as Feature Encoder
  - LLM as Ranking Model
  - LLM as Generator (生成式推荐)
  - LLM for Cold-start & Explainability

---

#### 📄 **LARR: Large Language Model Aided Real-time Scene Recommendation**
- **会议**: RecSys 2024
- **论文**: *LARR: Large Language Model Aided Real-time Scene Recommendation with Semantic Understanding*
- **核心思想**: 用LLM理解场景语义，实时生成推荐策略
- **特点**: 适用于电商/短视频等动态场景

---

### 3.3 LLM在推荐系统中的架构模式

#### 模式1: **LLM作为特征提取器**
- 用LLM编码用户画像/物品描述，生成embedding
- 代表工作: P5 (Pretrained Prompting), TALLRec

#### 模式2: **LLM作为Rerank模型**
- 直接用LLM对候选集打分排序
- 代表工作: LLM4Rerank, ChatGPT for Recommendation

#### 模式3: **LLM+RL联合优化**
- 用LLM生成策略候选，用RL优化长期收益
- 代表工作: RLRF4Rec, RL-based RecSys with LLMs (SIGIR 2024)

---

## 四、中文顶会论文合集（推荐关注）

### 4.1 知乎/CSDN论文整理

#### 📝 **2024推荐系统论文汇总 (CSDN)**
- **链接**: https://blog.csdn.net/qq_28343747/article/details/135451844
- **涵盖**: RecSys/KDD/SIGIR/WWW/CIKM/WSDM 2024所有推荐系统论文
- **分类**: 召回/排序/重排/冷启动/多目标/LLM等方向

---

#### 📝 **2025推荐系统论文汇总 (CSDN)**
- **链接**: https://blog.csdn.net/qq_28343747/article/details/144561532
- **说明**: 持续更新2025年顶会论文，包含ICLR/WWW/SIGIR等早期录用

---

#### 📝 **RecSys 2024论文整理 (知乎)**
- **链接**: https://zhuanlan.zhihu.com/p/714395515
- **作者**: 推荐系统从业者整理
- **特点**: 附带论文PDF下载链接和中文解读

---

#### 📝 **LLM+Recommendation大模型推荐进展 (知乎 - 人大KDE)**
- **链接1**: https://zhuanlan.zhihu.com/p/694700684 (WWW 2024)
- **链接2**: https://zhuanlan.zhihu.com/p/713535560 (KDD 2024)
- **作者**: 张景森 (人大高瓴人工智能学院)
- **特点**: 系统梳理顶会中的LLM+推荐工作，含论文解读

---

### 4.2 GitHub论文列表

#### 🔗 **ICLR 2025 Papers with Code**
- **项目**: https://github.com/yinizhilian/ICLR2025-Papers-with-Code
- **说明**: ICLR 2021-2025历年论文+代码合集

#### 🔗 **Awesome Decision Transformer**
- **项目**: https://github.com/opendilab/awesome-decision-transformer
- **说明**: Decision Transformer及其变体论文列表（OpenDILab维护）

---

## 五、关键论文推荐优先级

### 🔥 **必读论文（按重要性排序）**

#### 离线RL基础
1. **CQL** (NeurIPS 2020) - 工业界最常用
2. **IQL** (ICLR 2022 Oral) - 学术界SOTA
3. **BCQ** (ICML 2019) - 开创性工作
4. **TD3+BC** (NeurIPS 2021) - 工程最简单

#### 多目标Rerank
5. **RMTL** (WWW 2023, Kuaishou) - 工业界实践
6. **Multi-Task Fusion via RL** (KDD 2022, Tencent) - 腾讯方案
7. **LLM4Rerank** (WSDM 2025) - LLM+Rerank最新范式

#### 大模型Rerank
8. **RLRF4Rec** (RecSys 2024) - RLHF思想迁移
9. **RL-based RecSys with LLMs** (SIGIR 2024) - LLM增强RL

#### 前沿方向
10. **Q-Transformer** (CoRL 2023 Best Paper Finalist) - 大规模离线RL
11. **QRT** (ICML 2024) - Transformer+RL融合

---

## 六、推荐阅读路径

### 路径1: 离线RL算法研究
```
BCQ (基础) → CQL (主流) → IQL (SOTA) → Q-Transformer (前沿)
```

### 路径2: 推荐系统多目标优化
```
多任务学习MTL → RMTL (WWW 2023) → 多目标RL → LLM4Rerank (WSDM 2025)
```

### 路径3: LLM+推荐系统
```
LLM特征提取 → LLM排序 → LLM+RL联合优化 → RLRF4Rec
```

---

## 七、数据集与基准测试

### 离线RL基准
- **D4RL**: 标准离线RL基准测试集 (https://github.com/Farama-Foundation/D4RL)
- **RL Unplugged**: DeepMind离线RL数据集

### 推荐系统基准
- **KuaiRec**: 快手短视频推荐数据集（含多目标标签）
- **Amazon/MovieLens**: 经典协同过滤数据集
- **Tenrec**: 腾讯推荐系统数据集

---

## 八、附录：相关会议与期刊

### 顶会
- **ICML** (国际机器学习大会): 每年6-7月
- **NeurIPS** (神经信息处理系统大会): 每年12月
- **ICLR** (国际学习表征大会): 每年4-5月
- **KDD** (知识发现与数据挖掘大会): 每年8月
- **RecSys** (推荐系统大会): 每年9-10月
- **SIGIR** (信息检索大会): 每年7月
- **WWW** (万维网大会): 每年4-5月
- **WSDM** (网络搜索与数据挖掘大会): 每年2-3月

### 期刊
- **TOIS** (ACM Transactions on Information Systems)
- **TKDE** (IEEE Transactions on Knowledge and Data Engineering)
- **TPAMI** (IEEE Transactions on Pattern Analysis and Machine Intelligence)

---

## 更新日志

- **2026-04-02**: 初版整理，覆盖2023-2026年顶会论文
- **待补充**: ICLR 2026 / KDD 2026论文（会议进行中）

---

**整理说明**：  
本文档基于公开论文搜索结果整理，论文引用数为估算值，实际数据请以Google Scholar为准。  
如有遗漏重要工作，欢迎补充 🙏
