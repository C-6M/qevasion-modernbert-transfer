# 对话问答回避检测、标签层级一致性建模与跨场景迁移分析

本项目为深圳大学《自然语言处理》课程实验与期末大作业的完整可复现代码与实验结果仓库，基于 **QEvasion**（EMNLP 2024 Findings）与 **EZ-STANCE**（ACL 2024）数据集，系统复现并对比了传统词袋基线（含参数权重可解释性）、冻结预训练句向量交互基线，以及 **ACL 2025 主会模型 ModernBERT-base** 的原生 1,536 长上下文微调与粗细粒度标签层级多任务一致性改进方法。

## 项目目录结构

```text
nlp_evasion_project/
├── configs/
│   ├── qevasion.json                # QEvasion 统一字段适配器与 3/9 类标签映射配置
│   └── ezstance.json                # EZ-STANCE Subtask A 迁移数据配置
├── src/
│   ├── utils.py                     # 随机种子、Macro-F1/混淆矩阵指标与预测落盘工具
│   ├── adapter.py                   # 配置驱动统一字段适配器 + 严格标签校验守卫 + 防泄漏组切分
│   ├── eda.py                       # 探索性数据分析、ModernBERT 截断覆盖率统计与图 1/图 2 绘制
│   ├── train_tfidf.py               # 多数类、仅长度捷径、TF-IDF+LR 全套消融与参数权重提取
│   ├── train_bge.py                 # 冻结 BGE-small-en-v1.5 联合编码 vs 双编码交互基线
│   ├── train_modernbert.py          # ModernBERT-base (256 / 1536 / Hier-MTL 对称 KL 一致性)
│   ├── train_transfer.py            # EZ-STANCE 跨场景零样本直迁、冻结探针与目标域微调
│   ├── analyze_and_plot.py          # 混淆矩阵、分桶/泄漏审计与 Input×Gradient 误判归因分析
│   ├── plot_architectures.py        # ModernBERT 与层次多任务框架结构图绘制
│   ├── plot_formulas.py             # 数学公式高清图绘制
│   ├── render_log.py                # 真实终端运行日志渲染工具
├── gan_cubic/
│   ├── train_gan_cubic.py           # 随堂测试 5：纯对抗 WGAN-GP 学习三元三次函数参数
│   └── gan_results.json             # 真实收敛记录
├── outputs/                         # 所有 JSON 指标、metrics_summary.csv 与样本级 predictions_*.csv
├── figures/                         # 全部实验统计图、混淆矩阵、权重图与架构图
└── requirements.txt                 # Python 依赖清单
```

## 快速复现步骤

### 1. 环境准备
```bash
python -m venv .venv
# Windows PowerShell 激活
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> 推荐在支持 CUDA（BF16）的 NVIDIA GPU 环境下运行（本实验实测环境：Windows 11, Python 3.12.14, PyTorch 2.11.0+cu128, RTX 5060 Laptop GPU 8GB）。

### 2. 数据准备与探索性分析
```bash
python -m src.adapter
python -m src.eda
```
> 注：QEvasion 通过 HuggingFace `ailsntua/QEvasion` 自动加载；EZ-STANCE 官方数据按 `https://github.com/chenyez/EZ-STANCE` 解压至 `data/ezstance_official/`。

### 3. 全流程模型训练与跨场景迁移
```bash
# 1) 多数类、长度捷径与 TF-IDF + LR 消融及参数权重解析
python -m src.train_tfidf

# 2) 冻结预训练句向量 BGE-small-en-v1.5 联合编码与双编码交互基线
python -m src.train_bge

# 3) ModernBERT-base 受控长上下文（256 vs 1536）与粗细粒度标签层级多任务一致性模型
python -m src.train_modernbert --variants short256 long1536 hier_mtl

# 4) EZ-STANCE 跨场景零样本直迁、冻结源表征探针与目标域微调
python -m src.train_transfer

# 5) 混淆矩阵、长度分桶/同源泄漏审计与双模型误判归因
python -m src.analyze_and_plot
```

### 4. 随堂测试 5（WGAN-GP 三次函数参数学习）
```bash
python gan_cubic/train_gan_cubic.py
```

### 5. 重新生成框架结构图与公式图
```bash
python src/plot_architectures.py
python src/plot_formulas.py
```

## 参考文献
- Thomas et al. (2024). *"I Never Said That": A dataset, taxonomy and baselines on response clarity classification*. Findings of EMNLP 2024, pp. 5204–5233.
- Warner et al. (2025). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference*. ACL 2025 (Long Papers), pp. 2526–2547.
- Zhao & Caragea (2024). *EZ-STANCE: A Large Dataset for English Zero-Shot Stance Detection*. ACL 2024 (Long Papers), pp. 15697–15714.
