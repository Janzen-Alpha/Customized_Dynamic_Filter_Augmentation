> **Language:** [English](README.md) · 中文

# CDFA 与 CFA —— 代码与数据集

本仓库收录两篇时间序列数据增强论文的代码、实验结果与共用数据集。每篇论文有独立的代码文件夹，输入数据统一来自仓库根目录的 `Datasets/`。

## 本仓库包含的论文

### 1. CDFA —— 幅度受控的增量重分配

- **论文题目：** *"Magnitude-Controlled Increment Redistribution for Time-Series by Adapting Advanced Filtering Techniques"*
- **代码与结果：** [`paper 'Magnitude... CDFA' codes/`](<paper 'Magnitude... CDFA' codes/README_CN.md>)

CDFA 按数据相关的权重分布，重新分配一个训练窗口自身的一阶差分，扰动强度由单个全局幅度控制：

```
d' = d + 1/2 * alpha * Delta(phi .* d)
```

扰动作用在增量上而不是水平值上，因此窗口的水平以及它与后继值之间的对齐关系保持不变，训练样本库的大小也不变。实验覆盖八个单变量 Darts 序列、2012–2025 年间固定的 20 只标普 500 成分股（280 个「股票-年份」单元）以及公开长周期预测面板，使用距离加权 kNN 与 NumPy 编写的 LSTM，并与已发表的增强方法做对照。

### 2. CFA —— 卷积子序列生成

- **论文题目（在投）：** *"Novel Convolutional Subsequence Generations By Adapting Pattern-Based Time-Series Augmentations"*
- **代码与结果：** [`paper 'CFA' codes/`](<paper 'CFA' codes/README.md>)

配套该论文（基于模式的时间序列卷积子序列生成用于预测）的代码与结果文件。

## 仓库结构

```
.
|-- README.md, README_CN.md
|-- Datasets/                          共用输入数据集（只读）
|   |-- Darts/                         八条单变量序列
|   |-- Stocks/                        标普 500 复权收盘价面板（2010–2025）
|   `-- ETTs/                          公开面板与金融序列
|-- paper 'Magnitude... CDFA' codes/    CDFA 论文：代码、结果、说明文档
|   |-- main.py                        三组数据集的入口
|   |-- compare_augmentations.py       与已发表增强方法的对比
|   |-- core/                          核心实现模块
|   `-- outputs/                       表格、逐单元结果、运行日志
`-- paper 'CFA' codes/                  CFA 论文：代码与结果
    |-- main.py                        入口脚本
    `-- outputs/                       结果表格与日志
```

其他文件夹（`Implementation_Test_Version/`、`TEMP_codes/`）存放辅助或开发阶段的脚本，复现上述结果不需要用到。

## 数据

`Datasets/` 为代码共用，运行时只读取不写入。数据路径按仓库相对结构解析，移动或克隆项目时请保持上述目录层级。CFA 脚本按文件名查找 CSV，具体查找路径见其文件夹内 README。

## 运行环境

Python 3.13 或更高版本，需要 NumPy、pandas、SciPy 和 scikit-learn。可用时使用 openpyxl 写出 CDFA 的 Darts 结果 xlsx 表。不需要预训练权重、API 密钥或外部服务。

## 许可证

见 [LICENSE](LICENSE)。
