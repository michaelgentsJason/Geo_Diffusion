# Geo_diffusion / KADM 接手说明

## 1. 项目目标

这个项目当前的核心目标不是继续沿用原来的 `64x64 + 6 通道瞬态 Darcy` 例子，而是：

1. 以 `steady seepage(1).pdf` 里的稳态边坡渗流算例为主任务。
2. 使用 `Generative_Subsurface_Flow_Modeling_With_Pretraine.pdf` 里的 KADM / diffusion model 思路。
3. 把“预训练扩散模型 + 采样阶段知识对齐 + 条件生成/反演”迁移到当前稳态渗流数据集上。

一句话概括：
本项目要做的是“用稳态渗流边坡数据，复现并改造 KADM 的扩散建模框架”。

## 2. 两篇关键文献分别提供什么

### 2.1 `Generative_Subsurface_Flow_Modeling_With_Pretraine.pdf`

这篇文献提供的方法论框架是：

1. 先训练一个无条件 diffusion model，学习“参数场 + 状态场”的联合分布。
2. 推理阶段不重新训练，通过 posterior / guidance / knowledge alignment 做条件采样。
3. 一个预训练模型支持多任务：
   - unconditional generation
   - forward prediction
   - uncertainty quantification
   - inverse modeling
4. knowledge alignment 是“训练外”的，在采样阶段通过观测损失和物理残差梯度修正采样轨迹。

对当前项目最重要的不是论文里的全部细节，而是这三个迁移原则：

1. 不做任务专用网络堆砌，优先做联合生成模型。
2. 条件约束尽量放在采样期，而不是为每个任务重训一套模型。
3. 物理一致性通过 knowledge alignment / residual guidance 注入。

### 2.2 `steady seepage(1).pdf`

这篇文献提供的是当前项目应该服务的算例和数据定义。当前能确认的关键设定是：

1. 研究对象是稳态降雨条件下的边坡渗流问题。
2. 横向距离 100 m，高程 40 m。
3. 有限元网格约 3190 个单元，3311 个节点。
4. 左右侧总水头边界分别为 20 m 和 10 m。
5. 底边是不透水边界。
6. 坡面是降雨通量边界，`q = 2e-7 m/s`。
7. 饱和渗透系数 `Ks` 是对数正态随机场，离散成 3175 个单元。

对当前代码而言，这篇文献给出的是“问题定义和数据来源”，不是生成模型方法。

## 3. 当前数据资产

关键原始数据在：

- `raw_input/Ksat.mat`
- `raw_input/PWP_FEM_node.mat`
- `raw_input/Coord.mat`
- `raw_input/FEM_coordinates.mat`

已经确认的数组维度如下：

1. `Ksat.mat['Ksat']`: `(3175, 2000)`
   - 3175 个参数单元
   - 2000 个样本
2. `PWP_FEM_node.mat['PWP_FEM_node']`: `(3311, 2000)`
   - 3311 个 FEM 节点压力水头
   - 2000 个样本
3. `Coord.mat['Coord']`: `(3175, 2)`
   - `Ks` 单元中心坐标
4. `FEM_coordinates.mat['FEM_coordinates']`: `(3311, 2)`
   - FEM 节点坐标

这说明当前原始数据本质上是：

- 输入随机场：`Ks`
- 输出状态场：稳态 `PWP / pressure head`

这是一个天然适合做“联合生成 + 条件采样”的数据集。

## 4. 当前预处理链路

稳态数据预处理脚本是：

- `preprocess_steady_seepage.py`

它当前做了这些事情：

1. 读取 `raw_input/` 下的 4 个 `.mat` 文件。
2. 用 `griddata` 把非规则坐标插值到规则网格 `(40, 100)`。
3. 分别得到 `ksat_2d` 和 `pwp_2d`。
4. 在有效区域上归一化到 `[-1, 1]`。
5. 按前 80% / 后 20% 划分训练和测试。
6. 保存为：
   - `processed/steady_seepage_data.npz`

当前 `npz` 中的关键字段包括：

- `ksat_2d_train`, `ksat_2d_test`
- `pwp_2d_train`, `pwp_2d_test`
- `ksat_norm_train`, `ksat_norm_test`
- `pwp_norm_train`, `pwp_norm_test`
- `valid_mask`
- `ksat_min`, `ksat_max`
- `pwp_min`, `pwp_max`
- `grid_x`, `grid_y`

当前处理后的样本规模：

1. 训练集：1600
2. 测试集：400
3. 规则网格尺寸：`40 x 100`

## 5. 当前代码结构怎么分

### 5.1 旧分支：原始 KADM 示例

这些文件属于旧的、原论文风格的示例代码，目标是 `64x64`、多时间步、6 通道任务：

- `main.py`
- `modules.py`
- `KADM_forward.py`
- `KADM_inverse.py`
- `KADM_uncondition.py`
- `forward_modeling.py`
- `inverse_modeling.py`
- `unconditional_generation.py`
- `dataset_train.h5`
- `dataset_test.h5`

这一支的特点：

1. 数据不是 `raw_input/` 这套稳态边坡数据。
2. 默认通道是 `k + 5 个 h step = 6 channels`。
3. `forward/inverse` 的 knowledge alignment 代码也都是为这套旧问题写的。

结论：
这部分代码是“方法参考”，不是当前稳态项目的直接可用实现。

### 5.2 新分支：稳态渗流适配

这些文件是围绕稳态边坡数据新加的：

- `preprocess_steady_seepage.py`
- `dataset_steady.py`
- `unet_steady.py`
- `diffusion_steady.py`
- `sample_steady.py`
- `visualize_preprocessed.py`

这一支当前已经完成了：

1. 原始 `.mat` 数据读取
2. 非规则网格转规则网格
3. `40x100 -> pad 到 64x128`
4. 基础 UNet diffusion 训练
5. 无条件采样和简单可视化

## 6. 当前已经做到了什么

从代码状态看，当前项目已经实现了一个“稳态数据上的基础 diffusion baseline”：

1. `dataset_steady.py`
   - 支持 `ksat_only` / `pwp_only` / `both`
   - 当前默认是 pad 到 `64 x 128`
2. `unet_steady.py`
   - 是适配 `64 x 128` 的 2D U-Net
3. `diffusion_steady.py`
   - 实现了基础 DDPM 训练
4. `sample_steady.py`
   - 支持无条件生成和与真实样本的简单对比图

如果只看“有没有一个能跑的稳态 diffusion 模型”，答案是有。

## 7. 当前最关键的缺口

这部分非常重要，后续工作必须围绕它展开。

### 7.1 现在默认只是在做 `ksat_only`

`diffusion_steady.py` 默认参数是：

- `in_channels=1`
- `channel='ksat_only'`

这意味着当前主线训练的是：

- 只生成 `Ks`
- 还没有学习 `Ks + PWP` 的联合分布

而 KADM 论文的核心思想恰恰是：

- 预训练联合分布
- 再做条件采样

所以当前稳态分支离真正的 KADM 还差一步本质改造。

### 7.2 还没有把 steady case 的 forward / inverse / KA 迁过来

当前的：

- `forward_modeling.py`
- `inverse_modeling.py`

仍然依赖旧的 `dataset_test.h5`、旧的 `modules.py`、旧的 `KADM_*` 采样器。

也就是说：

1. 稳态分支已经有了“数据 + baseline diffusion”
2. 但还没有“steady 版本的 KADM 条件采样”

### 7.3 还没有 steady PDE 的 knowledge alignment

旧版 `KADM_forward.py / KADM_inverse.py` 里已经有采样期梯度引导的框架：

1. 观测损失 guidance
2. PDE residual guidance
3. 边界条件 guidance

但那些残差是为旧的瞬态 Darcy 例子写的，不适合直接套到当前 steady seepage 数据。

如果要真正接手这个项目，最核心的技术任务就是：

把 steady seepage 的控制方程、边界条件、观测约束重新写成 steady 版本的 knowledge alignment。

## 8. 我接手后的默认技术路线

后续优先级按下面顺序推进：

1. 把稳态训练目标从 `ksat_only` 升级为联合建模
   - 首选候选是 `both = [Ks, PWP]`
2. 明确 steady 问题下的物理约束形式
   - PDE residual
   - 左右定水头边界
   - 底边不透水
   - 坡面降雨通量边界
3. 在采样阶段实现 steady 版 KA / guidance
   - unconditional generation
   - forward conditioning
   - inverse conditioning
4. 重写稳态版 `forward_modeling` 和 `inverse_modeling`
5. 再做评估、可视化和不确定性分析

## 9. 当前工作时的硬约束

接下来默认遵守这些约束：

1. 主任务只围绕 `raw_input/` 这套稳态数据展开。
2. 旧的 `dataset_train.h5 / dataset_test.h5` 只作为方法参考，不再作为主实验数据。
3. 凡是新实现的 forward / inverse / UQ，都应优先落在稳态分支上。
4. 默认工作目录是 `KADM/`。
5. 所有新结论都必须区分：
   - “已经由代码验证”
   - “只是根据论文和代码推断”

## 10. 已知注意事项

1. 多个脚本里中文打印存在编码乱码，但不影响核心逻辑。
2. 一些脚本硬编码了 `TkAgg`，在无图形环境下可能报错。
3. 一些旧脚本硬编码了 `cuda:0`。
4. 当前 `sample_steady.py` 的 `compare_with_truth` 更接近“无条件样本对比可视化”，不是严格条件 forward 预测。
5. `preprocess_steady_seepage.py` 里保存了 `train_indices/test_indices`，但当前训练代码并没有真正按这些索引重排数据。

## 11. 现阶段最常用入口

在 `KADM/` 目录下常用命令：

```powershell
.\venv\Scripts\python.exe preprocess_steady_seepage.py
.\venv\Scripts\python.exe visualize_preprocessed.py
.\venv\Scripts\python.exe diffusion_steady.py
.\venv\Scripts\python.exe sample_steady.py --model models_steady\ckpt_final.pt
```

## 12. 当前结论

当前仓库不是从零开始。
它已经有了“steady seepage 数据预处理 + 基础 diffusion baseline”的骨架。

但如果目标是“用 `steady seepage(1).pdf` 的算例，真正落地 `Generative...pdf` 的 diffusion/KADM 方法”，那么接下来的主线应当是：

1. 从单通道生成升级到联合生成；
2. 从 baseline DDPM 升级到 steady 版 knowledge-aligned sampling；
3. 把 forward / inverse / UQ 全部迁移到 steady case。
