# KADM - 渗透系数随机场生成模型

基于扩散模型的地下水渗透系数随机场正向与逆向建模方法。

## 项目简介

本项目实现了一个基于扩散模型的深度学习框架，用于生成和分析地下水渗流场中的渗透系数随机场。通过结合传统水文地质建模方法与深度学习技术，实现高效的正向和逆向渗流模拟。

## 项目结构

```
KADM/
├── main.py                      # 主训练脚本
├── diffusion_steady.py          # 扩散模型核心实现
├── unet_steady.py               # UNet网络架构
├── modules.py                    # 模型模块定义
├── KADM_forward.py               # 正向建模（物理驱动）
├── KADM_inverse.py               # 逆向建模
├── KADM_uncondition.py           # 无条件生成
├── dataset_steady.py             # 数据集处理
├── preprocess_steady_seepage.py  # 数据预处理
├── sample_steady.py             # 采样脚本
├── load_data.py                  # 数据加载工具
├── utils.py                      # 工具函数
├── forward_modeling.py           # 正向建模脚本
├── inverse_modeling.py           # 逆向建模脚本
├── unconditional_generation.py   # 无条件生成脚本
├── monitor_training.py           # 训练监控
├── MODFLOW_model/                # MODFLOW模型文件
│   ├── BOUND.DAT                 # 边界条件文件
│   ├── IH.DAT                    # 水头数据
│   ├── K.dat                     # 渗透系数数据
│   ├── mf2k.exe                  # MODFLOW可执行文件
│   └── paper/                    # 相关论文资料
├── raw_input/                    # 原始输入数据
│   ├── Coord.mat
│   ├── FEM_coordinates.mat
│   ├── Ksat.mat
│   └── PWP_FEM_node.mat
└── processed/                    # 预处理后的数据
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- NumPy
- SciPy
- Matplotlib
- h5py
- tqdm

## 安装方法

```bash
pip install torch numpy scipy matplotlib h5py tqdm
```

## 使用方法

### 训练扩散模型

```bash
python main.py --run_name your_run_name --epochs 1000 --batch_size 32
```

### 正向建模

```bash
python forward_modeling.py
```

### 逆向建模

```bash
python inverse_modeling.py
```

### 无条件生成

```bash
python unconditional_generation.py
```

### 采样

```bash
python sample_steady.py
```

## 主要功能

1. **扩散模型训练**：使用DDPM等扩散模型架构进行渗透系数随机场的生成
2. **正向建模**：基于物理方程的正向渗流模拟
3. **逆向建模**：从观测水头数据反演渗透系数场
4. **无条件/条件生成**：支持有条件和无条件的随机场生成
5. **MODFLOW集成**：可与传统MODFLOW模型进行数据交换

## 模型架构

- **扩散模型**：实现了噪声调度和多步去噪过程
- **神经网络**：采用UNet架构进行特征提取和重建
- **时间步处理**：支持多时间步的迭代优化

## 数据说明

- `raw_input/` 目录包含原始输入数据（.mat格式）
- `processed/` 目录包含预处理后的数据
- `MODFLOW_model/` 目录包含传统水文地质模型文件

## 注意事项

- 训练过程中会自动保存模型检查点到 `models_steady/` 目录
- 输出结果保存在 `forward/`、`inverse/` 和 `uncondition/` 目录中
- 建议使用GPU进行训练以提高效率

## License

本项目仅供研究使用。

## 联系方式

如有问题，请通过GitHub Issues联系我们。
