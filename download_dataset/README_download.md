# AFHQ猫咪数据集下载指南

本目录包含了下载AFHQ猫咪数据集的Python脚本，用于RectifiedFlow模型训练。

## 数据集信息

- **数据集名称**: AFHQ (Animal Faces-HQ)
- **猫咪类别**: 约5000张高质量图像
- **图像尺寸**: 512×512像素
- **图像格式**: PNG
- **许可证**: Creative Commons BY-NC 4.0
- **官方来源**: https://github.com/clovaai/stargan-v2

## 文件说明

### 1. `download_afhq_cat.py` - 完整下载脚本
- 支持多种下载方式
- 包含完整的错误处理
- 支持命令行参数

### 2. `download_afhq_simple.py` - 简化下载脚本
- 自动尝试多个下载源
- 简单的使用方式
- 适合快速下载

### 3. `requirements_download.txt` - 依赖文件
- 下载脚本所需的Python包

## 安装依赖

```bash
pip install -r requirements_download.txt
```

或者手动安装：

```bash
pip install requests tqdm datasets Pillow
```

## 使用方法

### 方法1: 使用简化脚本（推荐）

```bash
python download_afhq_simple.py
```

这个脚本会自动：
1. 尝试从Google Drive下载
2. 如果失败，尝试备用链接
3. 解压文件到正确目录
4. 验证数据集完整性

### 方法2: 使用完整脚本

```bash
# 从Hugging Face下载
python download_afhq_cat.py --method huggingface

# 验证现有数据集
python download_afhq_cat.py --method verify

# 手动下载说明
python download_afhq_cat.py --method manual
```

### 方法3: 手动下载

如果自动下载失败，可以手动下载：

1. 访问官方仓库：https://github.com/clovaai/stargan-v2
2. 在README中找到AFHQ数据集下载链接
3. 下载压缩包到当前目录
4. 运行验证命令：
   ```bash
   python download_afhq_cat.py --method verify
   ```

## 目录结构

下载完成后，目录结构如下：

```
/data/chenxiaoyu/afhq_dataset/
└── cat/
    ├── 00000.png
    ├── 00001.png
    ├── 00002.png
    └── ... (约5000张图像)
```

## 在RectifiedFlow中使用

1. **修改配置文件**：
   编辑 `ImageGeneration/configs/rectified_flow/afhq_cat_pytorch_rf_gaussian.py`
   
   ```python
   training.data_dir = '/data/chenxiaoyu/afhq_dataset'  # 修改为实际路径
   ```

2. **开始训练**：
   ```bash
   cd ImageGeneration
   python ./main.py \
       --config ./configs/rectified_flow/afhq_cat_pytorch_rf_gaussian.py \
       --eval_folder eval \
       --mode train \
       --workdir ./logs/afhq_cat
   ```

## 故障排除

### 下载失败
- 检查网络连接
- 尝试使用VPN
- 手动下载数据集

### 解压失败
- 检查文件完整性
- 手动解压文件
- 确保有足够的磁盘空间

### 数据集验证失败
- 检查目录结构
- 确保图像文件存在
- 检查文件权限

## 注意事项

1. **磁盘空间**: 确保有至少2GB的可用空间
2. **网络稳定**: 下载过程需要稳定的网络连接
3. **文件权限**: 确保有写入当前目录的权限
4. **Python版本**: 建议使用Python 3.7+

## 官方链接

- **论文**: https://arxiv.org/abs/1912.01865
- **代码**: https://github.com/clovaai/stargan-v2
- **数据集**: https://github.com/clovaai/stargan-v2#datasets

## 许可证

AFHQ数据集使用Creative Commons BY-NC 4.0许可证，仅限非商业用途。
