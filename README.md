# NumPy OpenCLIP 图文双向检索

Python 程序设计期末项目。使用基础 NumPy 实现课程提供的微调 ViT-B/32 图文模型前向计算，支持文本检索图片、图片检索文本，并与独立教师参考进行数值核对。

## 完成内容

在保留学生版已有步骤和调用结构的前提下，补全 9 道练习、45 处步骤空缺：图像分块、多头注意力、两条残差、图像嵌入与特征归一化、因果文本编码与首次 EOT 池化、余弦相似度、对称 CLIP 损失。模型数学计算仅使用 NumPy 和 Python 标准库；Pillow 处理图像。使用课程提供的参数进行推理，本项目未重新训练或微调模型。

## 环境与资源

```powershell
python -m pip install -r requirements.txt
```

将课程压缩包中的 `openclip.npz` 放在本目录。权重约 585 MiB，已加入 `.gitignore`，不提交到普通 Git 仓库。示例图片、独立参考和案例已包含在 `demo_data/`。仓库的 `data.csv` 保留源记录，当前默认检索只使用 10 对本地示例。

## 快速运行

```powershell
python test.py --check
python test.py --text "a person riding a bicycle"
python test.py --image "demo_data/images/图片文件名.jpg"
python test.py --interactive
python test.py --text "ice cream" --output outputs/query_icecream
```

Windows 本机 NumPy 2.4.6 默认 BLAS 配置曾导致最小矩阵乘法异常退出。指定内核后参考检查成功；这是本机兼容性处理，不代表所有设备都需要此设置：

```powershell
$env:OPENBLAS_CORETYPE = 'Haswell'
$env:OPENBLAS_NUM_THREADS = '1'
python test.py --check
python collect_results.py
```

也可运行 `./run.ps1 -CompatibleBLAS --check`；脚本使用当前 PATH 中的 Python。

## 已实际验证的结果

2026-12-14，本机使用上述兼容性配置运行 `python test.py --check`，退出码为 0：

- token 与教师参考完全一致。
- 图像、文本特征均通过教师 FP32 参考检查（rtol=5e-4，atol=5e-5）。
- 对称 CLIP 损失：`1.2921942248535493e-05`。
- 5 个文字找图和 5 个图片找文字的精选案例全部通过，候选库为 10 对。

原始检查输出见 `results/reference_check.log`。这些样例由课程挑选，不是整个数据集的准确率；不能据此声称真实检索准确率为 100%。

## 文件结构

| 文件 | 职责 |
|---|---|
| preprocess_image.py | 课程提供：缩放、裁剪、像素标准化 |
| preprocess_text.py | 课程提供：原始 BPE 与文本序列构造 |
| image_encoder.py | 图像分块、注意力、Transformer、CLS 与投影 |
| text_encoder.py | 因果 Transformer、EOT 池化与投影 |
| clip.py | 参数加载、双向相似度、对比损失、排序 |
| test.py | 课程提供：参考核对、精选案例、交互检索 |
| collect_results.py | 重新运行验证并保存指标、特征与报告素材 |
| run.ps1 | Windows 启动及可选 BLAS 兼容配置 |
| demo_data/ | 课程示例、配对文本、独立参考与恢复脚本 |
| results/ | 本项目实际运行记录 |

## 模型流程与形状

图像 `[B,3,224,224]` → 49 个 3072 维图像块 → 768 维投影、CLS 与位置编码 → `[B,50,768]` → 12 个 Transformer → CLS 投影 → 单位向量 `[B,512]`。

文本 `[B,77]` → 词与位置嵌入 → 12 个因果 Transformer（宽 512，8 头）→ 首次 EOT=49407 池化 → 投影 → 单位向量 `[B,512]`。

相似度矩阵为 `images @ texts.T`。普通线性权重布局为 `[out,in]`，需转置；最终视觉和文本投影是 `[in,out]`，不转置。损失对两个方向分别计算交叉熵再平均。

## 范围与限制

`--full-gallery` 是课程原始脚本保留的可选入口，依赖包外的教师特征和完整数据目录，本独立项目不将其作为已完成或已验证功能。当前支持并验证本地 10 对图文检索。恢复脚本的一部分路径同样依赖课程完整目录，不需要为默认演示重新执行它。

## 来源

基础代码、参数、示例和参考来自课程 `Python_Final_Project.zip`。项目在学生代码的空缺处补全计算，并增加运行说明与结果收集。此前图像编码小项目和 Iris 可视化项目作为课程基础工作，未将 Iris 模型混入本图文检索模型：

- https://github.com/maiziding/project1-numpy-image-encoder
- https://github.com/maiziding/project2-classifier-visualization

期末 PDF 在代码、验证和实验素材完成后另行编写。

## ?????????

![????????](results/gallery.jpg)

`results/text_query_icecream/` ?????? ice cream ???????`results/image_query_pair01/` ??????????????????????????????? JSON???????????????????
