# P4：NumPy 图文编码与检索（学生版）

完成真实 OpenCLIP ViT-B-32 的图像编码、文本编码、相似度和目标函数练习。学生模型代码直接来自课程原学生版：保留 **TODO-01 至 TODO-09，共 45 处步骤空位**。只填写 `image_encoder.py`、`text_encoder.py`、`clip.py` 中标记的步骤；预处理、已有步骤、参数和参考数据保持原样。

| 练习 | 文件与方法 | 保留的步骤空位 | 内容 |
| --- | --- | ---: | --- |
| TODO-01 | `image_encoder.py` / `ImageEncoder.patchify` | 3 | Patch 分块与轴顺序 |
| TODO-02 | `image_encoder.py` / `MultiHeadAttention.split_heads` | 2 | 多头拆分 |
| TODO-03 | `image_encoder.py` / `MultiHeadAttention.__call__` | 11 | Q/K/V、注意力分数、系数与输出 |
| TODO-04 | `image_encoder.py` / `TransformerBlock.__call__` | 8 | Norm、MLP 与两次残差 |
| TODO-05 | `image_encoder.py` / `ImageEncoder.embed` | 3 | Patch 投影、CLS 与位置 |
| TODO-06 | `image_encoder.py` / `ImageEncoder.__call__` | 7 | 图像编码与单位化 |
| TODO-07 | `text_encoder.py` / `TextEncoder.__call__` | 4 | 因果文本编码与 EOT 池化 |
| TODO-08 | `clip.py` / `CLIP.similarity` | 1 | 图文相似度 |
| TODO-09 | `clip.py` / `CLIP.contrastive_loss` | 6 | 对称 CLIP 目标函数 |

## 环境与运行

使用 Python 3.9 或更新版本；仅需 NumPy 和 Pillow。无需 GPU。先安装依赖，再在本 README 所在目录运行命令：

```bash
python -m pip install -r requirements.txt
python -B test.py --check
python -B test.py --text "a person riding a bicycle"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python -B test.py --interactive
python -B test.py --text "a basketball player" --output results
```

直接运行 `python -B test.py` 会进入连续交互，输入 `q` 退出。文搜图返回最佳图片路径；图搜文返回最佳 caption 和 headline。学生版尚未完成时会以退出码 2 提示首个缺失步骤；填完后再运行完整检查。可以从其他目录用脚本的相对路径启动，模型和演示数据会按脚本位置查找；查询图片及 `--output` 路径按当前工作目录解释。

## 复用已完成的 P1 图像编码器

如果已经完成并通过 P1 检查，可将**自己完成的 P1 `image_encoder.py`** 与 P1 给定的 **`helpers.py`** 一起复制到本目录，覆盖对应文件。两版 P4 都已附带同一份给定 `helpers.py`，它是 P1 的数值辅助代码，供复用时直接导入。

`ImageEncoder(weights)`、`LayerNorm`、`TransformerBlock(weights, prefix, heads)` 及 `causal` 开关保持兼容。覆盖后继续使用本包完整的 `openclip.npz`，并运行 `python -B test.py --check`；P1 的仅图像参数文件不能替换它。保留本包 `text_encoder.py`、`clip.py` 和预处理/检查入口，继续完成 TODO-07 至 TODO-09。基础学生包仍保留原九组、45 处空位；复用自己已完成的 P1 是另一条完成图像部分的路径。

## 模型与文件

图像输入为 `[B,3,224,224]`，文本输入为 `[B,77]`；图像和文本各输出归一化的 `[B,512]`。使用现有完整微调权重，图像塔 12 层、宽度 768、12 个头；文本塔 12 层、宽度 512、8 个头。保留原有英文 Step 注释及尺寸约定，使用基础 NumPy 与 Python 完成题目。

- 六个原始 Python 模块：图像/文本预处理、图像/文本编码、CLIP 运算、检索与检查入口；另附给定 `helpers.py`，供复用完成的 P1 图像编码器。
- `openclip.npz`：原有完整图像与文本参数及 BPE merges，两版相同。不要用 P1 的仅图像权重替代。
- `requirements.txt`：NumPy、Pillow；其余依赖来自 Python 标准库。
- 根目录 `data.csv`：原始 20,000 条记录，字节不变；仅用于溯源，运行与检查都不需要它，已列入 `.gitignore`。
- `demo_data/images/`、`cases.json`、`reference.npz`：完整的十案例本地运行材料，参考来自已有教师 FP32 文件。

本便携发放包只附十条演示的图片与运行材料；`test.py` 的外部 `--full-gallery` 模式已移除。根 CSV 保留 20,000 条原始记录，并不表示随包附带全部图片或全量候选特征。训练工程及大数据训练材料未附带；这里保留原推理与目标函数练习。

运行、检查均使用本地文件，无需联网。十个精选案例用于代码核对，不代表完整数据集准确率。请保留整个目录结构，并将 `openclip.npz` 与六个原始模块及 `helpers.py` 置于同一目录；`demo_data/` 不可拆走。

## 完成与提交

依据每个空位旁的 Step 说明实现计算，并运行独立参考与十案例检查。记录运行方法、检查结果、主要维度变化及调试过程；保留原九组练习。评分、报告、展示及截止时间以课程已发布要求为准。

学生包不包含完整实现或逐步答案。

---

# 学生实现说明（复现指南）

> 本节的代码、图与报告由我完成。上文是课程原发放说明，保持不变。

> **⚠ 本仓库不包含 `openclip.npz`（584 MB，超过 GitHub 单文件 100 MB 上限）。**
> 克隆后请把课程发放的 `openclip.npz` 放回本目录（与 `clip.py` 同级），否则
> `test.py` 会在加载权重时直接报 `FileNotFoundError`。根目录 `data.csv`（22.8 MB 原始记录）
> 同理未入库，仅用于溯源，运行与检查都不需要它。

## 1. 完成范围

九个 TODO 组、共 45 处步骤空位全部填写，未改动预处理、已给步骤、参数与检查入口。

| 文件 | 方法 | 空位 | 完成内容 |
| --- | --- | ---: | --- |
| `image_encoder.py` | `patchify` | 3 | 224→7×7 patch 切分与轴顺序 |
| `image_encoder.py` | `split_heads` | 2 | 多头拆分 `[B,L,D]→[B,H,L,64]` |
| `image_encoder.py` | `MultiHeadAttention.__call__` | 11 | QKV、缩放点积、softmax、合并与输出投影 |
| `image_encoder.py` | `TransformerBlock.__call__` | 8 | 两次 LayerNorm、MLP、两条残差 |
| `image_encoder.py` | `embed` | 3 | patch 投影、拼接 CLS、加位置向量 |
| `image_encoder.py` | `ImageEncoder.__call__` | 7 | 12 层编码、取 CLS、投影与 L2 归一化 |
| `text_encoder.py` | `TextEncoder.__call__` | 4 | 因果编码、EOT 池化、投影 |
| `clip.py` | `similarity` | 1 | 余弦相似度矩阵 |
| `clip.py` | `contrastive_loss` | 6 | 对称交叉熵（两个检索方向取平均） |

## 2. 环境

| 项目 | 实测值 |
| --- | --- |
| 系统 | Windows 11 |
| Python | 3.13.16 |
| NumPy / Pillow | 2.5.5 / 13.0.0 |
| 耗时 | `--check` 全程 11.3 s（CPU，10 张图 + 20 句文本） |
| 单次编码 | 图像约 0.66 s，文本约 0.46 s |

不需要 GPU，不需要联网。`requirements.txt` 里的 `numpy>=1.24`、`Pillow>=10` 已满足。

## 3. 复现步骤

在与 `openclip.npz` 同一目录下执行：

```bash
python -m pip install -r requirements.txt
python -B test.py --check
```

应当逐行输出（实测）：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2922595728106223e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
...
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

与教师 FP32 参考的最大绝对误差：图像特征 `4.3e-07`、文本特征 `2.5e-07`（检查容差 `rtol=5e-4, atol=5e-5`）。

单条查询与导出：

```bash
python -B test.py --text "a person riding a bicycle"
python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
python -B test.py --text "a basketball player" --output results
python -B test.py --interactive
```

## 4. 报告与图

- `report/P4-实验报告.pdf`、`report/P4-实验报告.docx`：Word 版报告，正文 4 页（含横向结构图页），红色标注本人实现。按课程模板排版的最终提交版为 LaTeX 版（正文 5 页以上），源码在 Overleaf。
- `report/figures/fig1_architecture.png`：双塔结构图，红色为本人的 45 处步骤。
- `report/figures/fig2_retrieval.png`、`fig3_matrix.png`：十案例检索结果与 10×10 余弦矩阵。
- 重新生成插图：`python -B report/make_figures.py`（报告正文由该图与上面的实测数值组成）。

## 5. 传到 GitHub

`openclip.npz` 有 613 MB，超过 GitHub 单文件 100 MB 的硬限制，已写入 `.gitignore`；
`data.csv`（24 MB 原始记录）同样不入库。克隆后把课程发放的 `openclip.npz` 放回根目录即可运行。

```bash
git init
git add .
git commit -m "P4: NumPy OpenCLIP image/text encoders and retrieval"
git branch -M main
git remote add origin https://github.com/<your-id>/p4-multimodal-retrieval.git
git push -u origin main
```

推完后把仓库地址填进报告首页与提交表。

