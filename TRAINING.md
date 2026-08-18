# 训练深度网络

**Mac 上直接能训**：`train_depth.py --device` 接受 `mps`，auto 也会自己选中它，只有纯 CPU 会被拒绝。M 系列上 200 轮约 55 分钟（`--down 1`，每轮 16~17s）。下面那套 CUDA 说明是给台式机的，不是必需的。

当前出厂命令：

```
.venv/bin/python scripts/train_depth.py --console GBA --down 1 --vflip --vshift 24
```

**`--down 1` 不是可选项。** `down=2` 的半分辨率主体（stride-2 头 + PixelShuffle 尾）不是免费加速，它的代价是平移不变性：内容移 1 像素就换一个格子被分析、换一组权重被重建，于是滚动时光影来回摆。随机权重下 `down=2` 的奇数位移误差是偶数的 **4051 倍**，`down=1` 是精确的 0。验收用 `scripts/probe_shift.py`，不用上真机。要省算力就减 blocks，别动 down。

# 在台式机上训练

## 1. 拷贝什么

只需要这些（约 26 MB）：

```
retroai/          代码
scripts/          脚本
requirements.txt
data/raw/GBA/     原生帧
data/depth/GBA/   深度目标（prepare_depth.py 生成）
data/uimask/GBA/  界面掩膜（prepare_uimask.py 生成）
```

**不需要拷**：

| 目录 | 为什么不需要 |
|---|---|
| `models/teacher/` | 只有生成深度目标时才用，那步已经做完了 |
| `data/raw/GBA_rejected/` | 清洗时剔除的废图 |
| `.venv/` | 平台相关，必须在台式机上重建 |

## 2. 装环境

台式机上**只需要 torch + numpy + pillow**（`transformers` 只在生成深度目标时用，用不上了）。

**Windows / Linux 有 NVIDIA 显卡：**

```
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install numpy pillow
```

Linux 把 `.venv\Scripts\` 换成 `.venv/bin/`。

**关键一步——确认 CUDA 真的可用：**

```
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

必须打印 `True` 和你的显卡型号。直接 `pip install torch` 在 Windows 上装的是**只有 CPU 的版本**，训练会慢 30 倍，而且不报错——所以训练脚本现在会在这种情况下**拒绝启动**，不会让你白跑一夜。

## 3. 训练

**先标出界面面板**（不丢帧，只是不在那些像素上算 loss）：

```
.venv\Scripts\python scripts/prepare_uimask.py --console GBA
```

对话框不是几何，教师会把它标成"极近"，于是每一张底部有框的帧都在教网络"屏幕下方就是近"。

**不要用 `filter_ui_frames.py` 丢帧**——实测掩膜更好：

| | 教师的上下斜坡 |
|---|---|
| 833 张全部像素都监督 | +0.494 |
| 丢掉 576 张之外的（少 31% 数据） | +0.420（−15%） |
| **833 张全留，只排除面板像素** | **+0.408（−18%）** |

掩膜去掉的偏置更多，代价只是 16% 的**像素**而不是 31% 的**帧**，在这么小的语料上很重要。`filter_ui_frames.py` 保留着，但只有想做对照实验时才用。

```
.venv\Scripts\python scripts/train_depth.py --console GBA --vflip --vshift 24
```

ESPCN 是另一套，用合成矢量场景训练，不需要语料：

```
.venv\Scripts\python scripts/train_espcn.py --scales 6
.venv\Scripts\python scripts/train_espcn.py --out "..\RA AI Render\app\src\main\assets\models"
```

**`--vflip` 是真正解决底部暗带的那一半。** 过滤只去掉约 29% 的竖直斜坡，剩下的 +0.458 是教师自己的照片先验（画面下方是地面，地面就近），它在干净的场景帧上照样存在，而且**每一帧都一致**——于是网络学的是"第几行"而不是画面内容。证据：训练好的网络喂一张**纯灰图**（没有任何几何）仍然输出上远下近的斜坡，纯黑图上下差 +0.30。

**`--vshift` 比 `--vflip` 更彻底，两个一起用。** 翻转只能把位置先验**对称化**——网络照样可以学"两端近、中间远"，实测重训后的模型在无内容输入上正好返回一个 U 形。随机上下平移让行号**完全不携带信息**，这才是目标。滑入的那一条没有有效目标，直接从 loss 里剔除（不是拿猜的值去填）。

代价是"越靠下越近"这条真实先验变得更难学，所以是开关：**都训一遍，看三联图和 `probe_bias.py`**。

- 中断了用 `--resume` 接着跑，checkpoint 每轮都存
- 换更大的模型：`--variant wide`
- 4070 Ti 上预计每轮几秒，200 轮不到半小时

**验收先看这个，不是 loss：**

```
.venv\Scripts\python scripts/probe_bias.py
```

它喂网络几张**没有任何几何的图**（纯灰、纯黑、噪声），凡是输出的都只能来自权重。旧模型 FAIL（最大斜坡 +0.42），带 `--vflip` 训出来的应该接近 0，那才说明"下方就是近"这个位置习惯被打掉了。

**loss 数字不能跨版本比。** 加了掩膜之后 loss 只在有效像素上平均，`--vflip` 又让任务本身变难，所以它比旧版的 0.1403/0.1512 高是正常的。

**看图，别看 loss。** 每 10 轮在 `data/train_depth/` 出一张三联图：

```
原始帧 | 模型预测的深度 | 教师的深度
```

中间那格越接近右边越好。收敛前 loss 数字没什么参考价值，而深度对不对，眼睛一看就知道。

## 4. 导出

训完把 `models/retrodepth_base.pt` 拷回来，或者直接在台式机上导出：

```
.venv\Scripts\python scripts/export_depth.py --variant base --checkpoint models/retrodepth_base.pt
```

产出 `models/retrodepth_base.param` 和 `.bin`，这两个文件拷回 Mac，放进 App 的 `assets/models/` 就能上机。
