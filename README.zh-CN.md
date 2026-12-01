<div align="center">

# RetroAI-Model

**用深度图给 GB / GBA / FC / SFC 做 HD-2D 化重置。**

[English](README.md) · [简体中文](README.zh-CN.md)

</div>

从画面估出深度，再用它重新打光：方向光、距离压暗、移轴景深、一点泛光。
老游戏因此具备现代游戏的观感——而且在掌机上可以逐帧运行。

![原图、HD-2D 与 ESPCN 对比](pictures/comparison.png)

实机截图（AYANEO Pocket FIT Elite，120 fps）。**HD-2D** 用估出的深度重新打光；
**ESPCN** 是亮度超分那条路径，按屏幕实际绘制的倍率重建。

实时管线在 [RetroAI-Scaler](https://github.com/sankerXD/RetroAI-Scaler)；
每个决定背后的原因、以及被实测否掉的路线，见 [implementation.md](implementation.md)。

训练语料不随仓库分发，相关语料请自行处理。ESPCN 完全不需要语料——它用程序生成的矢量场景训练。

## 上手

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python scripts/train_espcn.py --scales 6      # 不需要语料
.venv/bin/python scripts/probe_bias.py
.venv/bin/python scripts/probe_shift.py
.venv/bin/python scripts/probe_smoothing.py
.venv/bin/python scripts/probe_latency.py
```

四个探针就是验收标准，都不需要真机。每个都会打印一组带名字的指标，要看的是这些：

| 脚本 | 指标 | 判据 |
|---|---|---|
| `probe_bias` | `RAMP`、`peak-peak`、`BAND` | 喂无几何的图像时应接近 0。凡是有输出，都只能来自权重而不是画面。 |
| `probe_shift` | `net depth` | 内部区域**每个位移都必须是 0**。默认边距下残留的 ~0.0006 是卷积在画面边框上的零填充，不是网络。 |
| `probe_shift` | `mip read` 对 `sliding box` | 固定深度不变时着色器自身的平移变异性。`sliding box` 是平的；锚定的 mip 读是一条周期 8 的三角波。 |
| `probe_smoothing` | `estimator noise` | 时域平均真正需要压制的量，只在镜头静止的帧对上量。 |
| `probe_smoothing` | `shimmer left` / `lag behind truth` | 每一档混合率的两笔代价，取值要同时看这两个而不是其中一个。 |
| `probe_latency` | 逐帧残差 `mean` / `worst frame` | 两次推理结果之间，光影与画面脱节了多少。 |

`probe_shift` 最关键：深度网络若对整像素平移不等变，玩家走动时光影就会游动，而且
**任何时域滤波都压不掉**——对确定性振荡做平均，压幅度和拖滞后是同一个系数。要省算力
就减 `--variant`／blocks，**不要动 `--down`**。

`models/` 里是导出好的 ncnn 文件，可直接加载。

## 许可

代码与 ESPCN 模型采用 [GNU General Public License v3.0](LICENSE)，和用这些模型的
[RetroAI-Scaler](https://github.com/sankerXD/RetroAI-Scaler) 一致。

随仓库提供的 `retrodepth_base` 深度模型权重（`models/retrodepth_base.param`、`.bin`、`.pt`）
由 `Depth-Anything-V2-Large` 蒸馏而来，遵循 **CC-BY-NC-4.0** 协议（仅限非商业用途）。

语料及其来源的游戏画面不在此列。
