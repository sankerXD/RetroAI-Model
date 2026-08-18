# RetroAI-Model

**Give GB, GBA, FC and SFC games an HD-2D remaster, using a depth map.**
**用深度图给 GB / GBA / FC / SFC 做 HD-2D 化重置。**

Estimate depth from the frame, then relight the scene with it: directional
light, distance haze, a tilt-shift focus band, a little bloom. Old games come
out looking like they were made now — and it runs every frame on a handheld.

从画面估出深度，再用它重新打光：方向光、距离压暗、移轴景深、一点泛光。
老游戏因此具备现代游戏的观感——而且在掌机上可以逐帧运行。

![Original, HD-2D and ESPCN compared](pictures/comparison.png)

Captured on an AYANEO Pocket FIT Elite at 120 fps. **HD-2D** relights the scene
from an estimated depth map; **ESPCN** is the luminance super-resolution path,
reconstructing at exactly the factor the screen draws.

实机截图（AYANEO Pocket FIT Elite，120 fps）。**HD-2D** 用估出的深度重新打光；
**ESPCN** 是亮度超分那条路径，按屏幕实际绘制的倍率重建。

The real-time pipeline lives in
[RetroAI-Scaler](https://github.com/sankerXD/RetroAI-Scaler); the reasoning
behind every decision, including the routes that were measured and rejected, is
in [implementation.md](implementation.md).

实时管线在 [RetroAI-Scaler](https://github.com/sankerXD/RetroAI-Scaler)；
每个决定背后的原因、以及被实测否掉的路线，见 [implementation.md](implementation.md)。

Training corpus is not distributed — please sort that out yourself. ESPCN needs
none at all; it trains on procedurally generated vector scenes.

训练语料不随仓库分发，相关语料请自行处理。ESPCN 完全不需要语料——它用程序生成的矢量场景训练。

## Quick start / 上手

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python scripts/train_espcn.py --scales 6      # no data required
.venv/bin/python scripts/probe_bias.py
.venv/bin/python scripts/probe_shift.py
.venv/bin/python scripts/probe_smoothing.py
.venv/bin/python scripts/probe_latency.py
```

The probes are the acceptance tests and none of them needs the handheld. Each
reports named figures; these are the ones to read.

四个探针就是验收标准，都不需要真机。每个都会打印一组带名字的指标，要看的是这些：

| script | figure / 指标 | pass / 判据 |
|---|---|---|
| `probe_bias` | `RAMP`, `peak-peak`, `BAND` | near zero on inputs with no geometry — anything it reports there came from the weights, not the picture / 喂无几何图像时应接近 0，凡有输出都只能来自权重 |
| `probe_shift` | `net depth` | **exactly 0 at every shift** in the interior. The ~0.0006 left at the default margin is the convolutions' zero padding at the frame edge, not the network / 内部区域**每个位移都必须是 0**；默认边距下残留的 ~0.0006 是边框零填充，不是网络 |
| `probe_shift` | `mip read` vs `sliding box` | the shading's own shift-variance, with the depth held perfect. `sliding box` is flat; `mip read` is a period-8 triangle / 固定深度下着色器自身的平移变异性 |
| `probe_smoothing` | `estimator noise` | what temporal averaging actually has to suppress, measured on camera-still pairs only / 时域平均真正需要压制的量，只在镜头静止的帧对上量 |
| `probe_smoothing` | `shimmer left` / `lag behind truth` | the two costs of each blend rate, so the rate is picked from both / 每档混合率的两笔代价，据此取值 |
| `probe_latency` | per-frame residual, `mean` / `worst frame` | how far the shading drifts from the picture between inference results / 两次推理结果之间光影与画面脱节多少 |

`probe_shift` is the one that matters most: a depth net that is not equivariant
to integer translation makes the lighting swim while the player walks, and **no
amount of temporal filtering removes it** — averaging a deterministic
oscillation trades its amplitude for lag at exactly one rate. Save arithmetic by
reducing `--variant`/blocks, never by raising `--down`.

`probe_shift` 最关键：深度网络若对整像素平移不等变，玩家走动时光影就会游动，而且
**任何时域滤波都压不掉**——对确定性振荡做平均，压幅度和拖滞后是同一个系数。要省算力
就减 `--variant`／blocks，**不要动 `--down`**。

`models/` ships the exported ncnn pairs, ready to load.
`models/` 里是导出好的 ncnn 文件，可直接加载。

## Licence / 许可

MIT. The corpus and the game frames it came from are not covered.
MIT。语料及其来源的游戏画面不在此列。
