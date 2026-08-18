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
.venv/bin/python scripts/probe_bias.py                  # positional bias in the depth net
.venv/bin/python scripts/probe_shift.py                 # does the shading hold still when the picture scrolls
.venv/bin/python scripts/probe_smoothing.py             # how much temporal averaging is still warranted
```

The three probes are the acceptance tests, and none of them needs the handheld.
`probe_shift` is the one that matters most: a depth net that is not equivariant
to integer translation makes the lighting swim while the player walks, and no
amount of temporal filtering removes it — see AGENT.md 13.11 in the app repo.

三个探针就是验收标准，都不需要真机。`probe_shift` 最关键：深度网络若对整像素平移
不等变，玩家走动时光影就会游动，而且**任何时域滤波都压不掉**——见 App 仓库 AGENT.md 13.11。

`models/` ships the exported ncnn pairs, ready to load.
`models/` 里是导出好的 ncnn 文件，可直接加载。

## Licence / 许可

MIT. The corpus and the game frames it came from are not covered.
MIT。语料及其来源的游戏画面不在此列。
