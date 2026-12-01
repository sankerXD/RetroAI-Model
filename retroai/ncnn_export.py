"""
ncnn exporter that can express skip connections.

Written by hand rather than going through onnx2ncnn. The chain
PyTorch -> ONNX -> ncnn drags in two converters whose failure mode is a model
that loads and produces subtly wrong numbers; emitting the two files directly
means the layout is the thing being reviewed, not an artefact of somebody
else's opset mapping.

The previous exporter could only chain layers one after another, which capped
the architecture at a plain feed-forward stack - and a plain stack stops
training well once it gets deep. Split and Eltwise are what lift that cap.

FORMAT NOTES (both files are read together, order matters)

.param is text:

    7767517
    <layer_count> <blob_count>
    <type> <name> <n_bottom> <n_top> <bottoms...> <tops...> <key=value...>

  blob_count counts every produced blob, so a Split with two outputs
  contributes two.

.bin is raw little-endian:

    per Convolution: [uint32 tag=0][weights f32][bias f32]

  Weights are [out][in][kh][kw], which is already PyTorch's layout. The tag is
  ncnn's "plain fp32" marker. ncnn consumes this stream in the order the
  Convolution layers appear in the .param, so the two files are only valid as
  a pair.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

# ncnn Convolution activation_type values.
ACT_NONE = 0
ACT_RELU = 1
ACT_LEAKY_RELU = 2


@dataclass
class _Layer:
    type: str
    name: str
    bottoms: List[str]
    tops: List[str]
    params: str = ""

    def render(self) -> str:
        # ncnn's parser is whitespace-delimited; the column padding is purely
        # so a human can diff two .param files usefully.
        head = f"{self.type:<16} {self.name:<20} {len(self.bottoms)} {len(self.tops)}"
        names = " ".join(self.bottoms + self.tops)
        return f"{head} {names} {self.params}".rstrip()


@dataclass
class NcnnGraph:
    """
    Accumulates layers and the weight stream that has to accompany them.

    Blob names are generated rather than taken from the caller: a duplicate or
    reused name produces a model that loads happily and computes nonsense,
    which is exactly the class of bug this exporter exists to avoid.
    """

    layers: List[_Layer] = field(default_factory=list)
    blobs: List[str] = field(default_factory=list)
    # (weights, bias) per Convolution, in layer order.
    weights: List[tuple] = field(default_factory=list)
    _counter: int = 0

    def _new_blob(self, stem: str) -> str:
        self._counter += 1
        name = f"{stem}_{self._counter}"
        self.blobs.append(name)
        return name

    def input(self, name: str = "input") -> str:
        """
        The input blob keeps the caller's name verbatim, no counter suffix:
        the runtime looks it up by string, so it is part of the contract
        between this exporter and the loader.
        """
        self.blobs.append(name)
        self.layers.append(_Layer("Input", "input", [], [name]))
        return name

    def conv(
        self,
        bottom: str,
        conv,
        name: str,
        activation: int = ACT_NONE,
        leaky_slope: float = 0.1,
        output_name: str | None = None,
    ) -> str:
        """
        Appends a torch.nn.Conv2d.

        The activation is folded into the convolution (param 9) rather than
        emitted as its own layer: it saves a blob and ncnn runs it inside the
        same kernel.

        Pass output_name when the convolution IS the last layer - as with
        pixel_shuffle, the blob the runtime extracts by has to carry a fixed
        name rather than a generated one.
        """
        out_ch = conv.out_channels
        k = conv.kernel_size[0]
        pad = conv.padding[0]
        if conv.kernel_size[0] != conv.kernel_size[1]:
            raise ValueError(f"{name}: only square kernels are supported")
        if conv.bias is None:
            raise ValueError(f"{name}: bias is required by the .bin layout")

        stride = conv.stride[0]
        if conv.stride[0] != conv.stride[1]:
            raise ValueError(f"{name}: only square strides are supported")
        dilation = conv.dilation[0]
        if conv.dilation[0] != conv.dilation[1]:
            raise ValueError(f"{name}: only square dilations are supported")

        if output_name is None:
            top = self._new_blob(name)
        else:
            top = output_name
            self.blobs.append(top)
        # 0=out 1=kernel 2=dilation 3=stride 4=pad 5=has_bias 6=weight_count
        params = (
            f"0={out_ch} 1={k} 2={dilation} 3={stride} 4={pad} 5=1 6={conv.weight.numel()}"
        )
        if activation == ACT_RELU:
            params += " 9=1"
        elif activation == ACT_LEAKY_RELU:
            # 9=2 selects LeakyReLU; the slope travels in the activation
            # params array, which ncnn spells with the -2331x prefix.
            params += f" 9=2 -23310=1,{leaky_slope:g}"

        self.layers.append(_Layer("Convolution", name, [bottom], [top], params))
        self.weights.append((conv.weight, conv.bias))
        return top

    def split(self, bottom: str, name: str, count: int = 2) -> List[str]:
        """
        Fans one blob out to several consumers.

        ncnn requires this to be explicit: a blob feeding two layers without a
        Split is not a valid graph, and this is the piece whose absence kept
        residual blocks off the table.
        """
        tops = [self._new_blob(f"{name}_t{i}") for i in range(count)]
        self.layers.append(_Layer("Split", name, [bottom], tops))
        return tops

    def eltwise_sum(self, bottoms: Sequence[str], name: str) -> str:
        """Elementwise sum - the join half of a skip connection. (0=op, 1=sum)"""
        top = self._new_blob(name)
        self.layers.append(_Layer("Eltwise", name, list(bottoms), [top], "0=1"))
        return top

    def pixel_shuffle(self, bottom: str, name: str, scale: int,
                      output_name: str | None = None) -> str:
        """
        Sub-pixel shuffle: the only place resolution increases.

        Pass output_name for the final layer - like the input blob, the name
        the runtime extracts by has to be fixed rather than generated.
        """
        if output_name is None:
            top = self._new_blob(name)
        else:
            top = output_name
            self.blobs.append(top)
        self.layers.append(_Layer("PixelShuffle", name, [bottom], [top], f"0={scale}"))
        return top

    # ------------------------------------------------------------------ save

    def save(self, param_path: str, bin_path: str) -> None:
        self._validate()
        # newline="\n" explicitly: on Windows, text mode writes CRLF, and
        # ncnn's .param parser handles the array parameters with its own
        # scanning rather than a whitespace-tolerant scanf. The file also
        # stops being byte-comparable across machines, which is how a model
        # trained elsewhere would look like a different model.
        with open(param_path, "w", newline="\n") as f:
            f.write("7767517\n")
            f.write(f"{len(self.layers)} {len(self.blobs)}\n")
            f.write("\n".join(layer.render() for layer in self.layers))
            f.write("\n")

        with open(bin_path, "wb") as f:
            for weight, bias in self.weights:
                f.write(struct.pack("<I", 0))  # plain fp32
                weight.detach().cpu().numpy().astype("<f4").tofile(f)
                bias.detach().cpu().numpy().astype("<f4").tofile(f)

    def expected_bin_size(self) -> int:
        """
        What .bin should weigh, so a loader mismatch is caught here rather than
        as garbage output on the device.
        """
        total = 0
        for weight, bias in self.weights:
            total += 4 + weight.numel() * 4 + bias.numel() * 4
        return total

    def _validate(self) -> None:
        """
        Catches the graph errors that ncnn itself will not: it happily loads a
        model whose blobs are consumed twice or produced never, and the result
        is wrong numbers rather than an error.
        """
        produced: set = set()
        consumed: dict = {}
        for layer in self.layers:
            for b in layer.bottoms:
                if b not in produced:
                    raise ValueError(
                        f"{layer.name}: reads '{b}' before anything produces it"
                    )
                consumed[b] = consumed.get(b, 0) + 1
            for t in layer.tops:
                if t in produced:
                    raise ValueError(f"{layer.name}: blob '{t}' produced twice")
                produced.add(t)

        for blob, times in consumed.items():
            if times > 1:
                raise ValueError(
                    f"blob '{blob}' feeds {times} layers directly - insert a Split"
                )

        if len(self.blobs) != len(produced):
            raise ValueError("blob bookkeeping disagrees with the emitted layers")
