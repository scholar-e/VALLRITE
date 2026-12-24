"""Port of FLARE's lip reader with the Transformer decoder (github.com/jxzhanggg/FLARE, MIT; arXiv 2610.19559).

A third lip-reading model: ConvNeXt frontend, conformer with rotary positions, grouped-query attention and SwiGLU, and a
6-layer attention decoder over 1,000 word pieces. It was trained on face and lip video together; only the lip stream is
ported and the face features are zero, as the authors' code does when there is no face video. There is no CTC head, so
``ctc_lo`` is a stand-in with uniform output and the beam must run with CTC weight 0.

The published file pickles fairseq tokenizer objects. ``python -m VisualPhoneme.flare_encoder SOURCE.pt OUTPUT_DIR`` reads
it with weights_only and empty stand-ins for those classes and writes model.pth (the ported tensors) and units.txt in the
layout of the other models: unit 0 is never produced (here <s>, there the CTC blank), the last is the start/end mark.
"""
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from VisualPhoneme.autoavsr_decoding import AutoAvsrDecoder

WIDTH, HEADS, KV_HEADS = 768, 12, 2
DIMS, KERNELS = (96, 192, 384, 768), (7, 7, 5, 3)


class ChannelNorm(nn.LayerNorm):
    """LayerNorm over dimension 1."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class Block(nn.Module):
    def __init__(self, width: int, kernel: int):
        super().__init__()
        self.dwconv = nn.Conv2d(width, width, kernel, padding=kernel // 2, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1, self.pwconv2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        self.gamma = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(self.dwconv(x).movedim(1, -1))
        return x + (self.gamma * self.pwconv2(F.gelu(self.pwconv1(y)))).movedim(-1, 1)


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, DIMS[0], (5, 4, 4), (1, 4, 4), (2, 0, 0), bias=False),
                                  ChannelNorm(DIMS[0], eps=1e-6))
        self.downsample_layers = nn.ModuleList([nn.Identity()] + [
            nn.Sequential(ChannelNorm(DIMS[i], eps=1e-6), nn.Conv2d(DIMS[i], DIMS[i + 1], 2, 2, padding=int(i == 1)))
            for i in range(3)])
        self.stages = nn.ModuleList(nn.Sequential(Block(d, k), Block(d, k)) for d, k in zip(DIMS, KERNELS))
        self.norm = nn.LayerNorm(DIMS[-1], eps=1e-6)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """[batch, time, 1, height, width] -> [batch, time, 768]"""
        x = self.stem(video.transpose(1, 2)).transpose(1, 2)
        batch, steps = x.shape[:2]
        x = x.flatten(0, 1)
        for i, stage in enumerate(self.stages):
            x = stage(self.downsample_layers[i](x))
        return self.norm(x.mean((-2, -1))).view(batch, steps, -1)


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj = (nn.Linear(WIDTH, 4 * WIDTH, bias=False) for _ in range(2))
        self.down_proj = nn.Linear(4 * WIDTH, WIDTH, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def rotate(x: torch.Tensor) -> torch.Tensor:
    """Rotary positions (base 1e6) for [batch, heads, time, head width]."""
    half = x.shape[-1] // 2
    angles = torch.outer(torch.arange(x.shape[2], device=x.device).float(),
                         1e6 ** (-torch.arange(half, device=x.device).float() / half)).repeat(1, 2)
    return x * angles.cos() + torch.cat((-x[..., half:], x[..., :half]), -1) * angles.sin()


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        head = WIDTH // HEADS
        self.q_proj = nn.Linear(WIDTH, WIDTH)
        self.k_proj, self.v_proj = nn.Linear(WIDTH, KV_HEADS * head), nn.Linear(WIDTH, KV_HEADS * head)
        self.o_proj = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = (p(x).unflatten(-1, (-1, WIDTH // HEADS)).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj))
        k, v = (t.repeat_interleave(HEADS // KV_HEADS, 1) for t in (rotate(k), v))
        return self.o_proj(F.scaled_dot_product_attention(rotate(q), k, v).transpose(1, 2).flatten(2))


class Convolution(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(WIDTH, eps=1e-6), nn.RMSNorm(WIDTH, eps=1e-6)
        self.linear1, self.linear2 = nn.Linear(WIDTH, 2 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.depthwise = nn.Conv1d(WIDTH, WIDTH, 15, padding=7, groups=WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(F.glu(self.linear1(self.norm1(x)), -1).transpose(1, 2)).transpose(1, 2)
        return self.linear2(F.silu(self.norm2(x)))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp1, self.self_attn, self.conv, self.mlp2 = SwiGLU(), Attention(), Convolution(), SwiGLU()
        for name in ("input_layernorm1", "input_layernorm2", "input_layernorm3", "post_layernorm"):
            setattr(self, name, nn.RMSNorm(WIDTH, eps=1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.mlp1(self.input_layernorm1(x))
        x = x + self.self_attn(self.input_layernorm2(x))
        x = x + self.conv(x)
        return self.post_layernorm(x + 0.5 * self.mlp2(self.input_layernorm3(x)))


class FlareEncoder(nn.Module):
    def __init__(self, layers: int):
        super().__init__()
        self.frontend, self.proj = Frontend(), nn.Linear(DIMS[-1], WIDTH)
        self.layer_norm, self.post_extract_proj = nn.LayerNorm(3 * WIDTH), nn.Linear(3 * WIDTH, WIDTH)
        self.layers = nn.ModuleList(Layer() for _ in range(layers))

    def forward(self, video: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if (lengths != video.shape[1]).any():
            raise ValueError("clips of one batch must have equal length (no padding mask is ported)")
        with torch.autocast(video.device.type, enabled=False):
            lip = self.proj(self.frontend(video.float()))
            x = torch.cat((torch.zeros_like(lip), torch.zeros_like(lip), lip), -1)  # audio, face, lip
            x = self.post_extract_proj(self.layer_norm(x))
            for layer in self.layers:
                x = layer(x)
            return x


class UniformCtc(nn.Module):
    def __init__(self, vocabulary: int):
        super().__init__()
        self.vocabulary = vocabulary

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_zeros(*x.shape[:-1], self.vocabulary)


class FlareJoint(nn.Module):
    def __init__(self, layers: int, vocabulary: int):
        super().__init__()
        self.encoder, self.ctc_lo = FlareEncoder(layers), UniformCtc(vocabulary)


class FairseqPositions(nn.Module):
    """fairseq's sinusoids: all sines then all cosines, first position 2, embeddings not scaled."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        frequency = torch.exp(torch.arange(half, device=x.device).float() * -(math.log(10000.0) / (half - 1)))
        angles = torch.outer(torch.arange(2, 2 + x.shape[1], device=x.device).float(), frequency)
        return x + torch.cat((angles.sin(), angles.cos()), -1).to(x.dtype)


def load_flare_joint(checkpoint: Path) -> tuple[FlareJoint, AutoAvsrDecoder]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    vocabulary = len(state["decoder.output_layer.weight"])
    count = lambda name: 1 + max(int(key.split(".")[2]) for key in state if key.startswith(name))
    model = FlareJoint(count("encoder.layers."), vocabulary)
    model.load_state_dict({k: v for k, v in state.items() if k.startswith("encoder.")}, strict=True)
    decoder = AutoAvsrDecoder(vocabulary, WIDTH, 4, 4 * WIDTH, count("decoder.decoders."))
    decoder.embed[1] = FairseqPositions()
    for module in decoder.modules():
        if isinstance(module, nn.LayerNorm):
            module.eps = 1e-5
    decoder.load_state_dict({k.removeprefix("decoder."): v for k, v in state.items() if k.startswith("decoder.")},
                            strict=True)
    return model, decoder


def convert(source: Path, output: Path) -> None:
    class Stub:
        def __setstate__(self, state):
            self.state = state
    names = ("fairseq.data.dictionary.Dictionary", "fairseq.data.encoders.sentencepiece_bpe.SentencepieceBPE",
             "sentencepiece.SentencePieceProcessor")
    with torch.serialization.safe_globals([(type(n.rsplit(".")[-1], (Stub,), {}), n) for n in names]):
        saved = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    symbols = saved["task_state"]["target_dictionary"].state["symbols"]
    assert symbols[:4] == ["<s>", "<pad>", "</s>", "<unk>"], symbols[:4]
    order = [0, *range(4, len(symbols)), 2]  # <pad> and <unk> are dropped
    renames = [("encoder.w2v_model.feature_extractor_video_lip.resnet.frontend3D.", "encoder.frontend.stem."),
               ("encoder.w2v_model.feature_extractor_video_lip.resnet.trunk.", "encoder.frontend."),
               ("encoder.w2v_model.feature_extractor_video_lip.proj.", "encoder.proj."),
               ("encoder.w2v_model.encoder.layers.", "encoder.layers."),
               ("encoder.w2v_model.layer_norm.", "encoder.layer_norm."),
               ("encoder.w2v_model.post_extract_proj.", "encoder.post_extract_proj."),
               ("decoder.layers.", "decoder.decoders."), ("decoder.layer_norm.", "decoder.after_norm.")]
    parts = [(".conv.net.0.", ".conv.norm1."), (".conv.net.1.", ".conv.linear1."), (".conv.net.4.conv.", ".conv.depthwise."),
             (".conv.net.6.", ".conv.norm2."), (".conv.net.8.", ".conv.linear2.")]
    decoder_parts = [(".self_attn_layer_norm.", ".norm1."), (".encoder_attn_layer_norm.", ".norm2."),
                     (".final_layer_norm.", ".norm3."), (".encoder_attn.", ".src_attn."), (".out_proj.", ".linear_out."),
                     (".q_proj.", ".linear_q."), (".k_proj.", ".linear_k."), (".v_proj.", ".linear_v."),
                     (".fc1.", ".feed_forward.w_1."), (".fc2.", ".feed_forward.w_2.")]
    embedding = saved["model"]["decoder.embed_tokens.weight"][order].clone()
    state = {"decoder.embed.0.weight": embedding, "decoder.output_layer.weight": embedding,
             "decoder.output_layer.bias": torch.zeros(len(order))}
    for key, value in saved["model"].items():
        for old, new in renames:
            if key.startswith(old):
                key = new + key.removeprefix(old)
                for a, b in decoder_parts if key.startswith("decoder.") else parts:
                    key = key.replace(a, b)
                state[key] = value.clone()
                break
    output.mkdir(parents=True, exist_ok=True)
    torch.save(state, output / "model.pth")
    (output / "units.txt").write_text("".join(f"{symbols[i].upper()} {n}\n" for n, i in enumerate(order[1:-1], 1)))
    load_flare_joint(output / "model.pth")
    print(f"{len(state)} tensors, {len(order)} units; strict load passed")


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
