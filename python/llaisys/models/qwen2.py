from typing import Sequence
<<<<<<< HEAD
from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType

from pathlib import Path
import safetensors


class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        # TODO: Implement model constructor

        model_path = Path(model_path)

        for file in sorted(model_path.glob("*.safetensors")):
            data_ = safetensors.safe_open(file, framework="numpy", device="cpu")
            for name_ in data_.keys():
                ## TODO: load the model weights
                pass
=======
from pathlib import Path
import json
import ctypes
import re

import numpy as np
import safetensors

from ..libllaisys import LIB_LLAISYS, DeviceType
from ..libllaisys.llaisys_types import (
    llaisysDataType_t,
    llaisysDeviceType_t,
    DataType,
)

# 可选：bf16 在 numpy 里通常来自 ml_dtypes
try:
    import ml_dtypes
    _bf16_type = ml_dtypes.bfloat16
except Exception:
    _bf16_type = None


# ---------------- dtype 映射 ----------------
def _np_dtype_to_llaisys(dtype: np.dtype):
    dt = np.dtype(dtype)

    if dt == np.float32:
        return llaisysDataType_t(int(DataType.F32))
    if dt == np.float16:
        return llaisysDataType_t(int(DataType.F16))

    if _bf16_type is not None and dt == np.dtype(_bf16_type):
        return llaisysDataType_t(int(DataType.BF16))

    if dt == np.int64:
        return llaisysDataType_t(int(DataType.I64))

    raise TypeError(f"Unsupported numpy dtype for llaisys: {dt}")


# ---------------- name 解析 ----------------
_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.*)$")


def _parse_layer(name: str):
    m = _LAYER_RE.match(name)
    if not m:
        return None, None
    return int(m.group(1)), m.group(2)


# ---------------- numpy -> llaisysTensor_t ----------------
def make_tensor_from_numpy(arr: np.ndarray, device: DeviceType, device_id: int = 0):
    """
    numpy -> llaisysTensor_t
    注意：arr 必须是 contiguous，否则 tensorLoad 会把“视图”当连续内存拷贝导致错误。
    """
    arr = np.ascontiguousarray(arr)
    dtype = _np_dtype_to_llaisys(arr.dtype)

    shape = (ctypes.c_size_t * arr.ndim)(*arr.shape)
    dev_type = llaisysDeviceType_t(int(device.value))

    t = LIB_LLAISYS.tensorCreate(
        shape,
        ctypes.c_size_t(arr.ndim),
        dtype,
        dev_type,
        ctypes.c_int(device_id),
    )
    if not t:
        raise RuntimeError("tensorCreate failed")

    LIB_LLAISYS.tensorLoad(t, ctypes.c_void_p(arr.ctypes.data))
    return t


# ---------------- C Weights struct ----------------
# C 里 llaisysTensor_t = struct LlaisysTensor*，python 侧就是一个 void* handle
llaisysTensor_t = ctypes.c_void_p


class Weights(ctypes.Structure):
    _fields_ = [
        ("in_embed", llaisysTensor_t),
        ("out_embed", llaisysTensor_t),
        ("out_norm_w", llaisysTensor_t),

        ("attn_norm_w", ctypes.POINTER(llaisysTensor_t)),
        ("attn_q_w", ctypes.POINTER(llaisysTensor_t)),
        ("attn_q_b", ctypes.POINTER(llaisysTensor_t)),
        ("attn_k_w", ctypes.POINTER(llaisysTensor_t)),
        ("attn_k_b", ctypes.POINTER(llaisysTensor_t)),
        ("attn_v_w", ctypes.POINTER(llaisysTensor_t)),
        ("attn_v_b", ctypes.POINTER(llaisysTensor_t)),
        ("attn_o_w", ctypes.POINTER(llaisysTensor_t)),

        ("mlp_norm_w", ctypes.POINTER(llaisysTensor_t)),
        ("mlp_gate_w", ctypes.POINTER(llaisysTensor_t)),
        ("mlp_up_w", ctypes.POINTER(llaisysTensor_t)),
        ("mlp_down_w", ctypes.POINTER(llaisysTensor_t)),
    ]


# ---------------- config.json -> meta ----------------
def load_meta(model_path: Path):
    cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    gen_cfg_path = model_path / "generation_config.json"
    gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8")) if gen_cfg_path.exists() else {}

    nlayer = cfg["num_hidden_layers"]
    hs = cfg["hidden_size"]
    nh = cfg["num_attention_heads"]
    nkvh = cfg.get("num_key_value_heads", nh)
    di = cfg["intermediate_size"]
    maxseq = cfg.get("max_position_embeddings", 2048)
    voc = cfg["vocab_size"]
    epsilon = cfg.get("rms_norm_eps", 1e-6)
    theta = cfg.get("rope_theta", 10000.0)

    eos = gen_cfg.get("eos_token_id", cfg.get("eos_token_id", None))
    if isinstance(eos, list):
        end_token = int(eos[0])
    else:
        end_token = int(eos)

    dh = hs // nh

    return dict(
        nlayer=nlayer, hs=hs, nh=nh, nkvh=nkvh, dh=dh, di=di,
        maxseq=maxseq, voc=voc, epsilon=epsilon, theta=theta,
        end_token=end_token
    )


# ---------------- Qwen2 Model ----------------
class Qwen2:
    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        model_path = Path(model_path)
        self.device = device
        meta = load_meta(model_path)
        self.end_token = meta["end_token"]
        self._owned_tensors = []

        # ---- 绑定 C API 的签名（只要绑一次也行，这里放在 init 里更直观）----
        class Meta(ctypes.Structure):
            _fields_ = [
                ("dtype", llaisysDataType_t),
                ("nlayer", ctypes.c_size_t),
                ("hs", ctypes.c_size_t),
                ("nh", ctypes.c_size_t),
                ("nkvh", ctypes.c_size_t),
                ("dh", ctypes.c_size_t),
                ("di", ctypes.c_size_t),
                ("maxseq", ctypes.c_size_t),
                ("voc", ctypes.c_size_t),
                ("epsilon", ctypes.c_float),
                ("theta", ctypes.c_float),
                ("end_token", ctypes.c_int64),
            ]

        meta_c = Meta(
            llaisysDataType_t(int(DataType.BF16)),
            meta["nlayer"], meta["hs"], meta["nh"], meta["nkvh"], meta["dh"], meta["di"],
            meta["maxseq"], meta["voc"],
            float(meta["epsilon"]), float(meta["theta"]),
            int(meta["end_token"]),
        )

        LIB_LLAISYS.llaisysQwen2ModelCreate.restype = ctypes.c_void_p
        LIB_LLAISYS.llaisysQwen2ModelCreate.argtypes = [
            ctypes.POINTER(Meta),
            ctypes.c_int,                  # device enum
            ctypes.POINTER(ctypes.c_int),  # device_ids
            ctypes.c_int,                  # ndevice
        ]

        LIB_LLAISYS.llaisysQwen2ModelDestroy.restype = None
        LIB_LLAISYS.llaisysQwen2ModelDestroy.argtypes = [ctypes.c_void_p]

        # weights: 直接返回 Weights*
        LIB_LLAISYS.llaisysQwen2ModelWeights.restype = ctypes.POINTER(Weights)
        LIB_LLAISYS.llaisysQwen2ModelWeights.argtypes = [ctypes.c_void_p]

        LIB_LLAISYS.llaisysQwen2ModelInfer.restype = ctypes.c_int64
        LIB_LLAISYS.llaisysQwen2ModelInfer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t
        ]

        # ---- 创建 model handle ----
        dev_ids = (ctypes.c_int * 1)(0)
        self.model = ctypes.c_void_p(
            LIB_LLAISYS.llaisysQwen2ModelCreate(ctypes.byref(meta_c), int(device.value), dev_ids, 1)
        )
        if not self.model:
            raise RuntimeError("llaisysQwen2ModelCreate failed")

        # ---- 取 weights 指针 ----
        self.weights_p = LIB_LLAISYS.llaisysQwen2ModelWeights(self.model)
        if not self.weights_p:
            raise RuntimeError("llaisysQwen2ModelWeights returned NULL")

        # ---- 加载 safetensors ----
        for file in sorted(model_path.glob("*.safetensors")):
            data_ = safetensors.safe_open(file, framework="numpy", device="cpu")
            for name_ in data_.keys():
                arr = data_.get_tensor(name_)

                t = make_tensor_from_numpy(arr, device)
                self._owned_tensors.append(t)

                self._assign_weight(self.weights_p, meta["nlayer"], name_, t)

        # ---- 简单完整性检查（可保留）----
        w = self.weights_p.contents
        assert w.in_embed and w.out_embed and w.out_norm_w, "Global weights missing"
        for i in range(meta["nlayer"]):
            assert w.attn_norm_w[i]
            assert w.attn_q_w[i] and w.attn_k_w[i] and w.attn_v_w[i]
            assert w.attn_o_w[i]
            assert w.mlp_norm_w[i]
            assert w.mlp_gate_w[i] and w.mlp_up_w[i] and w.mlp_down_w[i]

    def __del__(self):
        # 更安全：先销毁 model（它内部可能还持有 weights 指针），再释放你创建的 tensor
        if hasattr(self, "model") and self.model:
            try:
                LIB_LLAISYS.llaisysQwen2ModelDestroy(self.model)
            except Exception:
                pass
            self.model = None

        if hasattr(self, "_owned_tensors"):
            for t in self._owned_tensors:
                if t:
                    try:
                        LIB_LLAISYS.tensorDestroy(t)
                    except Exception:
                        pass
            self._owned_tensors = []

    def _assign_weight(self, weights_p, nlayer: int, name: str, tensor_handle):
        w = weights_p.contents

        # ---- 全局权重 ----
        if name == "model.embed_tokens.weight":
            w.in_embed = tensor_handle
            return
        if name == "lm_head.weight":
            w.out_embed = tensor_handle
            return
        if name == "model.norm.weight":
            w.out_norm_w = tensor_handle
            return

        # ---- 每层权重 ----
        layer_id, suffix = _parse_layer(name)
        if layer_id is None:
            return
        if not (0 <= layer_id < nlayer):
            raise ValueError(f"Bad layer id parsed from {name}")

        if suffix == "input_layernorm.weight":
            w.attn_norm_w[layer_id] = tensor_handle
            return

        if suffix == "self_attn.q_proj.weight":
            w.attn_q_w[layer_id] = tensor_handle
            return
        if suffix == "self_attn.q_proj.bias":
            w.attn_q_b[layer_id] = tensor_handle
            return

        if suffix == "self_attn.k_proj.weight":
            w.attn_k_w[layer_id] = tensor_handle
            return
        if suffix == "self_attn.k_proj.bias":
            w.attn_k_b[layer_id] = tensor_handle
            return

        if suffix == "self_attn.v_proj.weight":
            w.attn_v_w[layer_id] = tensor_handle
            return
        if suffix == "self_attn.v_proj.bias":
            w.attn_v_b[layer_id] = tensor_handle
            return

        if suffix == "self_attn.o_proj.weight":
            w.attn_o_w[layer_id] = tensor_handle
            return

        if suffix == "post_attention_layernorm.weight":
            w.mlp_norm_w[layer_id] = tensor_handle
            return

        if suffix == "mlp.gate_proj.weight":
            w.mlp_gate_w[layer_id] = tensor_handle
            return
        if suffix == "mlp.up_proj.weight":
            w.mlp_up_w[layer_id] = tensor_handle
            return
        if suffix == "mlp.down_proj.weight":
            w.mlp_down_w[layer_id] = tensor_handle
            return

        return

    def _infer_next(self, tokens: Sequence[int]) -> int:
        arr = (ctypes.c_int64 * len(tokens))(*map(int, tokens))
        return int(LIB_LLAISYS.llaisysQwen2ModelInfer(self.model, arr, len(tokens)))
>>>>>>> 2901baa (init: upload code without model weights)

    def generate(
        self,
        inputs: Sequence[int],
<<<<<<< HEAD
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):

        # TODO: Implement generate function

        return []
=======
        max_new_tokens: int = 128,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ):
        # test 模式：top_k=1, top_p=1, temperature=1 -> greedy
        out = list(map(int, inputs))

        # prefill
        next_tok = self._infer_next(out)
        out.append(next_tok)
        if next_tok == self.end_token:
            return out

        # decode (KV cache 假设在 C 侧维护)
        for _ in range(max_new_tokens - 1):
            next_tok = self._infer_next([out[-1]])
            out.append(next_tok)
            if next_tok == self.end_token:
                break

        return out
>>>>>>> 2901baa (init: upload code without model weights)
