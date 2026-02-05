from .runtime import RuntimeAPI
from .libllaisys import DeviceType
from .libllaisys import DataType
from .libllaisys import MemcpyKind
from .libllaisys import llaisysStream_t as Stream
from .tensor import Tensor
from .ops import Ops
<<<<<<< HEAD
from . import models
from .models import *
=======

# 说明：算子/张量相关的单元测试不应该被“模型推理依赖”阻塞。
# qwen2 模型会依赖 safetensors / transformers 等三方包；在只跑作业算子测试时，
# 这些依赖可能未安装。这里做成可选导入，让基础功能（Tensor/Ops）始终可用。
try:
    from . import models
    from .models import *
except ModuleNotFoundError:
    models = None
>>>>>>> 2901baa (init: upload code without model weights)

__all__ = [
    "RuntimeAPI",
    "DeviceType",
    "DataType",
    "MemcpyKind",
    "Stream",
    "Tensor",
    "Ops",
<<<<<<< HEAD
    "models",
]
=======
]

if models is not None:
    __all__.append("models")
>>>>>>> 2901baa (init: upload code without model weights)
