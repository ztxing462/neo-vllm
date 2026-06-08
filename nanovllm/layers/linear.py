import torch
from torch import nn
import torch.distributed as dist

from nanovllm.quantization import LinearMethodBase, UnquantizedLinearMethod


def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        tp_dim: int | None = None,
        quant_method: LinearMethodBase | None = None,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.quant_method = quant_method or UnquantizedLinearMethod()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _get_named_tensor(self, name: str):
        return getattr(self, name, None)

    def _copy_into_tensor(self, name: str, loaded_weight: torch.Tensor):
        target = self._get_named_tensor(name)
        if target is None:
            return False
        target.data.copy_(loaded_weight.to(device=target.device, dtype=target.dtype))
        return True

    def load_tensor(self, name: str, loaded_weight: torch.Tensor, shard_id=None):
        if self.quant_method.load_named_tensor(self, name, loaded_weight, shard_id=shard_id):
            return True
        return False


class ReplicatedLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        quant_method: LinearMethodBase | None = None,
    ):
        super().__init__(input_size, output_size, quant_method=quant_method)
        self.quant_method.create_weights(self, self.input_size, self.output_size, bias=bias)
        if isinstance(getattr(self, "weight", None), nn.Parameter):
            self.weight.weight_loader = self.weight_loader
        if isinstance(getattr(self, "bias", None), nn.Parameter):
            self.bias.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        loaded_weight = self.quant_method.process_loaded_weight(self, param_name=param_name(param, self), loaded_weight=loaded_weight)
        param.data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))

    def load_tensor(self, name: str, loaded_weight: torch.Tensor, shard_id=None):
        if super().load_tensor(name, loaded_weight, shard_id=shard_id):
            return True
        if shard_id is not None:
            return False
        return self._copy_into_tensor(name, loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x)


class ColumnParallelLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        quant_method: LinearMethodBase | None = None,
    ):
        super().__init__(input_size, output_size, 0, quant_method=quant_method)
        self.input_size_per_partition = input_size
        self.output_size_per_partition = divide(output_size, self.tp_size)

        self.quant_method.create_weights(
            self,
            self.input_size,
            self.output_size_per_partition,
            bias=bias,
        )
        if isinstance(getattr(self, "weight", None), nn.Parameter):
            self.weight.weight_loader = self.weight_loader
        if isinstance(getattr(self, "bias", None), nn.Parameter):
            self.bias.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        loaded_weight = self.quant_method.process_loaded_weight(self, param_name=param_name(param, self), loaded_weight=loaded_weight)
        param_data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))

    def load_tensor(self, name: str, loaded_weight: torch.Tensor, shard_id=None):
        if super().load_tensor(name, loaded_weight, shard_id=shard_id):
            return True
        if shard_id is not None:
            return False
        target = self._get_named_tensor(name)
        if target is None:
            return False
        if loaded_weight.ndim == 0:
            target.data.copy_(loaded_weight.to(device=target.device, dtype=target.dtype))
            return True
        shard_size = target.data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        target.data.copy_(loaded_weight.to(device=target.device, dtype=target.dtype))
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x)


class MergedColumnParallelLinear(ColumnParallelLinear):

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
        quant_method: LinearMethodBase | None = None,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias=bias, quant_method=quant_method)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        loaded_weight = self.quant_method.process_loaded_weight(self, param_name=param_name(param, self), loaded_weight=loaded_weight)
        param_data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))

    def load_tensor(self, name: str, loaded_weight: torch.Tensor, shard_id=None):
        if super().load_tensor(name, loaded_weight, shard_id=shard_id):
            return True
        if shard_id is None:
            return False
        target = self._get_named_tensor(name)
        if target is None:
            return False
        if loaded_weight.ndim == 0:
            return False
        shard_offset = sum(self.output_sizes[: int(shard_id)]) // self.tp_size
        shard_size = self.output_sizes[int(shard_id)] // self.tp_size
        target_view = target.data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        target_view.copy_(loaded_weight.to(device=target.device, dtype=target.dtype))
        return True


class QKVParallelLinear(ColumnParallelLinear):

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
        quant_method: LinearMethodBase | None = None,
    ):
        self.head_size = head_size
        self.total_num_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads or total_num_heads
        tp_size = dist.get_world_size()
        self.num_heads = divide(self.total_num_heads, tp_size)
        self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
        input_size = hidden_size
        output_size = (self.total_num_heads + 2 * self.total_num_kv_heads) * self.head_size
        super().__init__(input_size, output_size, bias, quant_method=quant_method)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        loaded_weight = self.quant_method.process_loaded_weight(self, param_name=param_name(param, self), loaded_weight=loaded_weight)
        param_data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))

    def load_tensor(self, name: str, loaded_weight: torch.Tensor, shard_id=None):
        if super().load_tensor(name, loaded_weight, shard_id=shard_id):
            return True
        if shard_id is None:
            return False
        target = self._get_named_tensor(name)
        if target is None:
            return False
        assert shard_id in ["q", "k", "v"]
        if loaded_weight.ndim == 0:
            return False
        if shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        target_view = target.data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        target_view.copy_(loaded_weight.to(device=target.device, dtype=target.dtype))
        return True


class RowParallelLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        quant_method: LinearMethodBase | None = None,
    ):
        super().__init__(input_size, output_size, 1, quant_method=quant_method)
        self.input_size_per_partition = divide(input_size, self.tp_size)
        self.output_size_per_partition = output_size

        self.quant_method.create_weights(
            self,
            self.input_size_per_partition,
            self.output_size,
            bias=bias,
        )
        if isinstance(getattr(self, "weight", None), nn.Parameter):
            self.weight.weight_loader = self.weight_loader
        if isinstance(getattr(self, "bias", None), nn.Parameter):
            self.bias.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        loaded_weight = self.quant_method.process_loaded_weight(self, param_name=param_name(param, self), loaded_weight=loaded_weight)
        param_data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))

    def load_tensor(self, name: str, loaded_weight: torch.Tensor, shard_id=None):
        if super().load_tensor(name, loaded_weight, shard_id=shard_id):
            return True
        if shard_id is not None:
            return False
        target = self._get_named_tensor(name)
        if target is None:
            return False
        if name == "weight" and loaded_weight.ndim > 0:
            shard_size = target.data.size(self.tp_dim)
            start_idx = self.tp_rank * shard_size
            loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        target.data.copy_(loaded_weight.to(device=target.device, dtype=target.dtype))
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.quant_method.apply(self, x, bias=self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y


def param_name(param: nn.Parameter, module: nn.Module) -> str:
    if param is getattr(module, "weight", None):
        return "weight"
    if param is getattr(module, "bias", None):
        return "bias"
    return "parameter"
