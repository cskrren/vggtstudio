from abc import ABC, abstractmethod
from typing import Generic, TypeVar
import torch
from jaxtyping import Float, Int64
from torch import Tensor
T = TypeVar("T")


class ViewSampler(ABC, Generic[T]):
    cfg: T

    def __init__(
        self,
        cfg: T,
    ) -> None:
        self.cfg = cfg

    @abstractmethod
    def sample(
        self,
        scene: str,
        extrinsics: Float[Tensor, "view 4 4"],
        intrinsics: Float[Tensor, "view 3 3"],
    ) -> Int64[Tensor, " sampled_view"]:
        pass

