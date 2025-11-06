from typing import Any
from .view_sampler import ViewSampler
from .view_sampler_rank import ViewSamplerRank, ViewSamplerRankCfg

VIEW_SAMPLERS: dict[str, ViewSampler[Any]] = {
    "rank": ViewSamplerRank,
}

ViewSamplerCfg = (
    ViewSamplerRankCfg
)

def get_view_sampler(
    cfg: ViewSamplerCfg,
) -> ViewSampler[Any]:
    return VIEW_SAMPLERS[cfg.name](
        cfg
    )
