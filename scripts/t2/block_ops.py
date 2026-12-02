"""Vectorized original-position block reductions; no query or scoring metadata."""
from dataclasses import dataclass
import torch


@dataclass
class BlockLayout:
    ids: torch.Tensor
    inverse: torch.Tensor
    counts: torch.Tensor
    protected: torch.Tensor
    mean_positions: torch.Tensor
    newest: int

    @property
    def eligible(self):
        return (~self.protected).nonzero().flatten()


def block_layout(positions):
    if positions.ndim != 1 or positions.dtype != torch.long or not len(positions):
        raise ValueError("Nonempty one-dimensional int64 logical positions required")
    if bool((positions < 0).any()) or (len(positions)>1 and not bool((positions[1:]>positions[:-1]).all())):
        raise ValueError("Logical positions must be nonnegative and strictly increasing")
    ids,inverse,counts=torch.unique(positions//16,sorted=True,return_inverse=True,return_counts=True)
    newest=int(positions[-1])
    flags=((positions<8)|(positions>=newest-47)).long()
    protected=torch.zeros(len(ids),device=positions.device,dtype=torch.long).index_add_(0,inverse,flags)>0
    means=torch.zeros(len(ids),device=positions.device).index_add_(0,inverse,positions.float())/counts
    return BlockLayout(ids,inverse,counts,protected,means,newest)


def segment_mean(values,layout):
    if values.ndim<1 or len(values)!=len(layout.inverse):
        raise ValueError("One vector per resident token required")
    flat=values.float().reshape(len(values),-1)
    result=torch.zeros(len(layout.ids),flat.shape[1],device=flat.device).index_add_(0,layout.inverse,flat)
    result=result/layout.counts[:,None]
    return result.reshape((len(layout.ids),)+values.shape[1:])


def segment_max(values,layout):
    if values.ndim!=2 or len(values)!=len(layout.inverse):
        raise ValueError("Expected [resident_tokens,channels]")
    result=torch.full((len(layout.ids),values.shape[1]),-torch.inf,device=values.device)
    result.scatter_reduce_(0,layout.inverse[:,None].expand_as(values),values.float(),reduce="amax",include_self=True)
    return result


def block_rms(tensor,layout):
    if tensor.ndim!=4 or tensor.shape[2]!=len(layout.inverse):
        raise ValueError("Expected cached [batch,heads,resident_tokens,channels]")
    return segment_mean(tensor.detach().float().square().mean(dim=(0,1,3)).sqrt(),layout)


def legacy_features(cache,positions,capacity,delta,layout=None):
    """The published v2 raw feature order, using O(TD) segment reductions."""
    layout=layout or block_layout(positions)
    with torch.no_grad():
        keys=block_rms(cache.layers[-1].keys,layout)
        values=block_rms(cache.layers[-1].values,layout)
        ones=torch.ones(len(layout.ids),device=positions.device)
        return torch.stack([layout.mean_positions/max(layout.newest,1),keys/10,values/10,
            ones*len(positions)/1024,ones*capacity/1024,ones*delta/1024,
            layout.counts.float()/16,layout.ids.float()/128,ones],dim=1)
