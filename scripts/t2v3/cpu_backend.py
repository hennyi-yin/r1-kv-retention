"""CPU tensor/feature plumbing fixture. No Qwen inference or research EM claims."""
from types import SimpleNamespace
import torch
from .runtime import Backend


class FixtureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.zeros(1),requires_grad=False)
        self.generation_config=SimpleNamespace(eos_token_id=[9])


class FixtureCache:
    def __init__(self):
        self.layers=[SimpleNamespace(keys=torch.empty(1,1,0,128),values=torch.empty(1,1,0,128)) for _ in range(15)]


def fixture_forward(model,ids,cache,old_positions,new_positions):
    # Deterministic vectors computed from visible token IDs only, never from reward labels.
    frequencies=torch.arange(1,129).float()[None,:]/128
    values=torch.sin(ids.float()[:,None]*frequencies*.013)[None,None]
    keys=torch.cos(ids.float()[:,None]*frequencies*.017)[None,None]
    for layer in cache.layers:
        layer.keys=torch.cat([layer.keys,keys],dim=2)
        layer.values=torch.cat([layer.values,values],dim=2)
    logits=torch.zeros(1,len(ids),10);logits[0,-1,9]=1
    return SimpleNamespace(logits=logits),torch.cat([old_positions,new_positions])


class CPUFixture(Backend):
    def __init__(self,tokenizer):
        super().__init__(FixtureModel().eval(),tokenizer,{"backend":"CPU_TENSOR_FIXTURE_NOT_LLM",
                         "precision":"fp32","mock_NOT_LLM":True},fixture_forward)

    def run(self,*args,**kwargs):
        return super().run(*args,cache_factory=FixtureCache,**kwargs)
