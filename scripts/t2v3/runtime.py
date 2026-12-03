"""V3 adapter over the author's prefix-v2 runtime; proxy mode never feeds a query."""
from t2v2.runtime import run as prefix_run
from t3.common import context_hash
from t3.runtime import case_random_seed
from .contract import VERSION


def run(model,tokenizer,case,schedule,method,policy=None,**kwargs):
    kwargs.setdefault("random_case_seed",case_random_seed(case["case_id"],kwargs.get("baseline_seed",814)))
    row,logp,entropy=prefix_run(model,tokenizer,case,schedule,method,policy,**kwargs)
    row.update(schema_version=VERSION,training_reward_is_EM=False,
               context_hash=context_hash(case["prefix_ids"]),
               random_case_seed=row["baseline_seed"] if method=="random" else None)
    return row,logp,entropy


class Backend:
    """Injection interface for T1's already-loaded, asset-verified frozen model."""
    def __init__(self,model,tokenizer,identity,forward_fn=None):
        self.model,self.tokenizer=model,tokenizer
        self.identity={**identity,"environment_contract":"prefix-freeze-no-query-eviction-v3"}
        self.forward_fn=forward_fn

    def run(self,*args,**kwargs):
        return run(self.model,self.tokenizer,*args,forward_fn=self.forward_fn,**kwargs)
