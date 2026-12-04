import torch
import torch.nn as nn
import torch.nn.functional as F

class KV_cache:
    def __init__(self,n_layers):
        self.k = [None] * n_layers
        self.v = [None] * n_layers 
    @property
    def len(self):
        return 0 if self.k[0] is None else self.k[0].size(2)
    
    def append(self, layer, k_new, v_new):
        if self.k[layer] is None:
            self.k[layer] = k_new
            self.v[layer] = v_new
        else:
            self.k[layer]= torch.cat([self.k[layer],k_new],dim=2)
            self.v[layer]= torch.cat([self.v[layer],v_new], dim=2)
        return self.k[layer], self.v[layer]

def repeat_kv(x,n):
     # to make sure the kv cache is repeated for each query head, since 7 query heads share each kv head : 2- 14 in kv 
    return x if n==1 else x.repeat_interleave(n,dim=1)

def causal_mask(t,s, device):
    # t: number of new tokens porocessing right now 
    # s: number of tokens that attention can look  at total 
    
    # prefill : t=n,s=n 
    # decoder: t=1,s=n   
    cache_len = s-t
    return torch.tril(torch.ones((t,s),dtype=torch.bool,device=device),diagonal=cache_len)