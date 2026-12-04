import json
from dataclasses import dataclass

@dataclass
class Config:
    hidden: int        
    layers: int        
    heads: int         
    kv_heads: int      
    inter: int         
    vocab: int         
    eps: float         
    rope_theta: float  
    tie: bool 
    max_seq_len: int         

    @property
    def head_dim(self):                 # 896 // 14 = 64 (not in Qwen2's config)
        return self.hidden // self.heads

    def display(self):
        print(f"hidden: {self.hidden}")
        print(f"layers: {self.layers}")
        print(f"heads: {self.heads}")
        print(f"kv_heads: {self.kv_heads}")
        print(f"inter: {self.inter}")
        print(f"vocab: {self.vocab}")
        print(f"eps: {self.eps}")
        print(f"rope_theta: {self.rope_theta}")
        print(f"tie: {self.tie}")
        print(f"max_seq_len: {self.max_seq_len}")

    @classmethod
    def load(cls, path):
        c = json.load(open(f"{path}/config.json"))
        return cls(c["hidden_size"], c["num_hidden_layers"],
                   c["num_attention_heads"], c["num_key_value_heads"],
                   c["intermediate_size"], c["vocab_size"],
                   c["rms_norm_eps"], c["rope_theta"],
                   c.get("tie_word_embeddings", False), c["max_position_embeddings"])

if __name__ == "__main__":
    config = Config.load("models/qwen2.5-0.5b")
    config.display()