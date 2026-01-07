import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """
    Meccanismo di Multi-Head Attention con Causal Mask.
    Permette al modello di prestare attenzione a parti diverse della sequenza in parallelo.
    """
    def __init__(
        self, d_in, d_out, context_length, num_heads, mha_dropout=0.1, qkv_bias=False
    ):
        super().__init__()
        assert (d_out % num_heads) == 0, "d_out must be divisble by num_heads"

        self.num_heads = num_heads
        self.d_out = d_out
        self.head_dim = d_out // num_heads # Dimensione di ogni singola "testa"

        # Trasformazioni lineari per ottenere Query, Key e Value
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Proiezione finale per unire le teste
        self.out_proj = nn.Linear(d_out, d_out)

        self.dropout = nn.Dropout(mha_dropout)

        # MASCHERA CAUSALE: Impedisce al modello di guardare i token futuri.
        # Crea una matrice triangolare superiore di 1 che verrà usata per "oscurare" il futuro.
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, _ = x.shape

        # 1. Calcoliamo Q, K, V
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # 2. Reshape per dividere in più teste (Multi-head split)
        # (Batch, Tokens, Dim) -> (Batch, Tokens, Heads, Head_Dim) -> (Batch, Heads, Tokens, Head_Dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(
            1, 2
        )
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(
            1, 2
        )

        # 3. Calcolo dell'Attenzione OTTIMIZZATO (Flash Attention / SDPA)
        # Invece di calcolare manualmente score e maschera, usiamo la funzione nativa di PyTorch.
        # Questa funzione è MOLTO più veloce sulle GPU moderne (RTX 4070) perché usa kernel pre-compilati.
        context_vec = torch.nn.functional.scaled_dot_product_attention(
            queries, 
            keys, 
            values, 
            attn_mask=None,             # None perché usiamo is_causal=True
            dropout_p=self.dropout.p if self.training else 0, 
            is_causal=True              # Applica automaticamente la maschera triangolare superiore
        )

        # 4. Riuniamo le teste (Concatenate)
        context_vec = context_vec.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)

        # 5. Proiezione finale
        context_vec = self.out_proj(context_vec)

        return context_vec
