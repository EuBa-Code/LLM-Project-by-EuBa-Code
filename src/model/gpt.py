import torch.nn as nn
from model.blocks import TransformerBlock, LayerNorm
from dataset import TransformerEmbedding


class GPTModel(nn.Module):
    """
    Architettura GPT Decoder-only.
    È composta da uno strato di Embedding iniziale, seguito da N blocchi Transformer,
    una normalizzazione finale e una testa lineare per predire il prossimo token.
    """
    def __init__(
        self,
        vocab_size,
        emb_dim,
        max_length,
        num_heads,
        num_layers,
        shortcut_dropout,
        mha_dropout,
        emb_dropout,
        qkv_bias=False,
    ):
        super().__init__()
        # 1. Componente di Embedding (Token + Positional)
        self.tok_emb = TransformerEmbedding(
            n_vocab=vocab_size,
            max_length=max_length,
            out_dim=emb_dim,
            emb_dropout=emb_dropout,
        )

        # 2. Sequenza di blocchi Transformer (il "corpo" del modello)
        self.trf_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    emb_dim=emb_dim,
                    num_heads=num_heads,
                    mha_dropout=mha_dropout,
                    shortcut_dropout=shortcut_dropout,
                    hidden_dim=4 * emb_dim,  # Espansione standard del Transformer
                    max_length=max_length,
                    qkv_bias=qkv_bias,
                )
                for _ in range(num_layers)
            ]
        )

        # 3. Layer di normalizzazione finale
        self.final_norm = LayerNorm(emb_dim)
        
        # 4. Testa di output lineare (mappa le features ai token del vocabolario)
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)

        # --- WEIGHT TYING ---
        # Condividiamo i pesi tra l'embedding e la testa di output.
        # Questo riduce drasticamente il numero di parametri e migliora la generalizzazione.
        self.out_head.weight = self.tok_emb.token_embedding.embedding.weight 

    def forward(self, in_idx):
        # Passaggio 1: Embedding
        x = self.tok_emb(in_idx)

        # Passaggio 2: Transformer Blocks
        for block in self.trf_blocks:
            x = block(x)

        # Passaggio 3: Normalizzazione e testa finale
        x = self.final_norm(x)
        logits = self.out_head(x)
        
        return logits
