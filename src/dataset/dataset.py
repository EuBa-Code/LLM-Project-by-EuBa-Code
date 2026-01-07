import torch
from torch.utils.data import Dataset, DataLoader


class GPTDatasetV1(Dataset):
    """
    Dataset personalizzato per il training di GPT.
    Gestisce la creazione di coppie (input, target) usando una finestra scorrevole (sliding window).
    """
    def __init__(self, token_ids, max_length, stride):
        super().__init__()
        self.input_ids = token_ids
        self.max_length = max_length  # Lunghezza della sequenza (context window)
        self.stride = stride          # Di quanto scorre la finestra ogni volta

    def __len__(self):
        # Calcola quanti campioni possiamo estrarre dal testo totale
        return (len(self.input_ids) - self.max_length) // self.stride

    def __getitem__(self, idx):
        # Estrae una finestra di token partendo dall'indice calcolato con lo stride
        start_idx = idx * self.stride
        end_idx = start_idx + self.max_length

        input_chunk = self.input_ids[start_idx:end_idx]
        # Il target è uguale all'input ma spostato di 1 posizione a destra (next-token prediction)
        target_chunk = self.input_ids[start_idx + 1 : end_idx + 1]

        return input_chunk, target_chunk


def create_dataloader_v1(
    token_ids,
    batch_size,
    max_length=256,
    stride=128,
    shuffle=False,
    drop_last=True,
    num_workers=0,
):
    """Utility per creare il DataLoader di PyTorch."""
    dataset = GPTDatasetV1(token_ids, max_length, stride)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
    return dataloader


class InputEmbeddings(torch.nn.Module):
    """Trasforma i token ID in vettori densi (embeddings)."""
    def __init__(self, n_vocab, out_dim):
        super().__init__()
        self.embedding = torch.nn.Embedding(n_vocab, out_dim)

    def forward(self, input_ids):
        return self.embedding(input_ids)


class PositionalEmbedding(torch.nn.Module):
    """Insegna al modello la posizione dei token nella sequenza."""
    def __init__(self, max_length, out_dim):
        super().__init__()
        # In GPT, le posizioni sono apprese (learned embeddings) non fisse come in Attention Is All You Need
        self.pos_embedding = torch.nn.Embedding(max_length, out_dim)

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device)
        return self.pos_embedding(positions)


class TransformerEmbedding(torch.nn.Module):
    """Combina Token Embeddings e Positional Embeddings."""
    def __init__(self, n_vocab, max_length, out_dim, emb_dropout=0.1):
        super().__init__()
        self.token_embedding = InputEmbeddings(n_vocab, out_dim)
        self.position_embeddings = PositionalEmbedding(max_length, out_dim)
        self.dropout = torch.nn.Dropout(emb_dropout)

    def forward(self, input_ids):
        token_embeds = self.token_embedding(input_ids)
        pos_embeds = self.position_embeddings(input_ids)
        
        # In GPT si sommano i due tipi di embedding
        combined_embeds = token_embeds + pos_embeds

        return self.dropout(combined_embeds)
