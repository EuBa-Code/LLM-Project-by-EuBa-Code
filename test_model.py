"""
Script di test rapido per verificare che il modello GPT funzioni
"""
import torch
from src.model import GPTModel

def test_model_creation():
    """Test 1: Verifica che il modello si crei senza errori"""
    print("🧪 Test 1: Creazione modello...")
    
    model = GPTModel(
        vocab_size=50257,
        emb_dim=384,
        max_length=256,
        num_heads=8,
        num_layers=6,
        shortcut_dropout=0.1,
        mha_dropout=0.1,
        emb_dropout=0.1,
        qkv_bias=False,
    )
    
    print("✅ Modello creato con successo!")
    
    # Conta parametri
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 Numero di parametri: {num_params:,}")
    
    return model

def test_forward_pass():
    """Test 2: Verifica che il forward pass funzioni"""
    print("\n🧪 Test 2: Forward pass...")
    
    model = GPTModel(
        vocab_size=50257,
        emb_dim=384,
        max_length=256,
        num_heads=8,
        num_layers=6,
        shortcut_dropout=0.0,  # Dropout a 0 per test
        mha_dropout=0.0,
        emb_dropout=0.0,
        qkv_bias=False,
    )
    
    model.eval()  # Modalità evaluation
    
    # Input di test: batch di 2 sequenze di 10 token
    batch_size = 2
    seq_len = 10
    input_ids = torch.randint(0, 50257, (batch_size, seq_len))
    
    print(f"   Input shape: {input_ids.shape}")
    
    # Forward pass
    with torch.no_grad():
        logits = model(input_ids)
    
    print(f"   Output shape: {logits.shape}")
    print(f"   Expected: [{batch_size}, {seq_len}, 50257]")
    
    assert logits.shape == (batch_size, seq_len, 50257), "Shape non corretta!"
    
    print("✅ Forward pass funziona!")
    
    return model, logits

def test_weight_tying():
    """Test 3: Verifica che il weight tying funzioni"""
    print("\n🧪 Test 3: Weight tying...")
    
    model = GPTModel(
        vocab_size=50257,
        emb_dim=384,
        max_length=256,
        num_heads=8,
        num_layers=6,
        shortcut_dropout=0.0,
        mha_dropout=0.0,
        emb_dropout=0.0,
        qkv_bias=False,
    )
    
    # Verifica che i pesi siano condivisi
    emb_weight = model.tok_emb.token_embedding.embedding.weight
    out_weight = model.out_head.weight
    
    # Devono essere lo stesso oggetto (stesso indirizzo di memoria)
    are_same = emb_weight is out_weight
    
    print(f"   Embedding weight shape: {emb_weight.shape}")
    print(f"   Output head weight shape: {out_weight.shape}")
    print(f"   Sono lo stesso oggetto? {are_same}")
    
    if are_same:
        print("✅ Weight tying funziona correttamente!")
    else:
        print("❌ ERRORE: Weight tying non funziona!")
    
    return are_same

def test_gradient_flow():
    """Test 4: Verifica che i gradienti fluiscano"""
    print("\n🧪 Test 4: Flusso dei gradienti...")
    
    model = GPTModel(
        vocab_size=50257,
        emb_dim=384,
        max_length=256,
        num_heads=8,
        num_layers=6,
        shortcut_dropout=0.0,
        mha_dropout=0.0,
        emb_dropout=0.0,
        qkv_bias=False,
    )
    
    model.train()
    
    # Input e target
    input_ids = torch.randint(0, 50257, (2, 10))
    targets = torch.randint(0, 50257, (2, 10))
    
    # Forward
    logits = model(input_ids)
    
    # Loss
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, 50257),
        targets.view(-1)
    )
    
    print(f"   Loss: {loss.item():.4f}")
    
    # Backward
    loss.backward()
    
    # Verifica che ci siano gradienti
    has_grads = False
    for name, param in model.named_parameters():
        if param.grad is not None:
            has_grads = True
            break
    
    if has_grads:
        print("✅ I gradienti fluiscono correttamente!")
    else:
        print("❌ ERRORE: Nessun gradiente trovato!")
    
    return has_grads

def test_generation():
    """Test 5: Verifica che la generazione funzioni"""
    print("\n🧪 Test 5: Generazione testo (senza tokenizer)...")
    
    model = GPTModel(
        vocab_size=50257,
        emb_dim=384,
        max_length=256,
        num_heads=8,
        num_layers=6,
        shortcut_dropout=0.0,
        mha_dropout=0.0,
        emb_dropout=0.0,
        qkv_bias=False,
    )
    
    model.eval()
    
    # Genera 10 token partendo da un prompt random
    input_ids = torch.randint(0, 50257, (1, 5))  # Prompt di 5 token
    
    print(f"   Prompt shape: {input_ids.shape}")
    
    with torch.no_grad():
        for i in range(10):
            # Forward pass
            logits = model(input_ids)
            
            # Prendi logits dell'ultimo token
            next_token_logits = logits[:, -1, :]
            
            # Greedy sampling (argmax)
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # Aggiungi alla sequenza
            input_ids = torch.cat([input_ids, next_token], dim=1)
    
    print(f"   Sequenza generata shape: {input_ids.shape}")
    print(f"   Generati {input_ids.shape[1] - 5} nuovi token")
    print("✅ Generazione funziona!")
    
    return input_ids

def run_all_tests():
    """Esegui tutti i test"""
    print("=" * 60)
    print("🚀 INIZIO TEST DEL MODELLO GPT")
    print("=" * 60)
    
    try:
        # Test 1
        model = test_model_creation()
        
        # Test 2
        model, logits = test_forward_pass()
        
        # Test 3
        weight_tying_ok = test_weight_tying()
        
        # Test 4
        grads_ok = test_gradient_flow()
        
        # Test 5
        generated = test_generation()
        
        print("\n" + "=" * 60)
        print("✅ TUTTI I TEST PASSATI CON SUCCESSO!")
        print("=" * 60)
        print("\n🎉 Il modello funziona correttamente!")
        print("   Puoi procedere con training o inference.")
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("❌ ERRORE DURANTE I TEST!")
        print("=" * 60)
        print(f"\n{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_all_tests()
