import torch
import tiktoken
from pathlib import Path
import sys
import os

# Permette a Python di trovare i moduli dentro src
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

# Ora importiamo i moduli del progetto
from model import GPTModel
from utils import load_checkpoint


class ChatBot:
    def __init__(self, checkpoint_path="checkpoints_desktop", checkpoint_name="last"):
        """Inizializza il chatbot"""
        print("🤖 Inizializzazione chatbot...")
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"   Device: {self.device}")
        
        # Tokenizer
        self.tokenizer = tiktoken.get_encoding("gpt2")
        print("   Tokenizer: GPT-2 (tiktoken)")
        
        # Configurazione modello DESKTOP (RTX 4070)
        self.config = {
            'vocab_size': 50257,
            'emb_dim': 768,          # Aggiornato per Desktop
            'max_length': 512,        # Aggiornato per Desktop
            'num_heads': 12,          # Aggiornato per Desktop
            'num_layers': 12,         # Aggiornato per Desktop
            'shortcut_dropout': 0.1,
            'mha_dropout': 0.1,
            'emb_dropout': 0.1,
            'qkv_bias': False,
        }
        
        # Crea modello
        self.model = GPTModel(**self.config)
        print(f"   Modello: {sum(p.numel() for p in self.model.parameters()):,} parametri")
        
        # Carica checkpoint
        checkpoint_file = load_checkpoint(checkpoint_name, checkpoint_path)
        
        if checkpoint_file:
            full_path = Path(checkpoint_path) / checkpoint_file
            checkpoint = torch.load(full_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"   ✅ Checkpoint caricato: {checkpoint_file}")
        else:
            print("   ⚠️  Nessun checkpoint trovato - usando modello random")
            print("      (Il testo generato sarà nonsense)")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Parametri generazione
        self.temperature = 1.0
        self.top_k = 50
        self.top_p = 0.95
        self.max_new_tokens = 100
        
        print("\n✅ Chatbot pronto!\n")
    
    def generate_response(self, prompt, max_new_tokens=None):
        """Genera una risposta dato un prompt"""
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens
        
        # Tokenizza prompt
        token_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor(token_ids).unsqueeze(0).to(self.device)
        
        # Genera
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Tronca se troppo lungo
                if input_ids.shape[1] > self.config['max_length']:
                    input_ids = input_ids[:, -self.config['max_length']:]
                
                # Forward pass
                logits = self.model(input_ids)
                logits = logits[:, -1, :]  # Ultimo token
                
                # Temperature
                logits = logits / self.temperature
                
                # Top-k filtering
                if self.top_k is not None:
                    top_k_logits, top_k_indices = torch.topk(logits, self.top_k)
                    logits = torch.full_like(logits, float('-inf'))
                    logits.scatter_(1, top_k_indices, top_k_logits)
                
                # Top-p filtering
                if self.top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > self.top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = False
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    logits[:, indices_to_remove] = float('-inf')
                
                # Sample
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Aggiungi alla sequenza
                input_ids = torch.cat([input_ids, next_token], dim=1)
                
                # Stop se genera token di fine (opzionale)
                # if next_token.item() == self.tokenizer.eot_token:
                #     break
        
        # Decodifica
        generated_ids = input_ids[0].tolist()
        response = self.tokenizer.decode(generated_ids)
        
        return response
    
    def chat(self):
        """Modalità chat interattiva"""
        print("=" * 70)
        print("💬 CHATBOT INTERATTIVO")
        print("=" * 70)
        print("\nComandi speciali:")
        print("  /quit o /exit  - Esci dalla chat")
        print("  /clear         - Pulisci schermo")
        print("  /temp <num>    - Cambia temperature (es: /temp 0.8)")
        print("  /tokens <num>  - Cambia max_new_tokens (es: /tokens 50)")
        print("  /help          - Mostra questo aiuto")
        print("\n" + "=" * 70)
        print()
        
        conversation_history = ""
        
        while True:
            try:
                # Input utente
                user_input = input("👤 Tu: ").strip()
                
                if not user_input:
                    continue
                
                # Comandi speciali
                if user_input.lower() in ['/quit', '/exit']:
                    print("\n👋 Arrivederci!")
                    break
                
                elif user_input.lower() == '/clear':
                    import os
                    os.system('cls' if os.name == 'nt' else 'clear')
                    conversation_history = ""
                    print("🧹 Conversazione pulita!")
                    continue
                
                elif user_input.lower().startswith('/temp '):
                    try:
                        new_temp = float(user_input.split()[1])
                        self.temperature = new_temp
                        print(f"🌡️  Temperature impostata a {new_temp}")
                    except:
                        print("❌ Formato non valido. Usa: /temp 0.8")
                    continue
                
                elif user_input.lower().startswith('/tokens '):
                    try:
                        new_tokens = int(user_input.split()[1])
                        self.max_new_tokens = new_tokens
                        print(f"🔢 Max tokens impostati a {new_tokens}")
                    except:
                        print("❌ Formato non valido. Usa: /tokens 50")
                    continue
                
                elif user_input.lower() == '/help':
                    print("\n📖 Comandi disponibili:")
                    print("  /quit, /exit   - Esci")
                    print("  /clear         - Pulisci conversazione")
                    print("  /temp <num>    - Cambia temperature")
                    print("  /tokens <num>  - Cambia lunghezza risposta")
                    print("  /help          - Mostra aiuto")
                    continue
                
                # Aggiungi alla conversazione
                conversation_history += f"Tu: {user_input}\n"
                
                # Genera risposta
                print("🤖 Bot: ", end="", flush=True)
                response = self.generate_response(conversation_history, self.max_new_tokens)
                
                # Estrai solo la parte nuova (dopo il prompt)
                # Rimuovi il prompt dalla risposta
                if conversation_history in response:
                    bot_response = response[len(conversation_history):].strip()
                else:
                    bot_response = response.strip()
                
                # Prendi solo fino al prossimo "Tu:" se presente
                if "Tu:" in bot_response:
                    bot_response = bot_response.split("Tu:")[0].strip()
                
                print(bot_response)
                print()
                
                # Aggiungi alla storia
                conversation_history += f"Bot: {bot_response}\n"
                
            except KeyboardInterrupt:
                print("\n\n👋 Interruzione - Arrivederci!")
                break
            except Exception as e:
                print(f"\n❌ Errore: {e}")
                import traceback
                traceback.print_exc()


def main():
    """Funzione principale"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Chatbot interattivo per GPT")
    parser.add_argument('--checkpoint-path', type=str, default='checkpoint',
                        help='Directory dei checkpoint')
    parser.add_argument('--checkpoint-name', type=str, default='last',
                        help='Nome del checkpoint da caricare')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Temperature per sampling')
    parser.add_argument('--top-k', type=int, default=50,
                        help='Top-k filtering')
    parser.add_argument('--top-p', type=float, default=0.95,
                        help='Top-p (nucleus) filtering')
    parser.add_argument('--max-tokens', type=int, default=100,
                        help='Massimo numero di token da generare')
    
    args = parser.parse_args()
    
    # Crea chatbot
    bot = ChatBot(
        checkpoint_path=args.checkpoint_path,
        checkpoint_name=args.checkpoint_name
    )
    
    # Imposta parametri
    bot.temperature = args.temperature
    bot.top_k = args.top_k
    bot.top_p = args.top_p
    bot.max_new_tokens = args.max_tokens
    
    # Avvia chat
    bot.chat()


if __name__ == "__main__":
    main()
