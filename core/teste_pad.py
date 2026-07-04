import os
from core.tokenizer import Tokenizer
from memory.dataloader import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB_PATH = os.path.join(ROOT, "memory", "vocab.json")

print("Vocab:", VOCAB_PATH)

tok = Tokenizer()
tok.carregar(VOCAB_PATH)

loader = DataLoader(
    tokenizer=tok,
    batch_size=1,
    seq_len=128,
    db_path="memory/paradoxox_dataset.db",
    shuffle="global",
    verbose=True,
)

cont = 0
pad = 0

for batch in loader.gerar_batches(epocas=1):
    for i in range(batch.n_textos):
        alvo = batch.target_ids[i].tolist()[-1]
        cont += 1

        if alvo == 0:
            pad += 1

    # Não precisa analisar os 202 mil exemplos
    if cont >= 5000:
        break

print("\n==============================")
print(f"PAD no último token: {pad}/{cont}")
print(f"Porcentagem: {pad/cont:.2%}")
print("==============================")

input("Pressione Enter...")