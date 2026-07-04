"""
PARADOXO X — Treinando v4
==========================
Entry point para o treino. Setup limpo, configurações centralizadas.
"""
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.transformer import ParadoxoTransformer
from core.tokenizer   import Tokenizer
from core.treino      import treinar

# ═══════════════════════════════════════════════════════
# CONFIGURAÇÕES
# ═══════════════════════════════════════════════════════
CAMINHO_VOCAB  = os.path.join('memory', 'vocab.json')
CAMINHO_MODELO = os.path.join('core', 'modelo_paradoxox.json')
DB_PATH        = os.path.join('memory', 'paradoxox_dataset.db')

EPOCAS      = 3
BATCH_SIZE  = 8
SEQ_LEN     = 128
LR          = 3e-4
LOG_CADA    = 50       # log detalhado a cada N batches
SALVAR_CADA = 500      # checkpoint a cada N batches
SEED        = 42       # seed do DataLoader (NÃO mudar entre execuções!)


def main():
    print("\n" + "═" * 60)
    print("  ⚛️   PARADOXO X — Treinamento v6")
    print("═" * 60)

    # ── Tokenizer ──────────────────────────────────────────────────
    tok = Tokenizer()
    if not os.path.exists(CAMINHO_VOCAB):
        print(f"  ❌ Vocab não encontrado: {CAMINHO_VOCAB}")
        sys.exit(1)
    tok.carregar(CAMINHO_VOCAB)
    print(f"  📖 Vocab: {len(tok.vocab):,} tokens")

    # ── Modelo (AQUI ESTÁ O SEGREDO) ──────────────────────────────
    # Forçando o modelo GIGANTE e desativando o Tied Weights
    modelo = ParadoxoTransformer(
        tamanho_vocab = len(tok.vocab),
        dim_modelo    = 256,      # <<<< O GIGANTE
        num_cabecas   = 8,        # <<<< DIVISÍVEL POR 256
        num_camadas   = 6,        # <<<< PROFUNDO
        dim_ff        = 1024,     # <<<< REDE INTERNA GIGANTE
        seq_max       = 128,
        tied_weights  = False,    # <<<< DESATIVADO! Agora ele tem um W_out dedicado
    )
    print(f"  🧠 Modelo GIGANTE criado (W_out independente ativado)")

    # ── Treinar ────────────────────────────────────────────────────
    print(f"\n  Épocas: {EPOCAS} | Batch: {BATCH_SIZE} | "
          f"Seq: {SEQ_LEN} | LR: {LR}")
    print("═" * 60)

    treinar(
        modelo      = modelo,
        tokenizer   = tok,
        db_path     = DB_PATH,
        epocas      = EPOCAS,
        batch_size  = BATCH_SIZE,
        seq_len     = SEQ_LEN,
        lr          = LR,
        salvar_em   = CAMINHO_MODELO,
        log_cada    = LOG_CADA,
        salvar_cada = SALVAR_CADA,
        retomar     = False,   # <<<< MUDADO PRA FALSE! Para criar o arquivo novo do zero
        seed        = SEED,
    )


if __name__ == "__main__":
    main()