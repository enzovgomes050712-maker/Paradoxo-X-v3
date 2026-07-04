"""
PARADOXO X — AdamOtimizador v2 (Vetorizado)
=============================================
Substitui o Adam antigo que usava dicionário de tuplas (_upd por peso).

POR QUE O ANTIGO ERA LENTO:
  Para cada exemplo, o Adam antigo fazia algo assim:
    _upd(("Wq", 0, 0), grad, ...)   ← hash lookup
    _upd(("Wq", 0, 1), grad, ...)   ← hash lookup
    ...                               (4096 vezes só pra W_q)
    _upd(("Wk", 0, 0), grad, ...)   ← mais 4096
    ...
  Com D=64, 4 camadas, são ~150.000 operações de hash por exemplo.
  Isso é Python puro iterando elemento a elemento.

POR QUE ESSE É RÁPIDO:
  Guarda m e v como numpy arrays do mesmo shape que os pesos.
  A atualização inteira vira:
    m = b1*m + (1-b1)*grad        ← operação numpy (uma linha, C por baixo)
    v = b2*v + (1-b2)*grad**2     ← idem
    peso -= lr * m_hat / (sqrt(v_hat) + eps)  ← idem
  Uma chamada numpy substitui 4096 chamadas Python.

RESULTADO ESPERADO: 20-50x mais rápido no Adam step.

COMO USAR (drop-in replacement — mesma API):
  from adam_rapido import AdamOtimizador
  otim = AdamOtimizador(modelo, lr=3e-4)
  otim.step(grads)   # mesmo grads do Backward.calcular()
"""

import math
import numpy as np


class AdamOtimizador:
    """
    Adam vetorizado com numpy.
    
    Mantém m (1º momento) e v (2º momento) como arrays numpy
    do mesmo shape que cada peso — atualização em batch, sem loops Python.
    
    API idêntica ao otimizador antigo:
      otim = AdamOtimizador(modelo, lr=3e-4)
      otim.step(grads)   ← grads vem do Backward.calcular()
    """

    def __init__(
        self,
        modelo,
        lr:  float = 3e-4,
        b1:  float = 0.9,
        b2:  float = 0.999,
        eps: float = 1e-8,
    ):
        self.modelo = modelo
        self.lr  = lr
        self.b1  = b1
        self.b2  = b2
        self.eps = eps
        self.t   = 0

        # Inicializa m e v como zeros com o mesmo shape de cada peso
        # Fazemos lazy (só na primeira chamada de step) pra não precisar
        # conhecer dim_ff etc aqui. Mas podemos inicializar agora:
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}
        self._inicializar(modelo)

    # ------------------------------------------------------------------
    # INICIALIZAÇÃO — cria arrays de momento zerados
    # ------------------------------------------------------------------

    def _inicializar(self, modelo):
        """Cria arrays m e v zerados para cada grupo de parâmetros."""
        D = modelo.dim_modelo
        V = modelo.tamanho_vocab

        # Embedding: (V, D)
        self._zeros("emb", (V, D))

        # LayerNorm final: gamma e beta (D,)
        self._zeros("lnf_gamma", (D,))
        self._zeros("lnf_beta",  (D,))

        # W_out (se não tied): (D, V)
        if not modelo.tied_weights:
            self._zeros("W_out", (D, V))

        # Camadas
        for i, camada in enumerate(modelo.camadas):
            dim_ff = len(camada.ff.b1)

            # LayerNorms
            self._zeros(f"L{i}_ln1_gamma", (D,))
            self._zeros(f"L{i}_ln1_beta",  (D,))
            self._zeros(f"L{i}_ln2_gamma", (D,))
            self._zeros(f"L{i}_ln2_beta",  (D,))

            # Attention: W e b para Q, K, V, O
            self._zeros(f"L{i}_Wq", (D, D))
            self._zeros(f"L{i}_Wk", (D, D))
            self._zeros(f"L{i}_Wv", (D, D))
            self._zeros(f"L{i}_Wo", (D, D))
            self._zeros(f"L{i}_bq", (D,))
            self._zeros(f"L{i}_bk", (D,))
            self._zeros(f"L{i}_bv", (D,))
            self._zeros(f"L{i}_bo", (D,))

            # FeedForward
            self._zeros(f"L{i}_W1", (D, dim_ff))
            self._zeros(f"L{i}_W2", (dim_ff, D))
            self._zeros(f"L{i}_b1", (dim_ff,))
            self._zeros(f"L{i}_b2", (D,))

    def _zeros(self, nome: str, shape: tuple):
        self._m[nome] = np.zeros(shape, dtype=np.float32)
        self._v[nome] = np.zeros(shape, dtype=np.float32)

    # ------------------------------------------------------------------
    # ATUALIZAÇÃO VETORIZADA — o núcleo rápido
    # ------------------------------------------------------------------

    def _adam(self, nome: str, peso_np: np.ndarray, grad_np: np.ndarray):
        """
        Aplica um passo Adam em um array inteiro de uma vez.
        
        peso_np e grad_np devem ter o mesmo shape.
        Modifica peso_np IN-PLACE (sem retorno necessário).
        """
        # Ignora se gradiente for todo zero (economiza tempo)
        if not np.any(grad_np):
            return

        m = self._m[nome]
        v = self._v[nome]

        # Atualiza momentos (operações numpy — C por baixo)
        m *= self.b1
        m += (1.0 - self.b1) * grad_np

        v *= self.b2
        v += (1.0 - self.b2) * (grad_np * grad_np)

        # Correção de viés
        corr1 = 1.0 - self.b1 ** self.t
        corr2 = 1.0 - self.b2 ** self.t
        m_hat = m / corr1
        v_hat = v / corr2

        # Atualiza peso IN-PLACE
        peso_np -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    # ------------------------------------------------------------------
    # STEP — converte grads de lista para numpy e chama _adam
    # ------------------------------------------------------------------

    def step(self, grads: dict):
        """
        Aplica um passo Adam.
        
        grads: dicionário retornado por Backward.calcular()
               (listas Python — convertemos para numpy aqui)
        """
        self.t += 1
        modelo = self.modelo
        D = modelo.dim_modelo

        # ── Embedding ──────────────────────────────────────────────────
        # grads["embedding"] é lista de listas (V, D)
        # Só atualiza linhas não-zero (tokens usados neste exemplo)
        emb_grad = np.array(grads["embedding"], dtype=np.float32)  # (V, D)
        # Máscara de linhas não-zero
        linhas_ativas = np.any(emb_grad != 0, axis=1)
        if np.any(linhas_ativas):
            # Atualiza só as linhas ativas (evita trabalho desnecessário)
            idx = np.where(linhas_ativas)[0]
            emb_np = np.array(modelo.embedding.tabela, dtype=np.float32)
            
            # Adam parcial nas linhas ativas
            g = emb_grad[idx]                              # (n_ativas, D)
            m = self._m["emb"][idx]
            v = self._v["emb"][idx]
            
            m = self.b1 * m + (1.0 - self.b1) * g
            v = self.b2 * v + (1.0 - self.b2) * g * g
            
            self._m["emb"][idx] = m
            self._v["emb"][idx] = v
            
            corr1 = 1.0 - self.b1 ** self.t
            corr2 = 1.0 - self.b2 ** self.t
            
            emb_np[idx] -= self.lr * (m / corr1) / (np.sqrt(v / corr2) + self.eps)
            
            # Copia de volta para as listas do modelo
            for i in idx:
                modelo.embedding.tabela[i] = emb_np[i].tolist()

        # ── LayerNorm final ────────────────────────────────────────────
        g_gamma = np.array(grads["ln_final"]["gamma"], dtype=np.float32)
        g_beta  = np.array(grads["ln_final"]["beta"],  dtype=np.float32)

        ln_gamma_np = np.array(modelo.ln_final.gamma, dtype=np.float32)
        ln_beta_np  = np.array(modelo.ln_final.beta,  dtype=np.float32)

        self._adam("lnf_gamma", ln_gamma_np, g_gamma)
        self._adam("lnf_beta",  ln_beta_np,  g_beta)

        modelo.ln_final.gamma = ln_gamma_np.tolist()
        modelo.ln_final.beta  = ln_beta_np.tolist()

        # ── W_out (se não tied) ────────────────────────────────────────
        if not modelo.tied_weights and grads.get("W_out"):
            W_out_np = np.array(modelo.W_out, dtype=np.float32)
            g_wout   = np.array(grads["W_out"], dtype=np.float32)
            self._adam("W_out", W_out_np, g_wout)
            modelo.W_out = W_out_np.tolist()

        # ── Camadas ────────────────────────────────────────────────────
        for idx_cam, (camada, gc) in enumerate(
            zip(modelo.camadas, grads["camadas"])
        ):
            ff   = camada.ff
            attn = camada.attention
            i    = idx_cam

            # LayerNorm 1
            g = np.array(gc["ln1"]["gamma"], dtype=np.float32)
            b = np.array(gc["ln1"]["beta"],  dtype=np.float32)
            ln1_g = np.array(camada.ln1.gamma, dtype=np.float32)
            ln1_b = np.array(camada.ln1.beta,  dtype=np.float32)
            self._adam(f"L{i}_ln1_gamma", ln1_g, g)
            self._adam(f"L{i}_ln1_beta",  ln1_b, b)
            camada.ln1.gamma = ln1_g.tolist()
            camada.ln1.beta  = ln1_b.tolist()

            # LayerNorm 2
            g = np.array(gc["ln2"]["gamma"], dtype=np.float32)
            b = np.array(gc["ln2"]["beta"],  dtype=np.float32)
            ln2_g = np.array(camada.ln2.gamma, dtype=np.float32)
            ln2_b = np.array(camada.ln2.beta,  dtype=np.float32)
            self._adam(f"L{i}_ln2_gamma", ln2_g, g)
            self._adam(f"L{i}_ln2_beta",  ln2_b, b)
            camada.ln2.gamma = ln2_g.tolist()
            camada.ln2.beta  = ln2_b.tolist()

            # Attention — W e b (cada um é um array 2D ou 1D)
            for nome_w, w_modelo, g_key in [
                (f"L{i}_Wq", attn.W_q, "attn_W_q"),
                (f"L{i}_Wk", attn.W_k, "attn_W_k"),
                (f"L{i}_Wv", attn.W_v, "attn_W_v"),
                (f"L{i}_Wo", attn.W_o, "attn_W_o"),
            ]:
                g_np = np.array(gc[g_key], dtype=np.float32)
                self._adam(nome_w, w_modelo, g_np)
                # w_modelo já é numpy array (attn usa numpy internamente)

            for nome_b, b_modelo, g_key in [
                (f"L{i}_bq", attn.b_q, "attn_b_q"),
                (f"L{i}_bk", attn.b_k, "attn_b_k"),
                (f"L{i}_bv", attn.b_v, "attn_b_v"),
                (f"L{i}_bo", attn.b_o, "attn_b_o"),
            ]:
                g_np = np.array(gc[g_key], dtype=np.float32)
                self._adam(nome_b, b_modelo, g_np)
                # b_modelo já é numpy array

            # FeedForward — W1, W2, b1, b2
            # FF usa listas Python, então convertemos e voltamos
            W1_np = np.array(ff.W1, dtype=np.float32)   # (D, dim_ff)
            W2_np = np.array(ff.W2, dtype=np.float32)   # (dim_ff, D)
            b1_np = np.array(ff.b1, dtype=np.float32)   # (dim_ff,)
            b2_np = np.array(ff.b2, dtype=np.float32)   # (D,)

            g_W1 = np.array(gc["ff_W1"], dtype=np.float32)
            g_W2 = np.array(gc["ff_W2"], dtype=np.float32)
            g_b1 = np.array(gc["ff_b1"], dtype=np.float32)
            g_b2 = np.array(gc["ff_b2"], dtype=np.float32)

            self._adam(f"L{i}_W1", W1_np, g_W1)
            self._adam(f"L{i}_W2", W2_np, g_W2)
            self._adam(f"L{i}_b1", b1_np, g_b1)
            self._adam(f"L{i}_b2", b2_np, g_b2)

            ff.W1 = W1_np.tolist()
            ff.W2 = W2_np.tolist()
            ff.b1 = b1_np.tolist()
            ff.b2 = b2_np.tolist()


# ══════════════════════════════════════════════════════════════
# BENCHMARK — compara velocidade com o Adam antigo
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import time, sys, os
    sys.path.append(os.path.abspath(".."))

    print("⚛️  Paradoxo X — Benchmark Adam Vetorizado\n")

    try:
        from core.transformer import ParadoxoTransformer
        from core.treino import forward_com_cache, calcular_loss, Backward
        from core.treino import AdamOtimizador as AdamAntigo
    except ImportError:
        print("❌ Coloca esse arquivo na raiz do projeto (junto da pasta core/)")
        sys.exit(1)

    VOCAB = 500
    modelo1 = ParadoxoTransformer(tamanho_vocab=VOCAB, dim_modelo=64,
                                   num_cabecas=4, num_camadas=4, dim_ff=256)
    modelo2 = ParadoxoTransformer(tamanho_vocab=VOCAB, dim_modelo=64,
                                   num_cabecas=4, num_camadas=4, dim_ff=256)

    ids = list(range(10, 25))
    alvo = 30
    N = 20  # número de exemplos para benchmark

    # ── Adam antigo ──
    print(f"Testando Adam ANTIGO ({N} exemplos)...")
    otim_antigo = AdamAntigo(modelo1, lr=3e-4)
    t0 = time.time()
    for _ in range(N):
        logits, cache = forward_com_cache(modelo1, ids)
        loss = calcular_loss(logits, alvo)
        grads = Backward.calcular(modelo1, ids, alvo, cache)
        otim_antigo.step(grads)
    t_antigo = time.time() - t0
    print(f"  Tempo total : {t_antigo:.2f}s")
    print(f"  Por exemplo : {t_antigo/N*1000:.1f}ms")

    # ── Adam novo ──
    print(f"\nTestando Adam NOVO ({N} exemplos)...")
    otim_novo = AdamOtimizador(modelo2, lr=3e-4)
    t0 = time.time()
    for _ in range(N):
        logits, cache = forward_com_cache(modelo2, ids)
        loss = calcular_loss(logits, alvo)
        grads = Backward.calcular(modelo2, ids, alvo, cache)
        otim_novo.step(grads)
    t_novo = time.time() - t0
    print(f"  Tempo total : {t_novo:.2f}s")
    print(f"  Por exemplo : {t_novo/N*1000:.1f}ms")

    speedup = t_antigo / t_novo if t_novo > 0 else float('inf')
    print(f"\n🚀 Speedup: {speedup:.1f}x mais rápido")

    # Estima tempo de treino completo
    por_ex = t_novo / N
    total_ex = 202441
    horas = por_ex * total_ex / 3600
    print(f"\n📊 Estimativa para 202k exemplos:")
    print(f"   {horas:.1f} horas no total")
    print(f"   ({horas/24:.1f} dias)")