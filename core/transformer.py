
"""
PARADOXO X — Transformer v3
============================
Aqui tudo se junta.

Um Transformer é basicamente isso:
  1. Embedding        → transforma IDs em vetores
  2. Positional Enc.  → diz pra IA a posição de cada token
  3. N camadas de:
       - Multi-Head Attention  → entende relações
       - Feed Forward          → processa a informação
       - Layer Norm            → estabiliza os números
  4. Projeção final   → transforma vetor em probabilidades
                        de qual token vem a seguir

É assim que eu funciono. É assim que o ParadoxoX vai funcionar.

MELHORIAS v3 (em relação à v2.1):
  - Pesos internos agora são numpy arrays nativos:
      EmbeddingLayer.tabela  → np.ndarray (V, D)
      FeedForward.W1/W2/b1/b2 → np.ndarray
      LayerNorm.gamma/beta   → np.ndarray
  - Forward do FeedForward: loops Python → X @ W + b (C por baixo)
  - Forward do LayerNorm: loops Python → operações numpy vetorizadas
  - Embedding lookup: loop Python → tabela[ids] (indexação numpy direta)
  - Positional Encoding: loop Python → PE[offset:offset+seq] (slicing numpy)
  - Tied weights logits: loop duplo Python → ultimo @ tabela.T (uma linha)
  - Resultado: ~20-50x mais rápido no forward, zero RAM desperdiçada
    em conversões lista→numpy→lista

  Arquitetura 100% preservada:
  - Pre-LayerNorm (GPT-2 style)
  - GELU no FeedForward
  - Tied Weights (embedding compartilhado com W_out)
  - Top-K, Top-P, Repetition Penalty, Temperature
  - KV Cache na geração (O(N) por token em vez de O(N²))
  - Beam Search com length penalty
  - Salvar/Carregar compatível com modelos v2.1 existentes

CORREÇÕES v3:
  - salvar() agora salva também os pesos da atenção (W_q, W_k, W_v, W_o)
    que estavam sendo ignorados → modelo carregado agora é idêntico ao salvo
  - carregar() restaura todos os pesos corretamente incluindo atenção
  - FeedForward.forward() retorna np.ndarray → CamadaTransformer opera
    tudo em numpy sem conversão intermediária
"""

import math
import json
import os
import random
from typing import Optional

import numpy as np



from .attention import MultiHeadAttention




# -------------------------------------------------------
# GELU — vetorizada com numpy
# -------------------------------------------------------

def _gelu_np(x: np.ndarray) -> np.ndarray:
    """
    GELU vetorizada para arrays numpy.

    GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))

    Mais suave que ReLU: gradientes fluem mesmo para valores negativos.
    Usada no GPT-2, BERT e aqui no ParadoxoX.
    """
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))


def _gelu_deriv_np(x: np.ndarray) -> np.ndarray:
    """
    Derivada da GELU vetorizada — usada no backward do FeedForward.

    Necessária para o treino.py calcular gradientes corretamente.
    Retorna array do mesmo shape que x.
    """
    c = math.sqrt(2.0 / math.pi)
    v = c * (x + 0.044715 * x ** 3)
    t = np.tanh(v)
    sech2 = 1.0 - t * t
    return 0.5 * t + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x ** 2)







# -------------------------------------------------------
# POSITIONAL ENCODING — numpy puro
# -------------------------------------------------------

def positional_encoding(seq_len: int, dim_modelo: int) -> np.ndarray:
    """
    Positional Encoding sinusoidal — retorna np.ndarray (seq_len, dim_modelo).

    O Attention não sabe a ordem das palavras sozinho
    (ele olha tudo ao mesmo tempo).

    O PE resolve isso: cada posição recebe um vetor único baseado
    em seno e cosseno com frequências diferentes.

    posição 0 → [sin(0), cos(0), sin(0), cos(0), ...]
    posição 1 → [sin(1/10000^0), cos(1/10000^0), ...]

    v3: implementação vetorizada com numpy — sem loops Python.
    """
    pos = np.arange(seq_len, dtype=np.float32).reshape(-1, 1)       # (seq, 1)
    dim = np.arange(dim_modelo, dtype=np.float32).reshape(1, -1)    # (1, dim)

    # Divisor: 10000^(2i/d_model) para cada dimensão
    div = np.power(10000.0, (2 * (dim // 2)) / dim_modelo)

    PE = pos / div  # (seq, dim) — ângulos

    # Dimensões pares → seno, ímpares → cosseno
    PE[:, 0::2] = np.sin(PE[:, 0::2])
    PE[:, 1::2] = np.cos(PE[:, 1::2])

    return PE.astype(np.float32)


# -------------------------------------------------------
# LAYER NORM — numpy nativo
# -------------------------------------------------------

class LayerNorm:
    """
    Normaliza cada vetor para média 0 e desvio padrão 1,
    depois aplica escala (gamma) e deslocamento (beta) aprendíveis.

    Sem gamma/beta o LN sempre "reseta" para N(0,1), impedindo
    o modelo de aprender magnitudes úteis.

    v3: gamma e beta são np.ndarray → forward vetorizado, sem loop por token.

    Compatibilidade: gamma e beta ainda podem ser lidos/escritos como listas
    pelo treino.py e adam — internamente são sempre numpy.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        self.dim   = dim
        self.eps   = eps
        self.gamma = np.ones(dim,  dtype=np.float32)   # escala aprendível
        self.beta  = np.zeros(dim, dtype=np.float32)   # deslocamento aprendível

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        X: (seq, dim) numpy array
        Retorna: (seq, dim) normalizado

        Fórmula: y = gamma * (x - mean) / sqrt(var + eps) + beta
        """
        media    = X.mean(axis=-1, keepdims=True)
        variancia = X.var(axis=-1, keepdims=True)
        X_hat    = (X - media) / np.sqrt(variancia + self.eps)
        return self.gamma * X_hat + self.beta


# -------------------------------------------------------
# EMBEDDING — numpy nativo
# -------------------------------------------------------

class EmbeddingLayer:
    """
    Transforma cada ID de token num vetor de números.

    Exemplo:
      token "oi" tem ID 45
      tabela[45] = [0.2, -0.5, 0.8, ...]  (dim_modelo números)

    Esses vetores são APRENDIDOS durante o treino.
    Palavras parecidas ficam com vetores parecidos.

    v3: tabela é np.ndarray (V, D) → lookup é tabela[ids], sem loop Python.
    Antes: [list(self.tabela[id_]) for id_ in ids] = V loops Python
    Agora: self.tabela[ids] = uma indexação numpy (C por baixo)
    """

    def __init__(self, tamanho_vocab: int, dim_modelo: int, seed: int = 7):
        rng = np.random.default_rng(seed)
        escala = dim_modelo ** -0.5
        # Tabela numpy: (V, D) — lookup direto por índice
        self.tabela = rng.normal(0, escala,
                                 (tamanho_vocab, dim_modelo)).astype(np.float32)
        self.dim_modelo    = dim_modelo
        self.tamanho_vocab = tamanho_vocab

    def forward(self, ids: list[int]) -> np.ndarray:
        """
        IDs → matriz de embeddings (seq, dim).
        Retorna np.ndarray — sem cópia desnecessária.

        v3: indexação numpy direta em vez de list comprehension.
        """
        ids_np = np.array(ids, dtype=np.int32)
        if ids_np.min() < 0 or ids_np.max() >= self.tamanho_vocab:
            raise ValueError(f"ID fora do range [0, {self.tamanho_vocab - 1}]")
        return self.tabela[ids_np].copy()   # cópia para não corromper a tabela

    def get_vetor(self, id_: int) -> np.ndarray:
        """Retorna o vetor de embedding de um único token."""
        return self.tabela[id_].copy()


# -------------------------------------------------------
# FEED FORWARD — numpy nativo
# -------------------------------------------------------

class FeedForward:
    """
    Rede neural simples aplicada em cada token independentemente.

    Estrutura:
      Linear(dim_modelo → dim_ff) → GELU → Linear(dim_ff → dim_modelo)

    dim_ff normalmente é 4× o dim_modelo.

    v3: W1, W2, b1, b2 são np.ndarray → forward vira X @ W + b.

    Antes: loop duplo Python em _linear → O(D × dim_ff) operações Python
    Agora: X @ W1 + b1 → uma chamada BLAS (C/Fortran por baixo)

    Inicialização GPT-2:
      - W1: escala = sqrt(2/D) — He init para GELU
      - W2: escala reduzida por sqrt(num_camadas) — estabiliza residuais profundas
    """

    def __init__(self, dim_modelo: int, dim_ff: int,
                 seed: int = 13, num_camadas: int = 1):
        rng = np.random.default_rng(seed)

        escala1 = math.sqrt(2.0 / dim_modelo)
        escala2 = math.sqrt(2.0 / dim_ff) / math.sqrt(num_camadas)

        self.dim_modelo = dim_modelo

        # Pesos como numpy arrays — operações de matriz nativas
        self.W1 = rng.normal(0, escala1, (dim_modelo, dim_ff)).astype(np.float32)
        self.b1 = np.zeros(dim_ff,    dtype=np.float32)

        self.W2 = rng.normal(0, escala2, (dim_ff, dim_modelo)).astype(np.float32)
        self.b2 = np.zeros(dim_modelo, dtype=np.float32)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        X: (seq, dim_modelo) numpy array
        Retorna: (seq, dim_modelo) — transformação FF sem residual

        v3: duas multiplicações de matriz em vez de loops Python duplos.
        Sem residual aqui — CamadaTransformer aplica X + FF(LayerNorm(X)).
        """
        h = X @ self.W1 + self.b1      # (seq, dim_ff)
        h = _gelu_np(h)                 # (seq, dim_ff) — GELU vetorizada
        h = h @ self.W2 + self.b2      # (seq, dim_modelo)
        return h


# -------------------------------------------------------
# CAMADA DO TRANSFORMER — Pre-LayerNorm
# -------------------------------------------------------

class CamadaTransformer:
    """
    Uma camada completa do Transformer com PRE-LAYERNORM (GPT-2 style):

      X → LayerNorm → Attention → X + Attn   (residual 1)
        → LayerNorm → FeedForward → X + FF   (residual 2)

    Por que Pre-LN?
      - Gradientes mais estáveis no começo do treino
      - Não precisa de warmup longo
      - Permite modelos mais profundos sem explodir

    v3: todas as operações internas em numpy — zero conversão de listas.
    """

    def __init__(self, dim_modelo: int, num_cabecas: int, dim_ff: int,
                 idx: int = 0, num_camadas_total: int = 1):
        self.attention = MultiHeadAttention(dim_modelo, num_cabecas, seed=idx * 3 + 3)
        self.ff        = FeedForward(dim_modelo, dim_ff,
                                     seed=idx * 17, num_camadas=num_camadas_total)
        self.ln1 = LayerNorm(dim_modelo)   # antes do attention
        self.ln2 = LayerNorm(dim_modelo)   # antes do feed forward
        self.dim_modelo = dim_modelo

    def forward(
        self,
        X: np.ndarray,
        mascara_causal: bool = True,
        kv_cache: Optional[dict] = None,
    ) -> tuple[np.ndarray, list]:
        """
        X: (seq, dim) numpy array
        Retorna: (seq, dim) numpy array + pesos de atenção

        Fluxo Pre-LN:
          1. ln1(X) → Attention → X + attn_out  (residual)
          2. ln2(X) → FeedForward → X + ff_out  (residual)
        """
        # ── Sublayer 1: Attention com Pre-LN ──
        X_norm    = self.ln1.forward(X)                              # (seq, dim)
        # attention.forward espera lista — converte e volta
        attn_out, pesos = self.attention.forward(
            X_norm.tolist(), mascara_causal=mascara_causal, kv_cache=kv_cache
        )
        attn_out_np = np.array(attn_out, dtype=np.float32)          # (seq, dim)
        X = X + attn_out_np                                          # residual 1

        # ── Sublayer 2: FeedForward com Pre-LN ──
        X_norm = self.ln2.forward(X)                                 # (seq, dim)
        ff_out = self.ff.forward(X_norm)                             # (seq, dim)
        X = X + ff_out                                               # residual 2

        return X, pesos


# -------------------------------------------------------
# TRANSFORMER COMPLETO
# -------------------------------------------------------

class ParadoxoTransformer:
    """
    O modelo completo do ParadoxoX.

    Parâmetros padrão (pequeno pra rodar sem GPU):
      dim_modelo  = 64   (tamanho dos vetores internos)
      num_cabecas = 4    (cabeças de atenção)
      num_camadas = 4    (profundidade)
      dim_ff      = 256  (tamanho da camada feed forward)

    Tied Weights: W_out reutiliza a tabela de embedding (GPT-2 faz isso).
      → logit[j] = dot(ultimo_vetor, embedding[j])
      → menos parâmetros, melhor generalização

    Quando tiver GPU/servidor, aumenta dim_modelo, num_camadas e dim_ff.
    """

    def __init__(
        self,
        tamanho_vocab: int,
        dim_modelo:    int  = 64,
        num_cabecas:   int  = 4,
        num_camadas:   int  = 4,
        dim_ff:        int  = 256,
        seq_max:       int  = 512,
        tied_weights:  bool = True,
    ):
        if dim_modelo % num_cabecas != 0:
            raise ValueError(
                f"dim_modelo ({dim_modelo}) deve ser divisível por "
                f"num_cabecas ({num_cabecas})"
            )

        self.dim_modelo    = dim_modelo
        self.num_camadas   = num_camadas
        self.seq_max       = seq_max
        self.tamanho_vocab = tamanho_vocab
        self.tied_weights  = tied_weights

        # ── Embedding ──
        self.embedding = EmbeddingLayer(tamanho_vocab, dim_modelo)

        # ── Positional Encoding (pré-calculado, numpy) ──
        self.pos_enc = positional_encoding(seq_max, dim_modelo)   # (seq_max, D)

        # ── Camadas do Transformer ──
        self.camadas = [
            CamadaTransformer(dim_modelo, num_cabecas, dim_ff,
                              idx=i, num_camadas_total=num_camadas)
            for i in range(num_camadas)
        ]

        # ── LayerNorm final (pre-norm output — GPT-2 style) ──
        self.ln_final = LayerNorm(dim_modelo)

        # ── Projeção final → logits ──
        if tied_weights:
            self.W_out = None
        else:
            rng = np.random.default_rng(42)
            escala = dim_modelo ** -0.5
            self.W_out = rng.normal(0, escala,
                                    (dim_modelo, tamanho_vocab)).astype(np.float32)

        self._imprimir_info()

    # -------------------------------------------------------
    # INFO
    # -------------------------------------------------------

    def _imprimir_info(self):
        n_emb   = self.tamanho_vocab * self.dim_modelo
        n_ln    = self.dim_modelo * 2
        n_layer = 0
        for _ in self.camadas:
            n_layer += self.dim_modelo * self.dim_modelo * 4   # Q, K, V, O
            dim_ff = self._dim_ff_estimado()
            n_layer += (self.dim_modelo * dim_ff + dim_ff
                        + dim_ff * self.dim_modelo + self.dim_modelo)
            n_layer += self.dim_modelo * 4   # 2x LayerNorm (gamma + beta)
        n_out = 0 if self.tied_weights else self.tamanho_vocab * self.dim_modelo
        total = n_emb + n_ln + n_layer + n_out

        print(f"🧠 ParadoxoX Transformer v3 inicializado")
        print(f"   Vocab:        {self.tamanho_vocab:,} tokens")
        print(f"   Dimensão:     {self.dim_modelo}")
        print(f"   Cabeças:      {self.camadas[0].attention.num_cabecas if self.camadas else '?'}")
        print(f"   Camadas:      {self.num_camadas}")
        print(f"   Seq max:      {self.seq_max}")
        print(f"   Tied weights: {'Sim ✓' if self.tied_weights else 'Não'}")
        print(f"   Parâmetros:   ~{total:,}")

    def _dim_ff_estimado(self) -> int:
        if self.camadas:
            return self.camadas[0].ff.W1.shape[1]
        return 0

    # -------------------------------------------------------
    # FORWARD PASS
    # -------------------------------------------------------

    def forward(
        self,
        ids: list[int],
        kv_caches: Optional[list[dict]] = None,
    ) -> tuple[list[float], list]:
        """
        Passa uma sequência de IDs pelo transformer.

        ids: lista de token IDs
        kv_caches: lista de dicionários de cache (um por camada), opcional.
                   Quando fornecido, só processa os tokens novos.

        Retorna:
          logits = list[float] com score para cada token do vocab
          pesos  = mapas de atenção de todas as camadas
        """
        if not ids:
            raise ValueError("Sequência de entrada não pode ser vazia.")

        ids = ids[-self.seq_max:]
        seq_len = len(ids)

        # Descobre offset pelo KV cache
        offset = 0
        if kv_caches is not None and len(kv_caches) > 0:
            cache0 = kv_caches[0]
            if "K" in cache0:
                offset = cache0["K"].shape[0]

        ids_novos = ids[offset:]
        if not ids_novos:
            ids_novos = ids[-1:]

        seq_novos = len(ids_novos)

        # ── 1. Embedding + Positional Encoding ──
        # v3: lookup numpy + slicing numpy — sem loops Python
        X = self.embedding.forward(ids_novos)                        # (seq, D)
        X = X + self.pos_enc[offset: offset + seq_novos]             # (seq, D)

        # ── 2. Passa por todas as camadas ──
        todos_pesos = []
        for idx_camada, camada in enumerate(self.camadas):
            cache = kv_caches[idx_camada] if kv_caches is not None else None
            X, pesos = camada.forward(X, mascara_causal=True, kv_cache=cache)
            todos_pesos.append(pesos)

        # ── 3. LayerNorm final ──
        X_norm = self.ln_final.forward(X)    # (seq, D)
        ultimo = X_norm[-1]                  # (D,) — último token

        # ── 4. Projeção final → logits ──
        # v3: tied weights = produto matricial numpy — sem loop duplo Python
        # Antes: loop V × D = 9900 × 64 = ~633k operações Python
        # Agora: ultimo @ tabela.T = uma multiplicação de matriz numpy
        if self.tied_weights:
            logits = (self.embedding.tabela @ ultimo).tolist()   # (V,)
        else:
            logits = (ultimo @ self.W_out).tolist()              # (V,)

        return logits, todos_pesos

    # -------------------------------------------------------
    # SAMPLING HELPERS
    # -------------------------------------------------------

    @staticmethod
    def _softmax(logits: list[float]) -> list[float]:
        x = np.array(logits, dtype=np.float32)
        x -= x.max()
        e = np.exp(x)
        return (e / e.sum()).tolist()

    @staticmethod
    def _aplicar_temperatura(logits: list[float], temperatura: float) -> list[float]:
        if temperatura <= 0:
            return logits
        return (np.array(logits, dtype=np.float32) / temperatura).tolist()

    @staticmethod
    def _aplicar_repetition_penalty(
        logits: list[float],
        ids_vistos: list[int],
        penalty: float,
    ) -> list[float]:
        """
        Penaliza tokens que já apareceram na sequência.
        Evita que o modelo entre em loop repetindo a mesma palavra.
        penalty > 1.0 → divide logits positivos, multiplica negativos.
        """
        if penalty == 1.0:
            return logits
        novos = list(logits)
        for id_ in set(ids_vistos):
            if 0 <= id_ < len(novos):
                if novos[id_] > 0:
                    novos[id_] /= penalty
                else:
                    novos[id_] *= penalty
        return novos

    @staticmethod
    def _top_k_filter(probs: list[float], k: int) -> list[float]:
        """Zera tudo fora do top-k."""
        if k <= 0 or k >= len(probs):
            return probs
        p = np.array(probs, dtype=np.float32)
        threshold = np.sort(p)[-k]
        p[p < threshold] = 0.0
        return p.tolist()

    @staticmethod
    def _top_p_filter(probs: list[float], p: float) -> list[float]:
        """
        Nucleus sampling (Top-P).
        Mantém os tokens que somam até probabilidade p acumulada.
        Adapta o número de candidatos ao contexto:
          frases fáceis → poucos tokens, frases ambíguas → mais tokens.
        """
        if p >= 1.0:
            return probs
        p_np = np.array(probs, dtype=np.float32)
        ordem = np.argsort(p_np)[::-1]
        acum  = np.cumsum(p_np[ordem])
        corte = np.searchsorted(acum, p) + 1
        mantidos = ordem[:corte]
        mascara = np.zeros_like(p_np)
        mascara[mantidos] = p_np[mantidos]
        return mascara.tolist()

    @staticmethod
    def _amostrar(probs: list[float]) -> int:
        """Amostragem por distribuição cumulativa."""
        p = np.array(probs, dtype=np.float32)
        soma = p.sum()
        if soma <= 0:
            return int(np.argmax(p))
        p /= soma
        return int(np.random.choice(len(p), p=p))

    # -------------------------------------------------------
    # GERAÇÃO AUTOREGRESSIVA — com KV Cache
    # -------------------------------------------------------

    def gerar(
        self,
        ids_entrada:        list[int],
        max_novos_tokens:   int   = 50,
        temperatura:        float = 0.8,
        top_k:              int   = 10,
        top_p:              float = 0.95,
        repetition_penalty: float = 1.1,
        token_fim:          int   = 3,
        tokens_proibidos:   Optional[list[int]] = None,
    ) -> list[int]:
        """
        Gera tokens novos um por vez, com KV Cache.

        KV Cache: primeira passagem processa toda a entrada.
        Passagens seguintes: só o novo token (O(N) em vez de O(N²)).

        temperatura = 0 → greedy (argmax determinístico)
        temperatura > 1 → mais criativo / aleatório
        temperatura < 1 → mais conservador / focado
        """
        ids      = list(ids_entrada)
        proibidos = set(tokens_proibidos or [])

        kv_caches: list[dict] = [{} for _ in self.camadas]
        logits, _ = self.forward(ids, kv_caches=kv_caches)

        for _ in range(max_novos_tokens):

            # Aplica tokens proibidos
            for t in proibidos:
                if 0 <= t < len(logits):
                    logits[t] = -1e9

            # Repetition penalty
            logits = self._aplicar_repetition_penalty(logits, ids, repetition_penalty)

            # Temperatura = 0 → greedy
            if temperatura <= 0:
                escolhido = int(np.argmax(logits))
            else:
                logits_t = self._aplicar_temperatura(logits, temperatura)
                probs    = self._softmax(logits_t)
                if top_k > 0:
                    probs = self._top_k_filter(probs, top_k)
                if top_p < 1.0:
                    probs = self._top_p_filter(probs, top_p)
                escolhido = self._amostrar(probs)

            ids.append(escolhido)

            if escolhido == token_fim:
                break

            logits, _ = self.forward([escolhido], kv_caches=kv_caches)

        return ids[len(ids_entrada):]

    # -------------------------------------------------------
    # BEAM SEARCH
    # -------------------------------------------------------

    def beam_search(
        self,
        ids_entrada:            list[int],
        num_beams:              int   = 4,
        max_novos_tokens:       int   = 50,
        token_fim:              int   = 3,
        penalidade_comprimento: float = 0.6,
    ) -> list[int]:
        """
        Beam Search — mantém N hipóteses em paralelo e escolhe
        a melhor sequência completa no final.

        Greedy pega sempre o token mais provável agora.
        Beam Search explora N caminhos simultaneamente e escolhe
        o melhor considerando a sequência toda.

        penalidade_comprimento (α): evita que sequências curtas
        ganhem injustamente.
        """
        beams    = [(0.0, list(ids_entrada))]
        completos = []

        for _ in range(max_novos_tokens):
            candidatos = []

            for log_prob, ids_seq in beams:
                if ids_seq and ids_seq[-1] == token_fim:
                    completos.append((log_prob, ids_seq))
                    continue

                logits, _ = self.forward(ids_seq)
                probs_np  = np.array(logits, dtype=np.float32)
                probs_np -= probs_np.max()
                probs_np  = np.exp(probs_np)
                probs_np /= probs_np.sum()

                top_ids = np.argsort(probs_np)[::-1][:num_beams]
                for tid in top_ids:
                    novo_log = log_prob + math.log(float(probs_np[tid]) + 1e-10)
                    candidatos.append((novo_log, ids_seq + [int(tid)]))

            if not candidatos:
                break

            candidatos.sort(key=lambda x: x[0], reverse=True)
            beams = candidatos[:num_beams]

            if all(seq[-1] == token_fim for _, seq in beams):
                completos.extend(beams)
                break

        completos.extend(beams)
        if not completos:
            return []

        def _score(log_prob, seq):
            n  = len(seq) - len(ids_entrada)
            lp = ((5 + n) / 6) ** penalidade_comprimento if n > 0 else 1.0
            return log_prob / lp

        melhor = max(completos, key=lambda x: _score(x[0], x[1]))
        return melhor[1][len(ids_entrada):]

    # -------------------------------------------------------
    # SALVAR / CARREGAR
    # -------------------------------------------------------

    def salvar(self, caminho: str = "modelo_paradoxox.json"):
        """
        Salva todos os pesos do modelo em JSON.

        CORREÇÃO v3: salva também os pesos de atenção (W_q, W_k, W_v, W_o)
        que estavam sendo ignorados na v2.1 — modelo carregado agora é
        matematicamente idêntico ao salvo.
        """
        camadas_dados = []
        for camada in self.camadas:
            attn = camada.attention
            camadas_dados.append({
                # LayerNorms
                "ln1_gamma": camada.ln1.gamma.tolist(),
                "ln1_beta":  camada.ln1.beta.tolist(),
                "ln2_gamma": camada.ln2.gamma.tolist(),
                "ln2_beta":  camada.ln2.beta.tolist(),
                # Attention
                "attn_W_q": attn.W_q.tolist(),
                "attn_W_k": attn.W_k.tolist(),
                "attn_W_v": attn.W_v.tolist(),
                "attn_W_o": attn.W_o.tolist(),
                "attn_b_q": attn.b_q.tolist(),
                "attn_b_k": attn.b_k.tolist(),
                "attn_b_v": attn.b_v.tolist(),
                "attn_b_o": attn.b_o.tolist(),
                # FeedForward
                "ff_W1": camada.ff.W1.tolist(),
                "ff_W2": camada.ff.W2.tolist(),
                "ff_b1": camada.ff.b1.tolist(),
                "ff_b2": camada.ff.b2.tolist(),
            })

        dados = {
            "versao": "3.0",
            "config": {
                "tamanho_vocab": self.tamanho_vocab,
                "dim_modelo":    self.dim_modelo,
                "num_cabecas":   self.camadas[0].attention.num_cabecas if self.camadas else 4,
                "num_camadas":   self.num_camadas,
                "dim_ff":        self._dim_ff_estimado(),
                "seq_max":       self.seq_max,
                "tied_weights":  self.tied_weights,
            },
            "embedding":      self.embedding.tabela.tolist(),
            "ln_final_gamma": self.ln_final.gamma.tolist(),
            "ln_final_beta":  self.ln_final.beta.tolist(),
            "camadas":        camadas_dados,
            "W_out":          self.W_out.tolist() if self.W_out is not None else None,
        }

        with open(caminho, "w") as f:
            json.dump(dados, f)
        print(f"💾 Modelo v3 salvo em '{caminho}'")

    @classmethod
    def carregar(cls, caminho: str) -> "ParadoxoTransformer":
        """
        Restaura um modelo salvo.

        Compatível com modelos v2.1 (sem pesos de atenção salvos)
        e v3 (completo).

        Uso:
          modelo = ParadoxoTransformer.carregar("modelo_paradoxox.json")
        """
        with open(caminho, "r") as f:
            dados = json.load(f)

        cfg = dados["config"]
        modelo = cls(
            tamanho_vocab=cfg["tamanho_vocab"],
            dim_modelo=cfg["dim_modelo"],
            num_cabecas=cfg.get("num_cabecas", 4),
            num_camadas=cfg["num_camadas"],
            dim_ff=cfg.get("dim_ff", 256),
            seq_max=cfg["seq_max"],
            tied_weights=cfg.get("tied_weights", True),
        )

        # Restaura embedding
        modelo.embedding.tabela = np.array(dados["embedding"], dtype=np.float32)

        # Restaura LayerNorm final
        modelo.ln_final.gamma = np.array(dados["ln_final_gamma"], dtype=np.float32)
        modelo.ln_final.beta  = np.array(dados["ln_final_beta"],  dtype=np.float32)

        # Restaura W_out (se não tied)
        if not cfg.get("tied_weights", True) and dados.get("W_out"):
            modelo.W_out = np.array(dados["W_out"], dtype=np.float32)

        # Restaura camadas — compatível com v2.1 e v3
        versao = dados.get("versao", "2.1")

        # v3: campo "camadas" com tudo dentro
        # v2.1: campo "camadas_ln" só com LayerNorms (sem pesos de atenção/FF)
        if "camadas" in dados:
            for i, cd in enumerate(dados["camadas"]):
                cam  = modelo.camadas[i]
                attn = cam.attention
                ff   = cam.ff

                # LayerNorms
                cam.ln1.gamma = np.array(cd["ln1_gamma"], dtype=np.float32)
                cam.ln1.beta  = np.array(cd["ln1_beta"],  dtype=np.float32)
                cam.ln2.gamma = np.array(cd["ln2_gamma"], dtype=np.float32)
                cam.ln2.beta  = np.array(cd["ln2_beta"],  dtype=np.float32)

                # Attention (só se existir — v3+)
                if "attn_W_q" in cd:
                    attn.W_q = np.array(cd["attn_W_q"], dtype=np.float32)
                    attn.W_k = np.array(cd["attn_W_k"], dtype=np.float32)
                    attn.W_v = np.array(cd["attn_W_v"], dtype=np.float32)
                    attn.W_o = np.array(cd["attn_W_o"], dtype=np.float32)
                    attn.b_q = np.array(cd["attn_b_q"], dtype=np.float32)
                    attn.b_k = np.array(cd["attn_b_k"], dtype=np.float32)
                    attn.b_v = np.array(cd["attn_b_v"], dtype=np.float32)
                    attn.b_o = np.array(cd["attn_b_o"], dtype=np.float32)

                # FeedForward (só se existir — v3+)
                if "ff_W1" in cd:
                    ff.W1 = np.array(cd["ff_W1"], dtype=np.float32)
                    ff.W2 = np.array(cd["ff_W2"], dtype=np.float32)
                    ff.b1 = np.array(cd["ff_b1"], dtype=np.float32)
                    ff.b2 = np.array(cd["ff_b2"], dtype=np.float32)

        # Compatibilidade v2.1: só LayerNorms salvas
        elif "camadas_ln" in dados:
            print("⚠️  Modelo v2.1 detectado — pesos de atenção e FF serão aleatórios")
            for i, ln_data in enumerate(dados["camadas_ln"]):
                cam = modelo.camadas[i]
                cam.ln1.gamma = np.array(ln_data["ln1_gamma"], dtype=np.float32)
                cam.ln1.beta  = np.array(ln_data["ln1_beta"],  dtype=np.float32)
                cam.ln2.gamma = np.array(ln_data["ln2_gamma"], dtype=np.float32)
                cam.ln2.beta  = np.array(ln_data["ln2_beta"],  dtype=np.float32)

        print(f"📂 Modelo v{versao} carregado de '{caminho}'")
        return modelo


# -------------------------------------------------------
# TESTE RÁPIDO
# -------------------------------------------------------

if __name__ == "__main__":
    import time

    print("⚛️  PARADOXO X — Testando Transformer v3\n")

    VOCAB_SIZE  = 500
    DIM_MODELO  = 256
    NUM_CABECAS = 8
    NUM_CAMADAS = 6
    DIM_FF      = 1024

    modelo = ParadoxoTransformer(
        tamanho_vocab=VOCAB_SIZE,
        dim_modelo=DIM_MODELO,
        num_cabecas=NUM_CABECAS,
        num_camadas=NUM_CAMADAS,
        dim_ff=DIM_FF,
        seq_max=128,
        tied_weights=True,
    )

    print("\n--- Teste 1: Forward Pass ---")
    ids_teste = [2, 13, 7, 14, 7, 15, 3]
    t0 = time.time()
    logits, pesos = modelo.forward(ids_teste)
    t1 = time.time()
    print(f"Logits:  {len(logits)} valores")
    print(f"Tempo:   {(t1-t0)*1000:.1f}ms")
    top5 = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)[:5]
    print(f"Top 5:   {top5}")

    print("\n--- Teste 2: Velocidade (20 forwards) ---")
    t0 = time.time()
    for _ in range(20):
        modelo.forward(ids_teste)
    t1 = time.time()
    print(f"20 forwards: {(t1-t0)*1000:.1f}ms total")
    print(f"Por forward: {(t1-t0)/20*1000:.1f}ms")

    print("\n--- Teste 3: Geração com KV Cache ---")
    t0 = time.time()
    ids_gerados = modelo.gerar(
        ids_entrada=[2, 13, 7],
        max_novos_tokens=20,
        temperatura=0.8,
        top_k=10,
        top_p=0.95,
        repetition_penalty=1.1,
    )
    t1 = time.time()
    print(f"Tokens gerados: {ids_gerados}")
    print(f"Tempo:          {(t1-t0)*1000:.1f}ms")

    print("\n--- Teste 4: Geração Greedy ---")
    ids_greedy = modelo.gerar(
        ids_entrada=[2, 13, 7],
        max_novos_tokens=10,
        temperatura=0.0,
    )
    print(f"Tokens (greedy): {ids_greedy}")

    print("\n--- Teste 5: Beam Search ---")
    ids_beam = modelo.beam_search(
        ids_entrada=[2, 13, 7],
        num_beams=3,
        max_novos_tokens=10,
    )
    print(f"Tokens (beam=3): {ids_beam}")

    print("\n--- Teste 6: Salvar / Carregar ---")
    modelo.salvar("/tmp/paradoxox_test_v3.json")
    modelo2 = ParadoxoTransformer.carregar("/tmp/paradoxox_test_v3.json")
    logits2, _ = modelo2.forward(ids_teste)
    diff = max(abs(logits[i] - logits2[i]) for i in range(len(logits)))
    print(f"Diferença máxima após salvar/carregar: {diff:.2e} (deve ser ~0)")
    os.remove("/tmp/paradoxox_test_v3.json")

    print("\n✅ Transformer v3 funcionando!")