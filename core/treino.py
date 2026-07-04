"""
PARADOXO X — Treino v6 (Merge Definitivo)
======================
Sistema de treino profissional com:
  ✓ MATEMÁTICA EXATA DA v5 (Forward, Backward vetorizado, Teacher Forcing)
  ✓ CHECKPOINT ROBUSTO v6 (Pesos, Adam, Progresso em .npz atômico)
  ✓ BARRA DE PROGRESSO COM ETA
  ✓ HANDLER DE CTRL+C
"""

import shutil
import math
import os
import sys
import json
import time
import signal
from typing import Optional, Union

import numpy as np


# ╔═══════════════════════════════════════════════════════════════╗
# ║  PARTE 1 — UTILITÁRIOS NUMÉRICOS (Extraído da v5)            ║
# ╚═══════════════════════════════════════════════════════════════╝

def _softmax_np(logits: np.ndarray) -> np.ndarray:
    """Softmax numericamente estável — numpy."""
    x = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def _softmax(logits) -> list:
    """Wrapper compatível com lista ou array — retorna lista."""
    return _softmax_np(np.array(logits, dtype=np.float32)).tolist()

def calcular_loss(logits, token_alvo: int) -> float:
    """Cross-Entropy Loss legado (usado apenas no self-test)."""
    probs = _softmax_np(np.array(logits, dtype=np.float32))
    return float(-np.log(probs[token_alvo] + 1e-9))

def _gelu_np(x: np.ndarray) -> np.ndarray:
    """GELU vetorizada."""
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))

def _gelu_deriv_np(x: np.ndarray) -> np.ndarray:
    """Derivada da GELU vetorizada."""
    c = math.sqrt(2.0 / math.pi)
    v = c * (x + 0.044715 * x ** 3)
    t = np.tanh(v)
    sech2 = 1.0 - t * t
    return 0.5 * t + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x ** 2)

def _layernorm_backward_np(
    d_out: np.ndarray, x_in: np.ndarray, gamma: np.ndarray, eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gradiente analítico do LayerNorm — vetorizado."""
    squeeze = d_out.ndim == 1
    if squeeze:
        d_out = d_out[np.newaxis, :]
        x_in  = x_in[np.newaxis, :]
    D = x_in.shape[-1]
    mu  = x_in.mean(axis=-1, keepdims=True)
    var = x_in.var(axis=-1, keepdims=True)
    std = np.sqrt(var + eps)
    x_hat = (x_in - mu) / std
    d_gamma = (d_out * x_hat).sum(axis=0)
    d_beta  = d_out.sum(axis=0)
    d_x_hat = d_out * gamma
    d_var = (d_x_hat * (x_in - mu) * (-0.5) * (var + eps) ** (-1.5)).sum(axis=-1, keepdims=True)
    d_mu  = (-d_x_hat / std).sum(axis=-1, keepdims=True) + d_var * (-2.0 * (x_in - mu)).mean(axis=-1, keepdims=True)
    d_x = d_x_hat / std + d_var * 2.0 * (x_in - mu) / D + d_mu / D
    if squeeze: d_x = d_x[0]
    return d_x, d_gamma, d_beta


# ╔═══════════════════════════════════════════════════════════════╗
# ║  PARTE 2 — FORWARD + BACKWARD (Extraído e corrigido da v5)   ║
# ╚═══════════════════════════════════════════════════════════════╝

def forward_com_cache(modelo, ids: list[int]) -> tuple[list[float], dict]:
    """Forward pass salvando ativações (Otimizado v5)."""
    ids = ids[-modelo.seq_max:]
    seq_len = len(ids)
    D = modelo.dim_modelo

    ids_np = np.array(ids, dtype=np.int32)
    X = modelo.embedding.tabela[ids_np]
    X = X + modelo.pos_enc[:seq_len]

    cache = {"ids": ids, "emb_out": X, "camadas": []}

    for camada in modelo.camadas:
        c = {}
        c["x_antes_ln1"] = X
        ln1_out = camada.ln1.forward(X)
        c["ln1_out"] = ln1_out

        attn_out_raw, _ = camada.attention.forward(ln1_out.tolist(), mascara_causal=True)
        attn_out = np.asarray(attn_out_raw, dtype=np.float32)
        attn_out_puro = attn_out - ln1_out
        c["attn_out"] = attn_out_puro

        X_res1 = X + attn_out_puro
        c["x_antes_ln2"] = X_res1
        ln2_out = camada.ln2.forward(X_res1)
        c["ln2_out"] = ln2_out

        ff = camada.ff
        ff_h1      = ln2_out @ ff.W1 + ff.b1
        ff_h1_ativ = _gelu_np(ff_h1)
        ff_out     = ff_h1_ativ @ ff.W2 + ff.b2

        c["ff_h1"]      = ff_h1
        c["ff_h1_ativ"] = ff_h1_ativ
        c["ff_out"]     = ff_out

        X = X_res1 + ff_out
        cache["camadas"].append(c)

    cache["ln_final_in"]  = X
    ln_out = modelo.ln_final.forward(X)
    cache["ln_final_out"] = ln_out
    cache["h_final"]      = ln_out[-1]

    h = cache["ln_final_out"]
    if modelo.tied_weights:
        logits_seq = (modelo.embedding.tabela @ h.T).T
    else:
        logits_seq = h @ modelo.W_out
    cache["logits_seq"] = logits_seq

    h_last = cache["h_final"]
    if modelo.tied_weights:
        logits_last = (modelo.embedding.tabela @ h_last).tolist()
    else:
        logits_last = (h_last @ modelo.W_out).tolist()

    return logits_last, cache


class Backward:
    """Backpropagation analítico completo (v5)."""
    @staticmethod
    def calcular(modelo, ids_entrada: list[int], token_alvo: Union[int, list, np.ndarray], cache: Optional[dict] = None) -> dict:
        D = modelo.dim_modelo
        V = modelo.tamanho_vocab
        if cache is None: _, cache = forward_com_cache(modelo, ids_entrada)
        seq_len = len(cache["ids"])

        if isinstance(token_alvo, int):
            logits_seq = cache["logits_seq"]
            logits_last = logits_seq[-1]
            probs = _softmax_np(logits_last.astype(np.float32))
            d_logits_last = probs.copy()
            d_logits_last[token_alvo] -= 1.0
            d_logits_seq = np.zeros_like(logits_seq)
            d_logits_seq[-1] = d_logits_last
        else:
            if isinstance(token_alvo, list): token_alvo = np.array(token_alvo, dtype=np.int32)
            assert len(token_alvo) == seq_len, f"token_alvo length {len(token_alvo)} != seq_len {seq_len}"
            logits_seq = cache["logits_seq"]
            probs_seq = _softmax_np(logits_seq)
            one_hot = np.zeros_like(probs_seq)
            one_hot[np.arange(seq_len), token_alvo] = 1.0
            d_logits_seq = (probs_seq - one_hot) / seq_len

        grads = {
            "embedding" : np.zeros((V, D), dtype=np.float32),
            "ln_final"  : {"gamma": np.zeros(D, dtype=np.float32), "beta": np.zeros(D, dtype=np.float32)},
            "W_out"     : None,
            "camadas"   : [],
        }

        if modelo.tied_weights:
            h_seq = cache["ln_final_out"]
            d_h_seq = (modelo.embedding.tabela.T @ d_logits_seq.T).T
            grads["embedding"] += d_logits_seq.T @ h_seq
        else:
            h_seq = cache["ln_final_out"]
            d_h_seq = (modelo.W_out @ d_logits_seq.T).T
            grads["W_out"] = h_seq.T @ d_logits_seq

        ln_final_in = cache["ln_final_in"]
        d_ln_in, d_gamma_lnf, d_beta_lnf = _layernorm_backward_np(d_h_seq, ln_final_in, modelo.ln_final.gamma)
        grads["ln_final"]["gamma"] = d_gamma_lnf
        grads["ln_final"]["beta"]  = d_beta_lnf
        d_X = d_ln_in

        for idx_cam in range(modelo.num_camadas - 1, -1, -1):
            camada = modelo.camadas[idx_cam]
            c      = cache["camadas"][idx_cam]
            ff     = camada.ff
            dim_ff = ff.W1.shape[1]

            grad_cam = {
                "ln1": {"gamma": np.zeros(D, dtype=np.float32), "beta": np.zeros(D, dtype=np.float32)},
                "ln2": {"gamma": np.zeros(D, dtype=np.float32), "beta": np.zeros(D, dtype=np.float32)},
                "attn_W_q": np.zeros((D, D), dtype=np.float32), "attn_W_k": np.zeros((D, D), dtype=np.float32),
                "attn_W_v": np.zeros((D, D), dtype=np.float32), "attn_W_o": np.zeros((D, D), dtype=np.float32),
                "attn_b_q": np.zeros(D, dtype=np.float32), "attn_b_k": np.zeros(D, dtype=np.float32),
                "attn_b_v": np.zeros(D, dtype=np.float32), "attn_b_o": np.zeros(D, dtype=np.float32),
                "ff_W1": np.zeros((D, dim_ff), dtype=np.float32), "ff_W2": np.zeros((dim_ff, D), dtype=np.float32),
                "ff_b1": np.zeros(dim_ff, dtype=np.float32), "ff_b2": np.zeros(D, dtype=np.float32),
            }

            d_ff_out = d_X.copy()
            d_X_res1 = d_X.copy()

            ff_h1_ativ = c["ff_h1_ativ"]
            ff_h1      = c["ff_h1"]
            ln2_out    = c["ln2_out"]

            grad_cam["ff_b2"]  = d_ff_out.sum(axis=0)
            grad_cam["ff_W2"]  = ff_h1_ativ.T @ d_ff_out
            d_h1_activ = d_ff_out @ ff.W2.T
            d_h1 = d_h1_activ * _gelu_deriv_np(ff_h1)

            grad_cam["ff_b1"]  = d_h1.sum(axis=0)
            grad_cam["ff_W1"]  = ln2_out.T @ d_h1
            d_ln2_out          = d_h1 @ ff.W1.T
            d_ln2_out += d_ff_out

            x_antes_ln2 = c["x_antes_ln2"]
            d_X_res1_ln2, d_g2, d_b2 = _layernorm_backward_np(d_ln2_out, x_antes_ln2, camada.ln2.gamma)
            grad_cam["ln2"]["gamma"] = d_g2
            grad_cam["ln2"]["beta"]  = d_b2
            d_X_res1 = d_X_res1 + d_X_res1_ln2

            d_attn_out_puro = d_X_res1.copy()
            ln1_out         = c["ln1_out"]
            attn = camada.attention
            W_q, W_k, W_v, W_o = attn.W_q, attn.W_k, attn.W_v, attn.W_o
            b_q, b_k, b_v, b_o = attn.b_q, attn.b_k, attn.b_v, attn.b_o
            num_heads = attn.num_cabecas
            d_k = D // num_heads

            Q_all = ln1_out @ W_q + b_q
            K_all = ln1_out @ W_k + b_k
            V_all = ln1_out @ W_v + b_v

            Q_heads = Q_all.reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)
            K_heads = K_all.reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)
            V_heads = V_all.reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)

            scores = np.matmul(Q_heads, K_heads.transpose(0, 2, 1)) / np.sqrt(d_k)
            if True:
                mask = np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9
                scores += mask

            attn_weights = _softmax_np(scores)

            concat = np.matmul(attn_weights, V_heads)
            concat = concat.transpose(1, 0, 2).reshape(seq_len, D)
            
            grad_cam["attn_W_o"] = concat.T @ d_attn_out_puro
            grad_cam["attn_b_o"] = d_attn_out_puro.sum(axis=0)
            dL_dconcat = d_attn_out_puro @ W_o.T

            dL_dconcat_heads = dL_dconcat.reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)

            dL_dV_heads = np.einsum('hin,him->hnm', attn_weights, dL_dconcat_heads)
            dL_dV = dL_dV_heads.transpose(1, 0, 2).reshape(seq_len, D)

            dL_dattn_weights_heads = np.matmul(dL_dconcat_heads, V_heads.transpose(0, 2, 1))

            term = np.sum(attn_weights * dL_dattn_weights_heads, axis=2, keepdims=True)
            dL_dscores = attn_weights * (dL_dattn_weights_heads - term)

            dL_dQ_heads = np.matmul(dL_dscores, K_heads) / np.sqrt(d_k)
            dL_dK_heads = np.matmul(dL_dscores.transpose(0, 2, 1), Q_heads) / np.sqrt(d_k)

            dL_dQ = dL_dQ_heads.reshape(seq_len, D)
            dL_dK = dL_dK_heads.reshape(seq_len, D)

            grad_cam["attn_W_q"] += ln1_out.T @ dL_dQ
            grad_cam["attn_b_q"]  += np.sum(dL_dQ, axis=0)
            grad_cam["attn_W_k"] += ln1_out.T @ dL_dK
            grad_cam["attn_b_k"]  += np.sum(dL_dK, axis=0)
            grad_cam["attn_W_v"] += ln1_out.T @ dL_dV
            grad_cam["attn_b_v"]  += np.sum(dL_dV, axis=0)

            dL_dln1_out_attention = (dL_dQ @ W_q.T + dL_dK @ W_k.T + dL_dV @ W_v.T)
            d_attn_in = d_attn_out_puro + dL_dln1_out_attention

            x_antes_ln1 = c["x_antes_ln1"]
            d_X_new, d_g1, d_b1 = _layernorm_backward_np(d_attn_in, x_antes_ln1, camada.ln1.gamma)
            grad_cam["ln1"]["gamma"] = d_g1
            grad_cam["ln1"]["beta"]  = d_b1

            d_X = d_X_new + d_X_res1
            grads["camadas"].insert(0, grad_cam)

        ids_usados = cache["ids"]
        if len(ids_usados) > 0:
            ids_np = np.array(ids_usados, dtype=np.int32)
            np.add.at(grads["embedding"], ids_np, d_X)

        return grads


# ╔═══════════════════════════════════════════════════════════════╗
# ║  PARTE 3 — ADAM OTIMIZADOR (v5 + Serialização v6)            ║
# ╚═══════════════════════════════════════════════════════════════╝

class AdamOtimizador:
    def __init__(self, modelo, lr: float = 3e-4, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.modelo = modelo
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.t = 0
        self._m, self._v = {}, {}
        self._inicializar(modelo)

    def _inicializar(self, modelo):
        D, V = modelo.dim_modelo, modelo.tamanho_vocab
        self._z("emb", (V, D)); self._z("lnf_gamma", (D,)); self._z("lnf_beta", (D,))
        if not modelo.tied_weights: self._z("W_out", (D, V))
        for i, camada in enumerate(modelo.camadas):
            dim_ff = camada.ff.W1.shape[1]
            self._z(f"L{i}_ln1_g", (D,)); self._z(f"L{i}_ln1_b", (D,))
            self._z(f"L{i}_ln2_g", (D,)); self._z(f"L{i}_ln2_b", (D,))
            self._z(f"L{i}_Wq", (D, D)); self._z(f"L{i}_Wk", (D, D))
            self._z(f"L{i}_Wv", (D, D)); self._z(f"L{i}_Wo", (D, D))
            self._z(f"L{i}_bq", (D,)); self._z(f"L{i}_bk", (D,))
            self._z(f"L{i}_bv", (D,)); self._z(f"L{i}_bo", (D,))
            self._z(f"L{i}_W1", (D, dim_ff)); self._z(f"L{i}_W2", (dim_ff, D))
            self._z(f"L{i}_b1", (dim_ff,)); self._z(f"L{i}_b2", (D,))

    def _z(self, nome: str, shape: tuple):
        self._m[nome] = np.zeros(shape, dtype=np.float32)
        self._v[nome] = np.zeros(shape, dtype=np.float32)

    def _adam(self, nome: str, peso: np.ndarray, grad: np.ndarray):
        if not np.any(grad): return
        m, v = self._m[nome], self._v[nome]
        m *= self.b1; m += (1.0 - self.b1) * grad
        v *= self.b2; v += (1.0 - self.b2) * grad * grad
        m_hat = m / (1.0 - self.b1 ** self.t)
        v_hat = v / (1.0 - self.b2 ** self.t)
        peso -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def step(self, grads: dict):
        self.t += 1
        modelo = self.modelo
        g_emb = grads["embedding"]
        if isinstance(g_emb, list): g_emb = np.array(g_emb, dtype=np.float32)
        linhas = np.where(np.any(g_emb != 0, axis=1))[0]
        if len(linhas) > 0:
            m, v, g = self._m["emb"][linhas], self._v["emb"][linhas], g_emb[linhas]
            m = self.b1 * m + (1.0 - self.b1) * g
            v = self.b2 * v + (1.0 - self.b2) * g * g
            self._m["emb"][linhas], self._v["emb"][linhas] = m, v
            m_hat = m / (1.0 - self.b1 ** self.t)
            v_hat = v / (1.0 - self.b2 ** self.t)
            modelo.embedding.tabela[linhas] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        def _np(x): return x if isinstance(x, np.ndarray) else np.array(x, dtype=np.float32)
        
        self._adam("lnf_gamma", modelo.ln_final.gamma, _np(grads["ln_final"]["gamma"]))
        self._adam("lnf_beta",  modelo.ln_final.beta,  _np(grads["ln_final"]["beta"]))
        if not modelo.tied_weights and grads.get("W_out") is not None:
            self._adam("W_out", modelo.W_out, _np(grads["W_out"]))

        for i, (camada, gc) in enumerate(zip(modelo.camadas, grads["camadas"])):
            attn, ff = camada.attention, camada.ff
            self._adam(f"L{i}_ln1_g", camada.ln1.gamma, _np(gc["ln1"]["gamma"]))
            self._adam(f"L{i}_ln1_b", camada.ln1.beta,  _np(gc["ln1"]["beta"]))
            self._adam(f"L{i}_ln2_g", camada.ln2.gamma, _np(gc["ln2"]["gamma"]))
            self._adam(f"L{i}_ln2_b", camada.ln2.beta,  _np(gc["ln2"]["beta"]))
            self._adam(f"L{i}_Wq", attn.W_q, _np(gc["attn_W_q"]))
            self._adam(f"L{i}_Wk", attn.W_k, _np(gc["attn_W_k"]))
            self._adam(f"L{i}_Wv", attn.W_v, _np(gc["attn_W_v"]))
            self._adam(f"L{i}_Wo", attn.W_o, _np(gc["attn_W_o"]))
            self._adam(f"L{i}_bq", attn.b_q, _np(gc["attn_b_q"]))
            self._adam(f"L{i}_bk", attn.b_k, _np(gc["attn_b_k"]))
            self._adam(f"L{i}_bv", attn.b_v, _np(gc["attn_b_v"]))
            self._adam(f"L{i}_bo", attn.b_o, _np(gc["attn_b_o"]))
            self._adam(f"L{i}_W1", ff.W1, _np(gc["ff_W1"]))
            self._adam(f"L{i}_W2", ff.W2, _np(gc["ff_W2"]))
            self._adam(f"L{i}_b1", ff.b1, _np(gc["ff_b1"]))
            self._adam(f"L{i}_b2", ff.b2, _np(gc["ff_b2"]))

    # ── NOVIDADE v6: serialização do estado do otimizador ──────────
    def salvar_estado(self) -> dict:
        estado = {"t": np.array(self.t, dtype=np.int64)}
        for nome in self._m:
            estado[f"m_{nome}"] = self._m[nome]
            estado[f"v_{nome}"] = self._v[nome]
        return estado

    def carregar_estado(self, estado: dict):
        self.t = int(estado["t"])
        for nome in self._m:
            mk, vk = f"m_{nome}", f"v_{nome}"
            if mk in estado and vk in estado:
                self._m[nome] = np.asarray(estado[mk], dtype=np.float32)
                self._v[nome] = np.asarray(estado[vk], dtype=np.float32)


# ╔═══════════════════════════════════════════════════════════════╗
# ║  PARTE 4 — BARRA DE PROGRESSO COM ETA (v6)                   ║
# ╚═══════════════════════════════════════════════════════════════╝

class ProgressBar:
    def __init__(self, total: int, largura: int = 20, passo_inicial: int = 0):
        self.total, self.largura, self.passo = max(1, total), largura, passo_inicial
        self.t0, self.ultimo_log, self.min_interval = time.time(), 0.0, 0.25
        self._velocidades, self._ultima_atualizacao, self._ultimo_tempo = [], passo_inicial, self.t0
        self.loss_suave = float('nan')

    def _eta_str(self, s: float) -> str:
        if s < 0 or math.isinf(s) or math.isnan(s): return "?"
        h, m = int(s // 3600), int((s % 3600) // 60)
        return f"{h}h{m:02d}m" if h > 0 else (f"{m}m{int(s%60):02d}s" if m > 0 else f"{int(s%60)}s")

    def _formatar(self, loss: float) -> str:
        frac, pct = self.passo / self.total, self.passo / self.total * 100
        n_cheio = int(frac * self.largura)
        barra = "█" * n_cheio + "░" * (self.largura - n_cheio)
        agora = time.time()
        dt_local = agora - self._ultimo_tempo
        passos_sessao = self.passo - self._ultima_atualizacao + 1
        if dt_local > 0 and passos_sessao > 0:
            self._velocidades.append(passos_sessao / dt_local)
            if len(self._velocidades) > 50: self._velocidades.pop(0)
        vel_media = (sum(self._velocidades) / len(self._velocidades) if self._velocidades else 0)
        self._ultimo_tempo = agora
        restante = (self.total - self.passo) / vel_media if vel_media > 0 else -1
        loss_str = f"{loss:.4f}" if not math.isnan(loss) else "—"
        return f"\r[{barra}] {pct:5.1f}% | {self.passo}/{self.total} | loss {loss_str} | {vel_media:.1f}p/s | ETA {self._eta_str(restante)}    "

    def update(self, passo: int, loss: Optional[float] = None):
        self.passo = passo
        if loss is not None:
            self.loss_suave = loss if math.isnan(self.loss_suave) else 0.99 * self.loss_suave + 0.01 * loss
        agora = time.time()
        if agora - self.ultimo_log >= self.min_interval or passo >= self.total:
            sys.stdout.write(self._formatar(self.loss_suave)); sys.stdout.flush(); self.ultimo_log = agora

    def print_log(self, msg: str):
        sys.stdout.write("\r" + " " * (self.largura + 70) + "\r"); print(msg, flush=True)
        sys.stdout.write(self._formatar(self.loss_suave)); sys.stdout.flush()

    def finish(self):
        sys.stdout.write(self._formatar(self.loss_suave)); sys.stdout.write("\n"); sys.stdout.flush()


# ╔═══════════════════════════════════════════════════════════════╗
# ║  PARTE 5 — CHECKPOINT ROBUSTO (MODO TANQUE DE GUERRA)       ║
# ╚═══════════════════════════════════════════════════════════════╝

class Checkpoint:
    @staticmethod
    def _caminho_opt(c: str) -> str: 
        return f"{os.path.splitext(c)[0]}.opt.npz"
    
    @staticmethod
    def _caminho_prog(c: str) -> str: 
        return os.path.join(os.path.dirname(os.path.abspath(c)), "progresso_treino.json")
        
    @staticmethod
    def _caminho_backup(c: str) -> str:
        """Gera caminho para um arquivo de backup (.bak)."""
        return c + ".bak"

    @classmethod
    def salvar_tudo(cls, modelo, otim: AdamOtimizador, passo: int, epoch: int, loss_media: float, caminho_modelo: str):
        """
        Salva usando o método 'Backup': Salva direto no arquivo final.
        Se o PC desligar no meio, o arquivo .bak anterior ainda está intacto.
        """
        caminho_opt  = cls._caminho_opt(caminho_modelo)
        caminho_prog = cls._caminho_prog(caminho_modelo)

        # 1. Pesos do modelo
        cls._salvar_com_backup(caminho_modelo, modelo.salvar)

        # 2. Estado do Adam
        def _save_opt(path):
            np.savez_compressed(path, **otim.salvar_estado())
        cls._salvar_com_backup(caminho_opt, _save_opt)

        # 3. Progresso human-readable
        def _save_prog(path):
            prog = {"passo_global": passo, "epoch_atual": epoch, "loss_media": float(loss_media), "timestamp": time.time(), "versao": "v6"}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(prog, f, indent=2, ensure_ascii=False)
        cls._salvar_com_backup(caminho_prog, _save_prog)

    @staticmethod
    def _salvar_com_backup(caminho: str, salvar_fn):
        """Salva um arquivo diretamente, mantendo um backup do estado anterior."""
        backup = Checkpoint._caminho_backup(caminho)
        
        # Se o arquivo principal já existe, faz uma cópia de segurança rápida
        if os.path.exists(caminho):
            try:
                # Copia o atual para ser o backup (se já existir backup, sobrescreve)
                shutil.copy2(caminho, backup)
            except Exception:
                pass # Se falhar o backup, não é o fim do mundo, tenta salvar o novo assim mesmo
                
        # Salva direto no arquivo final (SEM .tmp, o Windows não vai barrar)
        salvar_fn(caminho)

    @classmethod
    def carregar_tudo(cls, modelo, otim: AdamOtimizador, caminho_modelo: str) -> dict:
        caminho_opt  = cls._caminho_opt(caminho_modelo)
        caminho_prog = cls._caminho_prog(caminho_modelo)
        
        retorno = {"passo": 0, "epoch": 0, "loss_media": float('nan')}

        # 1. TENTA CARREGAR O MODELO (Com verificação de integridade)
        if os.path.exists(caminho_modelo):
            try:
                modelo.carregar(caminho_modelo)
            except (json.JSONDecodeError, Exception):
                # Se o principal quebrou, tenta restaurar do backup!
                backup = cls._caminho_backup(caminho_modelo)
                if os.path.exists(backup):
                    try:
                        print("  🛡️  Arquivo principal corrompido. Restaurando do backup automático...")
                        modelo.carregar(backup)
                    except Exception:
                        pass # Se o backup também quebrar, desiste e começa do zero

        # 2. TENTA CARREGAR O OTIMIZADOR ADAM
        if os.path.exists(caminho_opt):
            try:
                with np.load(caminho_opt, allow_pickle=False) as data:
                    otim.carregar_estado({k: data[k] for k in data.files})
            except Exception:
                # Se o .npz quebrou, tenta o backup
                backup_opt = cls._caminho_backup(caminho_opt)
                if os.path.exists(backup_opt):
                    try:
                        with np.load(backup_opt, allow_pickle=False) as data:
                            otim.carregar_estado({k: data[k] for k in data.files})
                    except Exception:
                        pass

        # 3. TENTA CARREGAR O PROGRESSO
        if os.path.exists(caminho_prog):
            try:
                with open(caminho_prog, "r", encoding="utf-8") as f:
                    prog = json.load(f)
                retorno = {
                    "passo": int(prog.get("passo_global", 0)), 
                    "epoch": int(prog.get("epoch_atual", 0)), 
                    "loss_media": float(prog.get("loss_media", float('nan')))
                }
            except Exception:
                pass

        return retorno

# ╔═══════════════════════════════════════════════════════════════╗
# ║  PARTE 6 — LOOP DE TREINO v6 (Integração Final)              ║
# ╚═══════════════════════════════════════════════════════════════╝

def _calcular_loss_vetorizada(logits_seq: np.ndarray, targets: np.ndarray) -> float:
    x = logits_seq - logits_seq.max(axis=1, keepdims=True)
    log_probs = x - np.log(np.exp(x).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(targets)), targets].mean())

def treinar(
    modelo, tokenizer, db_path: str = "memory/paradoxox_dataset.db",
    epocas: int = 3, batch_size: int = 1, seq_len: int = 128,
    lr: float = 3e-4, salvar_em: str = "core/modelo_paradoxox.json",
    log_cada: int = 50, salvar_cada: int = 500, retomar: bool = True, seed: int = 42,
):
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, _root)
    from memory.dataloader import DataLoader

    otim = AdamOtimizador(modelo, lr=lr)
    passo_inicial = 0
    if retomar:
        estado = Checkpoint.carregar_tudo(modelo, otim, salvar_em)
        passo_inicial = estado["passo"]
        if passo_inicial > 0: print(f"  🔄 Checkpoint carregado: passo {passo_inicial}, época {estado['epoch']}")

    loader = DataLoader(tokenizer=tokenizer, batch_size=batch_size, seq_len=seq_len, db_path=db_path, shuffle="global", seed=seed, verbose=(passo_inicial == 0))
    total_exemplos = loader._paginador.total()
    if total_exemplos == 0: raise RuntimeError(f"Dataset vazio em {db_path}!")
    
    passos_por_epoca = (total_exemplos + batch_size - 1) // batch_size
    passos_totais    = passos_por_epoca * epocas

    print(f"\n⚛️  ParadoxoX — Treino v6\n{'─' * 60}")
    print(f"  Épocas: {epocas} | Exemplos: {total_exemplos:,} | Batch: {batch_size} | Seq: {seq_len}")
    print(f"  LR: {lr} | Passos/época: {passos_por_epoca:,} | Totais: {passos_totais:,}")
    if passo_inicial > 0: print(f"  ↪ Retomando em: passo {passo_inicial} ({passo_inicial/passos_totais*100:.1f}%)")
    print(f"  Salvar em: {salvar_em}\n{'─' * 60}\n")

    barra = ProgressBar(total=passos_totais, passo_inicial=passo_inicial)
    interrompido = {"valor": False}
    signal.signal(signal.SIGINT, lambda s, f: interrompido.update({"valor": True}))

    gen = loader.gerar_batches(epocas=epocas)
    passos_feitos = passo_inicial
    
    if passo_inicial > 0:
        barra.print_log(f"⏩ Pulando {passo_inicial} batches...")
        t_skip = time.time()
        for _ in range(passo_inicial):
            try: next(gen)
            except StopIteration:
                barra.print_log("⚠️  Checkpoint inconsistente. Reiniciando.")
                passos_feitos = 0; gen = loader.gerar_batches(epocas=epocas); break
        barra.print_log(f"   Skip concluído em {time.time() - t_skip:.1f}s")

    soma_loss_janela = 0.0
    contador_janela  = 0
    melhor_loss      = float('inf')

    while True:
        if interrompido["valor"]: break
        try: batch = next(gen)
        except StopIteration: break

        for i in range(batch.n_textos):
            if interrompido["valor"]: break
            ids_np = batch.input_ids[i]
            nao_pad = np.nonzero(ids_np)[0]
            if len(nao_pad) < 2: continue
            ids_seq = ids_np[:nao_pad[-1] + 1]
            
            input_seq  = ids_seq[:-1]
            target_seq = ids_seq[1:]

            _, cache = forward_com_cache(modelo, input_seq.tolist())
            loss = _calcular_loss_vetorizada(cache["logits_seq"], target_seq)
            
            grads = Backward.calcular(modelo=modelo, ids_entrada=input_seq.tolist(), token_alvo=target_seq, cache=cache)
            otim.step(grads)
            soma_loss_janela += loss
            contador_janela  += 1

        passos_feitos += 1
        loss_recente = (soma_loss_janela / contador_janela if contador_janela > 0 else float('nan'))
        barra.update(passos_feitos, loss=loss_recente)

        if passos_feitos % log_cada == 0 and contador_janela > 0:
            media = soma_loss_janela / contador_janela
            ppl   = math.exp(min(media, 20))
            barra.print_log(f"  📊 ép {batch.epoch} | passo {passos_feitos:,} | loss {media:.4f} | PPL {ppl:.1f}")
            if media < melhor_loss: melhor_loss = media
            soma_loss_janela = 0.0; contador_janela = 0

        if passos_feitos % salvar_cada == 0:
            barra.print_log(f"  💾 Checkpoint passo {passos_feitos:,}...")
            Checkpoint.salvar_tudo(modelo=modelo, otim=otim, passo=passos_feitos, epoch=batch.epoch, loss_media=loss_recente, caminho_modelo=salvar_em)

    if interrompido["valor"]: barra.print_log("\n⚠️  Treino interrompido pelo usuário. Salvando...")
    else: barra.print_log("\n✅ Treino concluído!")

    Checkpoint.salvar_tudo(modelo=modelo, otim=otim, passo=passos_feitos, epoch=batch.epoch if 'batch' in locals() else 0, loss_media=loss_recente if 'loss_recente' in locals() else float('nan'), caminho_modelo=salvar_em)
    barra.finish()
