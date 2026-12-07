"""Core MedFG-VQA modules: FreqMemoryFusion (FMF) and Graph-Aware Cross-Attention (GACA)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# DCT helpers
# ---------------------------------------------------------------------------
def dct_matrix(n: int, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal DCT-II matrix C (n x n). Forward: y = x @ C.T, inverse: x = y @ C."""
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    c = torch.cos(math.pi / n * (i + 0.5) * k) * math.sqrt(2.0 / n)
    c[0] /= math.sqrt(2.0)
    return c.to(dtype)


# ---------------------------------------------------------------------------
# FMF
# ---------------------------------------------------------------------------
class FreqMemoryFusion(nn.Module):
    """FreqMemoryFusion (Sec. 3.1).

    X (B, M, D) --DCT over channels--> [F_low (D/2) | F_high (D/2)]
    F_low queries a learnable memory bank M (N, D/2) by cosine similarity,
    top-k entries are softmax-weighted and fused:
        F_low' = λ F_low + (1-λ) Σ softmax(S_k) M_k                   (Eq. 1)
    X_rec = IDCT([F_low' | F_high])
    X_out = X + α f([X, X_rec])                                       (Eq. 2)

    Design notes / interpretation:
      * The memory is N x D/2 in the paper, so the DCT must be along the channel
        axis and "low frequency" = the first D/2 DCT coefficients.
      * Because the IDCT is linear and only F_low changes, we compute
        X_rec = X + (F_low' - F_low) @ C[:D/2]  -- mathematically identical to the
        full IDCT but ~half the FLOPs (set exact_idct=True to use the literal form).
    """

    def __init__(self, dim, memory_size=64, topk=8, lam=0.7, temperature=1.0,
                 alpha_init=0.1, transform="dct", exact_idct=False, learn_temp=False, scale_match=False):
        super().__init__()
        assert dim % 2 == 0
        self.dim, self.half = dim, dim // 2
        self.topk = min(topk, memory_size)
        self.lam = lam
        # Phase 0 found retrieval weights perfectly uniform with tau = 1 (cosines are in [-1, 1])
        # and the retrieved vector negligible next to the feature norm. Two optional fixes:
        #   learn_temp : learnable temperature (init = `temperature`, e.g. 0.07)
        #   scale_match: retrieve unit-norm memory directions, rescaled to ||F_low|| per token
        self.learn_temp, self.scale_match = learn_temp, scale_match
        if learn_temp:
            self.log_tau = nn.Parameter(torch.tensor(math.log(temperature)))
        else:
            self.temperature = temperature
        self.transform = transform
        self.exact_idct = exact_idct

        self.memory = nn.Parameter(torch.empty(memory_size, self.half))
        nn.init.orthogonal_(self.memory)  # [paper] orthogonal init
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.proj = nn.Linear(2 * dim, dim)  # f_theta in Eq. 2
        if transform == "dct":
            self.register_buffer("C", dct_matrix(dim), persistent=False)

    # -- frequency transforms ------------------------------------------------
    def _split(self, x):
        if self.transform == "dct":
            f = x @ self.C.t()
            return f[..., : self.half], f[..., self.half:]
        if self.transform == "fft":
            # rFFT along channels; low band = first D/2 real-valued coeffs packed as (re, im).
            f = torch.fft.rfft(x, dim=-1, norm="ortho")
            q = self.half // 2
            low = torch.cat([f[..., :q].real, f[..., :q].imag], dim=-1)
            return low, f
        return x[..., : self.half], x[..., self.half:]  # "none": identity split

    def _merge(self, x, low, low_new, high):
        if self.transform == "dct":
            if self.exact_idct:
                return torch.cat([low_new, high], -1) @ self.C
            return x + (low_new - low) @ self.C[: self.half]
        if self.transform == "fft":
            q = self.half // 2
            f = high.clone()
            f[..., :q] = torch.complex(low_new[..., :q], low_new[..., q:])
            return torch.fft.irfft(f, n=self.dim, dim=-1, norm="ortho")
        return torch.cat([low_new, high], -1)

    # -- memory retrieval ------------------------------------------------------
    @property
    def tau(self):
        return self.log_tau.exp().clamp(min=1e-3) if self.learn_temp else self.temperature

    def retrieve(self, low, return_all=False):
        q = F.normalize(low, dim=-1)
        m = F.normalize(self.memory, dim=-1)
        sim = q @ m.t()                                    # (B, M, N) cosine
        s_k, idx = sim.topk(self.topk, dim=-1)             # (B, M, k)
        w = torch.softmax(s_k / self.tau, dim=-1)
        if self.scale_match:
            r = (w.unsqueeze(-1) * m[idx]).sum(-2) * low.norm(dim=-1, keepdim=True)
        else:                                              # paper: raw memory vectors
            r = (w.unsqueeze(-1) * self.memory[idx]).sum(-2)
        return (r, w, s_k, idx) if return_all else r

    def forward(self, x):
        in_dtype = x.dtype
        xf = x.float()  # transforms + retrieval in fp32 for numerical stability
        low, high = self._split(xf)
        low_new = self.lam * low + (1 - self.lam) * self.retrieve(low)
        x_rec = self._merge(xf, low, low_new, high).to(in_dtype)
        return x + self.alpha.to(in_dtype) * self.proj(torch.cat([x, x_rec], -1))

    def diversity_loss(self):
        """Eq. 3 on L2-normalised memory (otherwise trivially minimised by shrinking norms)."""
        m = F.normalize(self.memory.float(), dim=-1)
        g = m @ m.t()
        n = g.shape[0]
        off = g - torch.diag_embed(torch.diagonal(g))
        return off.pow(2).sum() / (n * (n - 1))


# ---------------------------------------------------------------------------
# GACA
# ---------------------------------------------------------------------------
def knn_normalized_adjacency(x, k):
    """Dynamic KNN graph (Eq. 4) -> symmetrised, self-looped, D^-1/2 A D^-1/2."""
    B, M, _ = x.shape
    k = min(k, M - 1)
    xn = F.normalize(x.detach().float(), dim=-1)
    sim = xn @ xn.transpose(1, 2)
    eye = torch.eye(M, device=x.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, float("-inf"))           # exclude self from the k neighbours
    idx = sim.topk(k, dim=-1).indices
    A = torch.zeros(B, M, M, device=x.device, dtype=torch.float32)
    A.scatter_(-1, idx, 1.0)
    A = torch.maximum(A, A.transpose(1, 2)) + eye.float()
    d = A.sum(-1).rsqrt()
    return d.unsqueeze(-1) * A * d.unsqueeze(-2)


class GraphAwareCrossAttention(nn.Module):
    """GACA (Sec. 3.2).

    I_attn  = I + MHA(LN(I), LN(T), LN(T))          image queries, text keys/values
    Ã       = norm(sym(KNN(I_attn)))                 Eq. 4
    I_enh   = σ(f(Ã I_attn))                         Eq. 5
    G       = sigmoid(f([I_attn, I_enh]))
    I_fused = G ⊙ I_enh + (1-G) ⊙ I_attn            Eq. 6
    """

    def __init__(self, dim, heads=8, knn_k=8, use_graph=True, use_xattn=True):
        super().__init__()
        self.heads, self.knn_k, self.use_graph, self.use_xattn = heads, knn_k, use_graph, use_xattn
        self.norm_i = nn.LayerNorm(dim)
        self.norm_t = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.o = nn.Linear(dim, dim)
        if use_graph:
            self.gcn = nn.Linear(dim, dim)
            self.gate = nn.Linear(2 * dim, dim)

    def cross_attn(self, img, txt, txt_mask):
        B, M, D = img.shape
        h = self.heads
        q = self.q(self.norm_i(img)).view(B, M, h, D // h).transpose(1, 2)
        k, v = self.kv(self.norm_t(txt)).chunk(2, -1)
        k = k.view(B, -1, h, D // h).transpose(1, 2)
        v = v.view(B, -1, h, D // h).transpose(1, 2)
        attn_mask = None
        if txt_mask is not None:
            attn_mask = txt_mask[:, None, None, :].bool()  # True = attend
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # fused kernel
        return self.o(out.transpose(1, 2).reshape(B, M, D))

    def forward(self, img, txt, txt_mask=None):
        # use_xattn=False -> "graph only" ablation: no question information enters the image tokens
        i_attn = img + self.cross_attn(img, txt, txt_mask) if self.use_xattn else img
        if not self.use_graph:
            return i_attn
        A = knn_normalized_adjacency(i_attn, self.knn_k).to(i_attn.dtype)
        i_enh = F.gelu(self.gcn(A @ i_attn))
        g = torch.sigmoid(self.gate(torch.cat([i_attn, i_enh], -1)))
        return g * i_enh + (1 - g) * i_attn
