"""FlashInfer paged prefill (chunked) + decode smoke test vs SDPA reference."""
import math

import torch
from flashinfer import (
    BatchDecodeWithPagedKVCacheWrapper,
    BatchPrefillWithPagedKVCacheWrapper,
)

torch.manual_seed(0)
DEV, DT, PAGE = "cuda", torch.float16, 256
KVH, QH, HD = 8, 16, 128
SCALE = 1.0 / math.sqrt(HD)
kv_lens, q_lens = [300, 200], [100, 50]

n_pages = sum((L + PAGE - 1) // PAGE for L in kv_lens)
k = torch.randn(n_pages, PAGE, KVH, HD, dtype=DT, device=DEV)
v = torch.randn(n_pages, PAGE, KVH, HD, dtype=DT, device=DEV)

indices, indptr, last = [], [0], []
next_page = 0
for L in kv_lens:
    n = (L + PAGE - 1) // PAGE
    indices.extend(range(next_page, next_page + n))
    next_page += n
    indptr.append(len(indices))
    last.append(L - (n - 1) * PAGE)
indices = torch.tensor(indices, dtype=torch.int32, device=DEV)
indptr = torch.tensor(indptr, dtype=torch.int32, device=DEV)
last = torch.tensor(last, dtype=torch.int32, device=DEV)
qo = torch.tensor([0, q_lens[0], sum(q_lens)], dtype=torch.int32, device=DEV)
q = torch.randn(sum(q_lens), QH, HD, dtype=DT, device=DEV)
ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)


def gather(idx, kv_len):
    pages = indices[indptr[idx]:indptr[idx + 1]].tolist()
    kk = torch.cat([k[p] for p in pages])[:kv_len].float()
    vv = torch.cat([v[p] for p in pages])[:kv_len].float()
    return kk.repeat_interleave(QH // KVH, dim=1), vv.repeat_interleave(QH // KVH, dim=1)


pref = BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD")
pref.plan(qo, indptr, indices, last, QH, KVH, HD, PAGE, causal=True,
          q_data_type=DT, kv_data_type=DT, sm_scale=SCALE)
o = pref.run(q, (k, v))
print("prefill out", tuple(o.shape))

outs, qpos = [], 0
for idx, (L, Q) in enumerate(zip(kv_lens, q_lens)):
    qq = q[qpos:qpos + Q]
    qpos += Q
    kk, vv = gather(idx, L)
    s = torch.einsum("hqd,hld->hql", qq.float().transpose(0, 1), kk.transpose(0, 1)) * SCALE
    mask = torch.ones(Q, L, dtype=torch.bool, device=DEV).tril(diagonal=L - Q)
    p = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
    outs.append(torch.einsum("hql,hld->hqd", p, vv.transpose(0, 1)).transpose(0, 1))
ref = torch.cat(outs).to(DT)
print("prefill max abs diff", (o.float() - ref.float()).abs().max().item())

q1 = torch.randn(2, QH, HD, dtype=DT, device=DEV)
dec = BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
dec.plan(indptr, indices, last, QH, KVH, HD, PAGE,
         q_data_type=DT, kv_data_type=DT)
od = dec.run(q1, (k, v))
print("decode out", tuple(od.shape))
refd = []
for idx, L in enumerate(kv_lens):
    kk, vv = gather(idx, L)
    s = torch.einsum("hqd,hld->hql", q1[idx].float().unsqueeze(1), kk.transpose(0, 1)) * SCALE
    p = torch.softmax(s, dim=-1)
    refd.append(torch.einsum("hql,hld->hqd", p, vv.transpose(0, 1))[:, 0])
refd = torch.stack(refd).to(DT)
print("decode max abs diff", (od.float() - refd.float()).abs().max().item())
