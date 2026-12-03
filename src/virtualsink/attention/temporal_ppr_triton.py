"""Block-sparse online-softmax attention with log-gate backward on SM80+.

FP32 IEEE dot products and deterministic gather-based K/V backward are used
for the scientific pilot. The backward scans reverse membership; it is a
correctness-first implementation, not an optimized production serving kernel.
No dense token-by-token attention matrix is allocated.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(Q, K, V, IDX, BIAS, SL, SV, OUT, LSE, MASS,
             N: tl.constexpr, H: tl.constexpr, D: tl.constexpr, F: tl.constexpr,
             M: tl.constexpr, S: tl.constexpr, LOCAL: tl.constexpr, W: tl.constexpr,
             BS: tl.constexpr, DD: tl.constexpr, FF: tl.constexpr):
    row, bh = tl.program_id(0), tl.program_id(1)
    qi = row*BS + tl.arange(0, BS)
    di = tl.arange(0, DD)
    fi = tl.arange(0, FF)
    q = tl.load(Q+(bh*N+qi[:, None])*D+di[None, :], (qi[:, None]<N)&(di[None, :]<D), 0)
    sl = tl.load(SL+(bh*N+qi[:, None])*F+fi[None, :], (qi[:, None]<N)&(fi[None, :]<F), -float('inf'))
    # Padded query rows are never stored; finite placeholders avoid NaN math.
    sl = tl.where(qi[:, None]<N, sl, 0.)
    sv = tl.load(SV+((bh%H)*F+fi[:, None])*D+di[None, :], (fi[:, None]<F)&(di[None, :]<D), 0)
    maximum = tl.max(sl, 1)
    ps = tl.exp(sl-maximum[:, None])
    denom = tl.sum(ps, 1)
    sink_denom = denom
    acc = tl.dot(ps, sv, input_precision='ieee')
    for slot in range(S):
        block = tl.load(IDX+(bh*M+row)*S+slot)
        if block >= 0:
            ki = block*BS + tl.arange(0, BS)
            key = tl.load(K+(bh*N+ki[:, None])*D+di[None, :], (ki[:, None]<N)&(di[None, :]<D), 0)
            value = tl.load(V+(bh*N+ki[:, None])*D+di[None, :], (ki[:, None]<N)&(di[None, :]<D), 0)
            bias = tl.load(BIAS+(bh*M+row)*S+slot)
            score = tl.dot(q, tl.trans(key), input_precision='ieee')*(D**-.5)+bias
            valid = (ki[None, :]<N)&(ki[None, :]<=qi[:, None])&((ki[None, :]>qi[:, None]-W)|(slot>=LOCAL))
            score = tl.where(valid, score, -float('inf'))
            updated = tl.maximum(maximum, tl.max(score, 1))
            correction = tl.exp(maximum-updated)
            p = tl.exp(score-updated[:, None])
            acc = acc*correction[:, None]+tl.dot(p, value, input_precision='ieee')
            denom = denom*correction+tl.sum(p, 1)
            sink_denom = sink_denom*correction
            maximum = updated
    tl.store(OUT+(bh*N+qi[:, None])*D+di[None, :], acc/denom[:, None], (qi[:, None]<N)&(di[None, :]<D))
    tl.store(LSE+bh*N+qi, maximum+tl.log(denom), qi<N)
    tl.store(MASS+bh*N+qi, 1-sink_denom/denom, qi<N)


@triton.jit
def _backward_q(Q, K, V, IDX, BIAS, SL, SV, OUT, LSE, DO, DQ, DB, DSL,
                N: tl.constexpr, H: tl.constexpr, D: tl.constexpr, F: tl.constexpr,
                M: tl.constexpr, S: tl.constexpr, LOCAL: tl.constexpr, W: tl.constexpr,
                BS: tl.constexpr, DD: tl.constexpr, FF: tl.constexpr):
    row, bh = tl.program_id(0), tl.program_id(1)
    qi = row*BS+tl.arange(0, BS)
    di = tl.arange(0, DD)
    fi = tl.arange(0, FF)
    ptr = (bh*N+qi[:, None])*D+di[None, :]
    mask = (qi[:, None]<N)&(di[None, :]<D)
    q, do, out = tl.load(Q+ptr, mask, 0), tl.load(DO+ptr, mask, 0), tl.load(OUT+ptr, mask, 0)
    delta = tl.sum(do*out, 1)
    lse = tl.load(LSE+bh*N+qi, qi<N, 0)
    dq = tl.full((BS, DD), 0, tl.float32)
    for slot in range(S):
        block = tl.load(IDX+(bh*M+row)*S+slot)
        db = 0.
        if block >= 0:
            ki = block*BS+tl.arange(0, BS)
            kvptr = (bh*N+ki[:, None])*D+di[None, :]
            kvmask = (ki[:, None]<N)&(di[None, :]<D)
            key, value = tl.load(K+kvptr, kvmask, 0), tl.load(V+kvptr, kvmask, 0)
            score = tl.dot(q, tl.trans(key), input_precision='ieee')*(D**-.5)+tl.load(BIAS+(bh*M+row)*S+slot)
            valid = (qi[:, None]<N)&(ki[None, :]<N)&(ki[None, :]<=qi[:, None])&((ki[None, :]>qi[:, None]-W)|(slot>=LOCAL))
            p = tl.exp(tl.where(valid, score-lse[:, None], -float('inf')))
            ds = p*(tl.dot(do, tl.trans(value), input_precision='ieee')-delta[:, None])
            dq += tl.dot(ds, key, input_precision='ieee')*(D**-.5)
            db = tl.sum(tl.sum(ds, 0), 0)
        tl.store(DB+(bh*M+row)*S+slot, db)
    slptr = (bh*N+qi[:, None])*F+fi[None, :]
    slmask = (qi[:, None]<N)&(fi[None, :]<F)
    sl = tl.load(SL+slptr, slmask, -float('inf'))
    sv = tl.load(SV+((bh%H)*F+fi[:, None])*D+di[None, :], (fi[:, None]<F)&(di[None, :]<D), 0)
    ps = tl.exp(sl-lse[:, None])
    dsl = ps*(tl.dot(do, tl.trans(sv), input_precision='ieee')-delta[:, None])
    tl.store(DSL+slptr, dsl, slmask)
    tl.store(DQ+ptr, dq, mask)


@triton.jit
def _backward_kv(Q, K, V, IDX, BIAS, OUT, LSE, DO, DK, DV,
                 N: tl.constexpr, D: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                 LOCAL: tl.constexpr, W: tl.constexpr, BS: tl.constexpr, DD: tl.constexpr,
                 SS: tl.constexpr):
    block, bh = tl.program_id(0), tl.program_id(1)
    ki = block*BS+tl.arange(0, BS)
    di = tl.arange(0, DD)
    slots = tl.arange(0, SS)
    ptr = (bh*N+ki[:, None])*D+di[None, :]
    mask = (ki[:, None]<N)&(di[None, :]<D)
    key, value = tl.load(K+ptr, mask, 0), tl.load(V+ptr, mask, 0)
    dk, dv = tl.full((BS, DD), 0, tl.float32), tl.full((BS, DD), 0, tl.float32)
    # Fixed source-row accumulation order avoids atomic-add nondeterminism.
    for row in range(block, M):
        selected = tl.load(IDX+(bh*M+row)*S+slots, slots<S, -1)
        member = (selected==block)&(slots<S)
        if tl.sum(member.to(tl.int32), 0) > 0:
            slot = tl.sum(tl.where(member, slots, 0), 0)
            qi = row*BS+tl.arange(0, BS)
            qptr = (bh*N+qi[:, None])*D+di[None, :]
            qmask = (qi[:, None]<N)&(di[None, :]<D)
            q, do, out = tl.load(Q+qptr, qmask, 0), tl.load(DO+qptr, qmask, 0), tl.load(OUT+qptr, qmask, 0)
            lse = tl.load(LSE+bh*N+qi, qi<N, 0)
            delta = tl.sum(do*out, 1)
            score = tl.dot(q, tl.trans(key), input_precision='ieee')*(D**-.5)+tl.load(BIAS+(bh*M+row)*S+slot)
            valid = (qi[:, None]<N)&(ki[None, :]<N)&(ki[None, :]<=qi[:, None])&((ki[None, :]>qi[:, None]-W)|(slot>=LOCAL))
            p = tl.exp(tl.where(valid, score-lse[:, None], -float('inf')))
            ds = p*(tl.dot(do, tl.trans(value), input_precision='ieee')-delta[:, None])
            dk += tl.dot(tl.trans(ds), q, input_precision='ieee')*(D**-.5)
            dv += tl.dot(tl.trans(p), do, input_precision='ieee')
    tl.store(DK+ptr, dk, mask)
    tl.store(DV+ptr, dv, mask)


class _SparseFlash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, blocks, biases, sl, sv, local_count, window, bs):
        q, k, v, blocks, biases, sl, sv = [x.contiguous() for x in (q, k, v, blocks, biases, sl, sv)]
        b, h, n, d = q.shape
        m, s, f = blocks.shape[-2], blocks.shape[-1], sl.shape[-1]
        out, lse, mass = torch.empty_like(q), q.new_empty(b, h, n), q.new_empty(b, h, n)
        meta = dict(N=n, H=h, D=d, F=f, M=m, S=s, LOCAL=local_count, W=window,
                    BS=bs, DD=triton.next_power_of_2(d), FF=max(16, triton.next_power_of_2(f)))
        _forward[(m, b*h)](q, k, v, blocks, biases, sl, sv, out, lse, mass, **meta)
        ctx.save_for_backward(q, k, v, blocks, biases, sl, sv, out, lse)
        ctx.meta = meta
        ctx.mark_non_differentiable(mass)
        return out, mass

    @staticmethod
    def backward(ctx, do, _):
        q, k, v, blocks, biases, sl, sv, out, lse = ctx.saved_tensors
        dq, dk, dv, db, dsl = [torch.empty_like(x) for x in (q, k, v, biases, sl)]
        do = do.contiguous()
        meta = ctx.meta
        grid = (meta['M'], q.shape[0]*q.shape[1])
        _backward_q[grid](q, k, v, blocks, biases, sl, sv, out, lse, do, dq, db, dsl, **meta)
        kvmeta = {key: value for key, value in meta.items() if key not in ('H', 'F', 'FF')}
        _backward_kv[grid](q, k, v, blocks, biases, out, lse, do, dk, dv,
                          SS=triton.next_power_of_2(meta['S']), **kvmeta)
        return dq, dk, dv, None, db, dsl, None, None, None, None


def flash_attention(q, k, v, blocks, biases, local_count, config, sink_logits, sink_values):
    if not q.is_cuda or torch.cuda.get_device_capability(q.device)[0] < 8:
        raise RuntimeError("T-PPR Triton backend requires an SM80+ CUDA allocation")
    if any(x.dtype != torch.float32 for x in (q, k, v, biases, sink_logits, sink_values)):
        raise ValueError("scientific Triton backend currently requires FP32 tensors")
    if config.block_size not in (16, 32, 64) or not 16 <= q.shape[-1] <= 128:
        raise ValueError("supported block sizes: 16/32/64; head dimensions: 16..128")
    if sink_values.requires_grad:
        raise ValueError("sink values must be frozen")
    return _SparseFlash.apply(q, k, v, blocks, biases, sink_logits, sink_values,
                              local_count, config.window, config.block_size)
