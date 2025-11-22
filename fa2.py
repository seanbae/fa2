from einops import einsum
from jaxtyping import Float
import torch
from torch import Tensor
import triton
import triton.language as tl

import math


def cdiv(a, b):
    return math.ceil(a / b)


# Vanilla baseline.
class TorchAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, Q: Float[Tensor, "... Nq d"], K: Float[Tensor, "... Nk d"], V: Float[Tensor, "... Nk d"], is_causal=False
    ):
        d = Q.shape[-1]

        S: Float[Tensor, "... Nq Nk"] = einsum(Q, K, "... Nq d, ... Nk d -> ... Nq Nk") / (d**0.5)
        P: Float[Tensor, "... Nq Nk"] = torch.softmax(S, dim=-1)
        O: Float[Tensor, "... Nq d"] = einsum(P, V, "... Nq Nk, ... Nk d -> ... Nq d")
        L: Float[Tensor, "... Nq"] = torch.logsumexp(S, dim=-1)

        ctx.save_for_backward(L, Q, K, V, O)

        return O

    @staticmethod
    def backward(ctx, dO: Float[Tensor, "... Nq d"]):
        raise NotImplementedError


# FA2 in PyTorch.
class TorchFlashAttention2(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, Q: Float[Tensor, "... Nq d"], K: Float[Tensor, "... Nk d"], V: Float[Tensor, "... Nk d"], is_causal=False
    ):
        Bq = 32
        Bk = 32

        d = Q.shape[-1]
        inv_d_sqrt = 1.0 / (d**0.5)

        Nq = Q.shape[-2]
        Nk = K.shape[-2]

        Tq = cdiv(Nq, Bq)
        Tk = cdiv(Nk, Bk)

        O: Float[Tensor, "... Nq d"] = torch.empty_like(Q)
        L: Float[Tensor, "... Nq"] = torch.empty(*Q.shape[:-1])

        for i in range(Tq):
            q_start = i * Bq
            q_end = q_start + Bq

            Qi: Float[Tensor, "... Bq d"] = Q[..., q_start:q_end, :]
            Oij: Float[Tensor, "... Bq d"] = torch.zeros(Bq, d)
            lij: Float[Tensor, "... Bq"] = torch.zeros(Bq)
            mij: Float[Tensor, "... Bq"] = torch.full((Bq,), float("-inf"))

            for j in range(Tk):
                kv_start = j * Bk
                kv_end = kv_start + Bk

                Kj: Float[Tensor, "... Bk d"] = K[..., kv_start:kv_end, :]
                Vj: Float[Tensor, "... Bk d"] = V[..., kv_start:kv_end, :]

                Sij: Float[Tensor, "... Bq Bk"] = einsum(Qi, Kj, "... Bq d, ... Bk d -> ... Bq Bk") * inv_d_sqrt
                mij_prev = mij
                mij: Float[Tensor, "... Bq"] = torch.maximum(mij_prev, Sij.max(dim=-1).values)
                Pij: Float[Tensor, "... Bq Bk"] = torch.exp(Sij - mij.unsqueeze(-1))  # for bc

                exp_mi_diff: Float[Tensor, "... Bq"] = torch.exp(mij_prev - mij)

                lij: Float[Tensor, "... Bq"] = exp_mi_diff * lij + Pij.sum(dim=-1)
                Oij = exp_mi_diff[..., :, None] * Oij + einsum(Pij, Vj, "... Bq Bk, ... Bk d -> ... Bq d")

            Oi = (1.0 / lij)[..., :, None] * Oij
            Li = mij + torch.log(lij)

            O[..., q_start:q_end, :] = Oi
            L[..., q_start:q_end] = Li

        ctx.save_for_backward(L, Q, K, V, O)

        return O

    @staticmethod
    def backward(ctx, dO: Float[Tensor, "... Nq d"]):
        L, Q, K, V, O = ctx.saved_tensors

        D: Float[Tensor, "... Nq"] = (O * dO).sum(dim=-1)

        d = Q.shape[-1]
        inv_d_sqrt = 1.0 / (d**0.5)

        S = einsum(Q, K, "... Nq d, ... Nk d -> ... Nq Nk") * inv_d_sqrt

        P: Float[Tensor, "... Nq Nk"] = torch.exp(S - L[..., None])
        dV = einsum(P, dO, "... Nq Nk, ... Nq d -> ... Nk d")
        dP = einsum(dO, V, "... Nq d, ... Nk d -> ... Nq Nk")
        dS = P * (dP - D[..., None])

        dQ = einsum(dS, K, "... Nq Nk, ... Nk d -> ... Nq d") * inv_d_sqrt
        dK = einsum(dS, Q, "... Nq Nk, ... Nq d -> ... Nk d") * inv_d_sqrt

        return dQ, dK, dV, None


@triton.jit
def flash_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    L_ptr,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_lb,
    stride_lq,
    N_QUERIES,
    N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),  # TODO
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),  # TODO
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")

    q_indices = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)

    Oij = tl.zeros(shape=(Q_TILE_SIZE, D), dtype=tl.float32)
    lij = tl.zeros(shape=(Q_TILE_SIZE,), dtype=tl.float32)
    mij = tl.full(shape=(Q_TILE_SIZE,), value=float("-inf"), dtype=tl.float32)

    for j in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        Kj = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        Vj = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

        Sij = tl.dot(Qi, tl.trans(Kj)) * scale

        mij_prev = mij

        mij = tl.maximum(mij_prev, tl.max(Sij, axis=-1))  # or dim=1
        Pij = tl.exp(Sij - mij[:, None])

        if is_causal:
            k_indices = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            mask = q_indices[:, None] >= k_indices[None, :]
            Pij = tl.where(mask, Pij, 0.0)

        exp_mi_diff = tl.exp(mij_prev - mij)
        lij = exp_mi_diff * lij + tl.sum(Pij, axis=-1)
        Oij = exp_mi_diff[:, None] * Oij
        Oij = tl.dot(Pij.to(Vj.type.element_ty), Vj, acc=Oij)

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    attn = (1.0 / lij)[:, None] * Oij
    softmax_lse = mij + tl.log(lij)

    tl.store(O_block_ptr, attn, boundary_check=(0, 1))
    tl.store(L_block_ptr, softmax_lse, boundary_check=(0,))


@triton.jit
def flash_bwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    dO_ptr,
    L_ptr,
    dQ_ptr,
    dK_ptr,
    dV_ptr,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_dob,
    stride_doq,
    stride_dod,
    stride_lb,
    stride_lq,
    stride_dqb,
    stride_dqq,
    stride_dqd,
    stride_dkb,
    stride_dkk,
    stride_dkd,
    stride_dvb,
    stride_dvk,
    stride_dvd,
    N_QUERIES,
    N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    key_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    dQ_block_ptr = tl.make_block_ptr(
        dQ_ptr + batch_index * stride_dqb,
        shape=(N_QUERIES, D),
        strides=(stride_dqq, stride_dqd),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    dK_block_ptr = tl.make_block_ptr(
        dK_ptr + batch_index * stride_dkb,
        shape=(N_KEYS, D),
        strides=(stride_dkk, stride_dkd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    dV_block_ptr = tl.make_block_ptr(
        dV_ptr + batch_index * stride_dvb,
        shape=(N_KEYS, D),
        strides=(stride_dvk, stride_dvd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_index * stride_dob,
        shape=(N_QUERIES, D),
        strides=(stride_doq, stride_dod),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(0,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    Kj = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    Vj = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

    dKj = tl.zeros(shape=(K_TILE_SIZE, D), dtype=tl.float32)
    dVj = tl.zeros(shape=(K_TILE_SIZE, D), dtype=tl.float32)

    key_tile_start = key_tile_index * K_TILE_SIZE
    k_indices = key_tile_start + tl.arange(0, K_TILE_SIZE)[None, :]

    for i in range(tl.cdiv(N_QUERIES, Q_TILE_SIZE)):
        q_tile_start = i * Q_TILE_SIZE

        Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
        Oi = tl.load(O_block_ptr, boundary_check=(0, 1), padding_option="zero")
        dOi = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
        Li = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")

        Di = tl.sum(Oi * dOi, axis=-1)

        Sij = tl.dot(Qi, tl.trans(Kj)) * scale
        Pij = tl.exp(Sij - Li[:, None])

        if is_causal:
            q_indices = q_tile_start + tl.arange(0, Q_TILE_SIZE)[:, None]
            causal_mask = q_indices >= k_indices
            Pij = tl.where(causal_mask, Pij, 0.0)

        dVj = tl.dot(tl.trans(Pij), dOi, acc=dVj)
        dPij = tl.dot(dOi, tl.trans(Vj))
        dSij = Pij * (dPij - Di[:, None]) * scale

        dQi_update = tl.dot(dSij, Kj)

        q_offsets = q_tile_start + tl.arange(0, Q_TILE_SIZE)[:, None]
        d_offsets = tl.arange(0, D)[None, :]
        mask = (q_offsets < N_QUERIES) & (d_offsets < D)
        q_ptrs = dQ_ptr + batch_index * stride_dqb + q_offsets * stride_dqq + d_offsets * stride_dqd

        tl.atomic_add(q_ptrs, dQi_update, mask=mask)

        dKj = tl.dot(tl.trans(dSij), Qi, acc=dKj)

        Q_block_ptr = Q_block_ptr.advance((Q_TILE_SIZE, 0))
        dQ_block_ptr = dQ_block_ptr.advance((Q_TILE_SIZE, 0))
        O_block_ptr = O_block_ptr.advance((Q_TILE_SIZE, 0))
        dO_block_ptr = dO_block_ptr.advance((Q_TILE_SIZE, 0))
        L_block_ptr = L_block_ptr.advance((Q_TILE_SIZE,))

    tl.store(dK_block_ptr, dKj, boundary_check=(0, 1))
    tl.store(dV_block_ptr, dVj, boundary_check=(0, 1))


# FA2 in Triton.
class TritonFlashAttention2(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, Q: Float[Tensor, "... Nq d"], K: Float[Tensor, "... Nk d"], V: Float[Tensor, "... Nk d"], is_causal=False
    ):
        n_queries = Q.shape[-2]
        n_keys = K.shape[-2]

        d = Q.shape[-1]
        scale = 1.0 / (d**0.5)

        batch_size = Q.shape[0]

        # allocate return tensors
        O = torch.empty_like(Q, device=Q.device)
        L = torch.empty(*Q.shape[:-1], device=Q.device)

        ctx.Q_TILE_SIZE = 32
        ctx.K_TILE_SIZE = 32
        ctx.is_causal = is_causal

        Tq = cdiv(n_queries, ctx.Q_TILE_SIZE)

        flash_fwd_kernel[(Tq, batch_size)](
            Q_ptr=Q,
            K_ptr=K,
            V_ptr=V,
            O_ptr=O,
            L_ptr=L,
            stride_qb=Q.stride(0),
            stride_qq=Q.stride(1),
            stride_qd=Q.stride(2),
            stride_kb=K.stride(0),
            stride_kk=K.stride(1),
            stride_kd=K.stride(2),
            stride_vb=V.stride(0),
            stride_vk=V.stride(1),
            stride_vd=V.stride(2),
            stride_ob=O.stride(0),
            stride_oq=O.stride(1),
            stride_od=O.stride(2),
            stride_lb=L.stride(0),
            stride_lq=L.stride(1),
            N_QUERIES=n_queries,
            N_KEYS=n_keys,
            scale=scale,
            D=d,
            Q_TILE_SIZE=ctx.Q_TILE_SIZE,
            K_TILE_SIZE=ctx.K_TILE_SIZE,
            is_causal=is_causal,
        )

        ctx.save_for_backward(L, Q, K, V, O)

        return O

    @staticmethod
    def backward(ctx, dO: Float[Tensor, "... Nq d"]):
        L, Q, K, V, O = ctx.saved_tensors

        n_queries = Q.shape[-2]
        n_keys = K.shape[-2]

        d = Q.shape[-1]
        scale = 1.0 / (d**0.5)

        batch_size = Q.shape[0]

        dQ = torch.zeros_like(Q)
        dK = torch.zeros_like(K)
        dV = torch.zeros_like(V)

        Tk = cdiv(n_keys, ctx.K_TILE_SIZE)
        flash_bwd_kernel[(Tk, batch_size)](
            Q_ptr=Q,
            K_ptr=K,
            V_ptr=V,
            O_ptr=O,
            dO_ptr=dO,
            L_ptr=L,
            dQ_ptr=dQ,
            dK_ptr=dK,
            dV_ptr=dV,
            stride_qb=Q.stride(0),
            stride_qq=Q.stride(1),
            stride_qd=Q.stride(2),
            stride_kb=K.stride(0),
            stride_kk=K.stride(1),
            stride_kd=K.stride(2),
            stride_vb=V.stride(0),
            stride_vk=V.stride(1),
            stride_vd=V.stride(2),
            stride_ob=O.stride(0),
            stride_oq=O.stride(1),
            stride_od=O.stride(2),
            stride_dob=dO.stride(0),
            stride_doq=dO.stride(1),
            stride_dod=dO.stride(2),
            stride_lb=L.stride(0),
            stride_lq=L.stride(1),
            stride_dqb=dQ.stride(0),
            stride_dqq=dQ.stride(1),
            stride_dqd=dQ.stride(2),
            stride_dkb=dK.stride(0),
            stride_dkk=dK.stride(1),
            stride_dkd=dK.stride(2),
            stride_dvb=dV.stride(0),
            stride_dvk=dV.stride(1),
            stride_dvd=dV.stride(2),
            N_QUERIES=n_queries,
            N_KEYS=n_keys,
            scale=scale,
            D=d,
            Q_TILE_SIZE=ctx.Q_TILE_SIZE,
            K_TILE_SIZE=ctx.K_TILE_SIZE,
            is_causal=ctx.is_causal,
        )

        return dQ, dK, dV, None
