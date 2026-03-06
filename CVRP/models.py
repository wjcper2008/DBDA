import torch
import torch.nn as nn
import torch.nn.functional as F

########################################
# ENCODER
########################################

class CVRP_Encoder(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        encoder_layer_num = self.model_params['encoder_layer_num']

        # Embedding layers for depot and nodes
        self.embedding_depot = nn.Linear(2, embedding_dim)
        self.embedding_node = nn.Linear(3, embedding_dim)

        # Dual-Attention Layers
        self.layers = nn.ModuleList([DualAttentionEncoderLayer(**model_params) for _ in range(encoder_layer_num)])

    def forward(self, depot_xy, node_xy_demand, dist):
        # depot_xy.shape: (batch, 1, 2)
        # node_xy_demand.shape: (batch, problem, 3)
        # dist.shape: (batch, problem+1, problem+1)

        # Embed depot and node features
        embedded_depot = self.embedding_depot(depot_xy)  # (batch, 1, embedding)
        embedded_node = self.embedding_node(node_xy_demand)  # (batch, problem, embedding)

        # Concatenate depot and node embeddings
        H0 = torch.cat((embedded_depot, embedded_node), dim=1)  # (batch, problem+1, embedding)

        # Initialize global and sparse branches
        Hg = H0  # Global branch input
        Hs = H0  # Sparse branch input

        # Pass through dual-attention layers
        for layer in self.layers:
            Hg, Hs = layer(Hg, Hs, dist)

        # Return the output of the global branch
        return Hg, Hs  # (batch, problem+1, embedding)


class DualAttentionEncoderLayer(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']

        # Global Branch (Standard MHA Attention + SwiGLU)
        self.global_mha = GlobalMultiHeadAttention(**model_params)
        self.global_swiglu = SwiGLU(**model_params)
        self.global_norm1 = RMSNorm(**model_params)
        self.global_norm2 = RMSNorm(**model_params)

        # Sparse Branch (Top-k Sparse MHA Attention + SwiGLU)
        self.sparse_mha = SparseMultiHeadAttention(**model_params)
        self.sparse_swiglu = SwiGLU(**model_params)
        self.sparse_norm1 = RMSNorm(**model_params)
        self.sparse_norm2 = RMSNorm(**model_params)

	    # Fusion Layer
        self.global_fusion = nn.Linear(embedding_dim, embedding_dim)
        self.sparse_fusion = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, Hg, Hs, dist):
        # Global Branch
        Hg_mha_out = self.global_mha(Hg, Hg, dist)
        Hg_norm1 = self.global_norm1(Hg + Hg_mha_out)
        Hg_swiglu = self.global_swiglu(Hg_norm1)
        Hg_out = self.global_norm2(Hg_norm1 + Hg_swiglu)

        # Sparse Branch
        Hs_mha_out = self.sparse_mha(Hs, Hs, dist)
        Hs_norm1 = self.sparse_norm1(Hs + Hs_mha_out)
        Hs_swiglu = self.sparse_swiglu(Hs_norm1)
        Hs_out = self.sparse_norm2(Hs_norm1 + Hs_swiglu)

        # Fusion Layer
        Hg_final = Hg_out + self.sparse_fusion(Hs_out)
        Hs_final = Hs_out + self.global_fusion(Hg_out)

        return Hg_final, Hs_final


########################################
# DECODER
########################################

class CVRP_Decoder(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        self.Wq_last = nn.Linear(embedding_dim+1, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)

        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)

        self.k = None  # saved key, for multi-head attention
        self.v = None  # saved value, for multi-head_attention
        self.single_head_key = None  # saved, for single-head attention

    def set_kv(self, encoded_nodes):
        # encoded_nodes.shape: (batch, problem+1, embedding)
        head_num = self.model_params['head_num']

        self.k = reshape_by_heads(self.Wk(encoded_nodes), head_num=head_num)
        self.v = reshape_by_heads(self.Wv(encoded_nodes), head_num=head_num)
        # shape: (batch, head_num, problem+1, qkv_dim)
        self.single_head_key = encoded_nodes.transpose(1, 2)
        # shape: (batch, embedding, problem+1)

    def set_q1(self, encoded_q1):
        # encoded_q.shape: (batch, n, embedding)  # n can be 1 or pomo
        head_num = self.model_params['head_num']
        self.q1 = reshape_by_heads(self.Wq_1(encoded_q1), head_num=head_num)
        # shape: (batch, head_num, n, qkv_dim)

    def set_q2(self, encoded_q2):
        # encoded_q.shape: (batch, n, embedding)  # n can be 1 or pomo
        head_num = self.model_params['head_num']
        self.q2 = reshape_by_heads(self.Wq_2(encoded_q2), head_num=head_num)
        # shape: (batch, head_num, n, qkv_dim)

    def forward(self, encoded_last_node, load, cur_dist, cur_theta, xy, norm_demand, ninf_mask):
        # encoded_last_node.shape: (batch, pomo, embedding)
        # load.shape: (batch, pomo)
        # ninf_mask.shape: (batch, pomo, problem)
        head_num = self.model_params['head_num']

        #  Multi-Head Attention
        #######################################################
        input_cat = torch.cat((encoded_last_node, load[:, :, None]), dim=2)
        # shape = (batch, group, EMBEDDING_DIM+1)

        q_last = reshape_by_heads(self.Wq_last(input_cat), head_num=head_num)
        # shape: (batch, head_num, pomo, qkv_dim)

        q = q_last
        # shape: (batch, head_num, pomo, qkv_dim)
        out_concat = multi_head_attention(q, self.k, self.v, rank3_ninf_mask=ninf_mask)
        # shape: (batch, pomo, head_num*qkv_dim)

        mh_atten_out = self.multi_head_combine(out_concat)
        # shape: (batch, pomo, embedding)

        #  Single-Head Attention, for probability calculation
        #######################################################
        score = torch.matmul(mh_atten_out, self.single_head_key)
        # shape: (batch, pomo, problem)

        sqrt_embedding_dim = self.model_params['embedding_dim'] ** 0.5
        logit_clipping = self.model_params['logit_clipping']

        score_scaled = score / sqrt_embedding_dim

        if self.model_params['distance_penalty']:
            local_size = self.model_params['local_size'][0]
            valid_nodes = cur_dist.shape[2]
            dist = cur_dist.clone()
            # Unselected neighbor nodes except depot (depot will be added below)
            mask = ninf_mask.clone()
            # mask depot
            mask[:, :, 0] = float('-inf')
            dist -= mask
            valid_nodes -= mask.isinf().sum(-1).min()

            if local_size > valid_nodes:
                local_size = valid_nodes
            else:
                local_size = local_size
            
            # Zero idx for depot
            depot_idx = torch.zeros(dist.shape[0], dist.shape[1], 1, device=dist.device).long()

            if local_size > 0:
                # Topk except depot, but the idx should add 1 for alignment
                dist_, idx = dist[:, :, 1:].topk(local_size, dim=-1, largest=False)
                # norm factor is computed before depot is added
                if dist_.isinf().any():
                    dist_[dist_.isinf()] = 0.
                norm_idx = dist_.max(-1)[0] != 0
                norm_fac = dist_[norm_idx].max(-1)[0].unsqueeze(-1)

                idx += 1
                # shape: (batch, multi, local)
                # Add depot idx
                idx = torch.cat((depot_idx, idx), dim=-1)
            else:
                # No other nodes can be selected except depot
                idx = depot_idx
                norm_idx = None

            sorted_dist = torch.gather(dist, dim=-1, index=idx)
            # shape: (batch, multi, local)

            # Padding 0
            # Check if there are some dims that require padding
            if sorted_dist.isinf().any():
                sorted_dist[sorted_dist.isinf()] = 0.
            
            if norm_idx is None:
                norm_idx = sorted_dist.max(-1)[0] != 0
                if norm_idx.any():
                    sorted_dist[norm_idx] = sorted_dist[norm_idx] / sorted_dist[norm_idx].max(-1)[0].unsqueeze(-1)    # avoid division by zero
            else:
                sorted_dist[norm_idx] = sorted_dist[norm_idx] / norm_fac

            dist_penalty = - sorted_dist

            out_mat = self.model_params['distance_xi'] * torch.ones(cur_dist.shape, device=cur_dist.device)
            score_scaled += out_mat.scatter_(-1, idx, dist_penalty)

        score_clipped = logit_clipping * torch.tanh(score_scaled)

        score_masked = score_clipped + ninf_mask

        probs = F.softmax(score_masked, dim=2)
        # shape: (batch, pomo, problem)

        return probs


########################################
# NN SUB CLASS / FUNCTIONS
########################################

def _get_encoding(encoded_nodes, node_index_to_pick):
    # encoded_nodes.shape: (batch, problem, embedding)
    # node_index_to_pick.shape: (batch, multi)

    batch_size = node_index_to_pick.size(0)
    pomo_size = node_index_to_pick.size(1)
    embedding_dim = encoded_nodes.size(2)

    gathering_index = node_index_to_pick[:, :, None].expand(batch_size, pomo_size, embedding_dim)
    # shape: (batch, multi, embedding)

    picked_nodes = encoded_nodes.gather(dim=1, index=gathering_index)
    # shape: (batch, multi, embedding)

    return picked_nodes


def reshape_by_heads(qkv, head_num):
    # q.shape: (batch, n, head_num*key_dim)   : n can be either 1 or PROBLEM_SIZE
    if len(qkv.shape) == 4:
        # q.shape: (batch, n, local, head_num * key_dim)
        batch_s = qkv.size(0)
        n1 = qkv.size(1)
        n2 = qkv.size(2)
        q_reshaped = qkv.reshape(batch_s, n1, n2, head_num, -1)
        # shape: (batch, n, local, head_num, key_dim)

        q_transposed = q_reshaped.transpose(2, 3).transpose(1, 2)
        # shape: (batch, head, n, local, key_dim)
    else:
        batch_s = qkv.size(0)
        n = qkv.size(1)

        q_reshaped = qkv.reshape(batch_s, n, head_num, -1)
        # shape: (batch, n, head_num, key_dim)

        q_transposed = q_reshaped.transpose(1, 2)
        # shape: (batch, head_num, n, key_dim)

    return q_transposed


def multi_head_attention(q, k, v, rank2_ninf_mask=None, rank3_ninf_mask=None):
    # q shape: (batch, head_num, n, key_dim)   : n can be either 1 or PROBLEM_SIZE
    # k,v shape: (batch, head_num, problem, key_dim)
    # rank2_ninf_mask.shape: (batch, problem)
    # rank3_ninf_mask.shape: (batch, group, problem)

    batch_s = q.size(0)
    head_num = q.size(1)
    n = q.size(2)
    key_dim = q.size(-1)

    input_s = k.size(2)

    if len(k.shape) == 5:
        # q.shape: (batch, head_num, n, 1, key_dim)
        # k.shape: (batch, head_num, n, local, key_dim)
        score = torch.matmul(q, k.transpose(3, 4)).squeeze(-2)
        # shape: (batch, head_num, n, local)
        input_s = k.size(3)
    else:
        score = torch.matmul(q, k.transpose(2, 3))
        # shape: (batch, head_num, n, problem)
        
    score_scaled = score / torch.sqrt(torch.tensor(key_dim, dtype=torch.float))

    if rank2_ninf_mask is not None:
        score_scaled = score_scaled + rank2_ninf_mask[:, None, None, :].expand(batch_s, head_num, n, input_s)
    if rank3_ninf_mask is not None:
        score_scaled = score_scaled + rank3_ninf_mask[:, None, :, :].expand(batch_s, head_num, n, input_s)

    if len(k.shape) == 5:
        weights = nn.Softmax(dim=3)(score_scaled).unsqueeze(3)
        # shape: (batch, head_num, n, 1, local)
        out = torch.matmul(weights, v).squeeze(3)
        # shape: (batch, head_num, n, key_dim)
        
    else:
        weights = nn.Softmax(dim=3)(score_scaled)
        # shape: (batch, head_num, n, problem)

        out = torch.matmul(weights, v)
        # shape: (batch, head_num, n, key_dim)
        
    out_transposed = out.transpose(1, 2)
    # shape: (batch, n, head_num, key_dim)
    out_concat = out_transposed.reshape(batch_s, n, head_num * key_dim)
    # shape: (batch, n, head_num*key_dim)

    return out_concat


class GlobalMultiHeadAttention(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        # Linear transformations for Query, Key, and Value
        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)

        # Output projection
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)

        # Learnable parameters for distance-awareness
        self.v = nn.Parameter(torch.zeros(head_num))
        self.w = nn.Parameter(torch.zeros(head_num))

    def forward(self, query, key, dist):
        # query shape: (batch, problem+1, embedding_dim)
        # key shape: (batch, problem+1, embedding_dim)
        # dist shape: (batch, problem+1, problem+1)
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        # Linear transformations
        q = self.Wq(query)  # (batch, problem+1, head_num * qkv_dim)
        k = self.Wk(key)  # (batch, problem+1, head_num * qkv_dim)
        v = self.Wv(key)  # (batch, problem+1, head_num * qkv_dim)

        # Reshape to multi-head format
        q = reshape_by_heads(q, head_num=head_num)  # (batch, head_num, problem+1, qkv_dim)
        k = reshape_by_heads(k, head_num=head_num)  # (batch, head_num, problem+1, qkv_dim)
        v = reshape_by_heads(v, head_num=head_num)  # (batch, head_num, problem+1, qkv_dim)

        # Scaled dot-product attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1))  # (batch, head_num, problem+1, problem+1)
        # attn_scores = F.relu(attn_scores)

        R_scaled_list = []

        # Distance-aware adjustment
        for i in range(head_num):
            R_scaled = (1 + torch.exp(self.v[i])) / (1 + torch.exp(self.v[i] - self.w[i] * dist)) - 1
            R_scaled_list.append(R_scaled.unsqueeze(1))

        weight_scaled = torch.cat(R_scaled_list, dim=1)

        # Apply distance scaling to attention scores
        attn_scores = attn_scores + weight_scaled  # (batch, head_num, problem+1, problem+1)
        # attn_scores = attn_scores * weight_scaled

        # Weighted sum of values
        attn_scores = attn_scores / torch.sqrt(torch.tensor(qkv_dim, dtype=torch.float32))

        global_attn = F.softmax(attn_scores, dim=-1)  # (batch, head_num, problem+1, problem+1)
        out = torch.matmul(global_attn, v)  # (batch, head_num, problem+1, qkv_dim)

        # Reshape back to original format
        out = out.transpose(1, 2).reshape(out.size(0), out.size(2), -1)  # (batch, problem+1, head_num * qkv_dim)

        # Output projection
        out = self.multi_head_combine(out)  # (batch, problem+1, embedding_dim)

        return out


class SparseMultiHeadAttention(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        # Linear transformations for Query, Key, and Value
        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)

        # Output projection
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)

        # Learnable parameters for distance-awareness
        self.v = nn.Parameter(torch.zeros(head_num))
        self.w = nn.Parameter(torch.zeros(head_num))

    def top_k_mask(self, attn_scores, k):
        topk_values, _ = torch.topk(attn_scores, k, dim=-1)
        min_topk = topk_values[:, :, :, -1:].expand_as(attn_scores)
        mask = attn_scores >= min_topk
        return attn_scores * mask.float()

    def forward(self, query, key, dist):
        # query.shape: (batch, problem+1, embedding_dim)
        # key.shape: (batch, problem+1, embedding_dim)
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']
        top_k = self.model_params['top_k']  # Top-k for sparse attention

        # Linear transformations
        q = self.Wq(query)  # (batch, problem+1, head_num * qkv_dim)
        k = self.Wk(key)  # (batch, problem+1, head_num * qkv_dim)
        v = self.Wv(key)  # (batch, problem+1, head_num * qkv_dim)

        # Reshape to multi-head format
        q = reshape_by_heads(q, head_num=head_num)  # (batch, head_num, problem+1, qkv_dim)
        k = reshape_by_heads(k, head_num=head_num)  # (batch, head_num, problem+1, qkv_dim)
        v = reshape_by_heads(v, head_num=head_num)  # (batch, head_num, problem+1, qkv_dim)

        # Scaled dot-product attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1))  # (batch, head_num, problem+1, problem+1)
        # attn_scores = F.relu(attn_scores)

        R_scaled_list = []

        # Distance-aware adjustment
        for i in range(head_num):
            R_scaled = (1 + torch.exp(self.v[i])) / (1 + torch.exp(self.v[i] - self.w[i] * dist)) - 1
            R_scaled_list.append(R_scaled.unsqueeze(1))

        weight_scaled = torch.cat(R_scaled_list, dim=1)

        # Apply distance scaling to attention scores
        attn_scores = attn_scores + weight_scaled  # (batch, head_num, problem+1, problem+1)
        # attn_scores = attn_scores * weight_scaled
        
        # Top-k sparse attention
        sparse_attn = self.top_k_mask(attn_scores, top_k)
	
        attn_scores = attn_scores / torch.sqrt(torch.tensor(qkv_dim, dtype=torch.float32))
        sparse_attn = sparse_attn.masked_fill(sparse_attn == 0, float('-inf'))
        sparse_attn = F.softmax(sparse_attn, dim=-1)  # (batch, head_num, problem+1, problem+1)

        # Weighted sum of values
        out = torch.matmul(sparse_attn, v)  # (batch, head_num, problem+1, qkv_dim)

        # Reshape back to original format
        out = out.transpose(1, 2).reshape(out.size(0), out.size(2), -1)  # (batch, problem+1, head_num * qkv_dim)

        # Output projection
        out = self.multi_head_combine(out)  # (batch, problem+1, embedding_dim)

        return out


class SwiGLU(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        ff_hidden_dim = self.model_params['ff_hidden_dim']

        self.W1 = nn.Linear(embedding_dim, ff_hidden_dim)
        self.W2 = nn.Linear(embedding_dim, ff_hidden_dim)
        self.output = nn.Linear(ff_hidden_dim, embedding_dim)

    def forward(self, x):
        return self.output(F.silu(self.W1(x)) * self.W2(x))


class RMSNorm(nn.Module):
    """From https://github.com/meta-llama/llama-models"""

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
