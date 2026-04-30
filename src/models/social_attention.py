import torch
from torch import nn


def get_social_attention_lstm(hidden_size=64, num_layers=1):
    return lambda: SocialAttentionLSTM(hidden_size=hidden_size, num_layers=num_layers)


class SocialAttentionLSTM(nn.Module):
    """Social-attention LSTM trajectory predictor.

    Models each agent with temporal edge states, pairwise spatial edge states
    and an attention-weighted aggregation over neighboring agents.

    Input:
    x:  (B, T_obs, A, 2)
    xm: (B, T_obs, A)
    y:  (B, T_pred, A, 2)
    ym: (B, T_pred, A)

    Output:
    params: (B, T_pred, A, 5), representing mu_x, mu_y, sigma_x, sigma_y, rho.
    """
    def __init__(self, hidden_size=64, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.spatial_edge_embed_fc = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU()
        )
        self.spatial_edge_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers
        )

        self.temporal_edge_embed_fc = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU()
        )
        self.temporal_edge_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers
        )

        self.temporal_attn_fc = nn.Linear(hidden_size, hidden_size)
        self.spatial_attn_fc = nn.Linear(hidden_size, hidden_size)

        self.node_embed_fc = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU()
        )
        self.node_h_fc = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.ReLU()
        )
        self.node_lstm = nn.LSTM(
            input_size=2 * hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers
        )

        self.out_fc = nn.Linear(hidden_size, 5)

    def _sample_bivariate(self, mu_x, mu_y, sx, sy, rho):
        eps1 = torch.randn_like(mu_x)
        eps2 = torch.randn_like(mu_x)

        one_minus_r2 = (1.0 - rho * rho).clamp_min(0.0)
        z2 = rho * eps1 + torch.sqrt(one_minus_r2) * eps2

        x = mu_x + sx * eps1
        y = mu_y + sy * z2
        return torch.stack([x, y], dim=-1)

    def _spatial_attention(self, h_temporal, h_spatial, edge_mask):
        B, A, _, H = h_spatial.shape

        q = self.temporal_attn_fc(h_temporal)          # (B, A, H)
        k = self.spatial_attn_fc(h_spatial)            # (B, A, A, H)

        score = torch.sum(k * q[:, :, None, :], dim=-1)   # (B, A, A)

        m = edge_mask.sum(dim=-1, keepdim=True).to(score.dtype)   # (B, A, 1)
        scale = (self.hidden_size ** 0.5)

        score = (m / scale) * score
        score = score.masked_fill(~edge_mask, float("-inf"))

        no_nb = (m == 0)
        score = score.masked_fill(no_nb.expand_as(score), 0.0)

        attn = torch.softmax(score, dim=-1)
        attn = torch.where(edge_mask, attn, torch.zeros_like(attn))

        H_attn = torch.sum(attn[:, :, :, None] * h_spatial, dim=2)   # (B, A, H)
        return H_attn, attn

    def _node_step(self, pos_t, prev_pos_t, amask, edge_states, temp_states, node_states):
        B, A, _ = pos_t.shape
        H = self.hidden_size
        device = pos_t.device

        h_uv, c_uv = edge_states
        h_vv, c_vv = temp_states
        h_v, c_v = node_states

        amask = amask.to(torch.bool)
        amask_f = amask.to(torch.float32)

        # spatial edges
        edge_mask = amask[:, :, None] & amask[:, None, :]
        eye = torch.eye(A, dtype=torch.bool, device=device)[None, :, :]
        edge_mask = edge_mask & (~eye)

        rel = pos_t[:, None, :, :] - pos_t[:, :, None, :]     # (B, A, A, 2)
        e_uv = self.spatial_edge_embed_fc(rel.reshape(B * A * A, 2)).reshape(B, A, A, H)

        h_uv_prev, c_uv_prev = h_uv, c_uv
        _, (h_uv_new, c_uv_new) = self.spatial_edge_lstm(
            e_uv.reshape(1, B * A * A, H),
            (h_uv_prev, c_uv_prev)
        )

        edge_mask_flat = edge_mask.reshape(1, B * A * A, 1)
        h_uv = torch.where(edge_mask_flat, h_uv_new, h_uv_prev)
        c_uv = torch.where(edge_mask_flat, c_uv_new, c_uv_prev)
        h_uv_last = h_uv[-1].reshape(B, A, A, H)

        # temporal edges
        delta = pos_t - prev_pos_t
        e_vv = self.temporal_edge_embed_fc(delta.reshape(B * A, 2)).reshape(B, A, H)

        h_vv_prev, c_vv_prev = h_vv, c_vv
        _, (h_vv_new, c_vv_new) = self.temporal_edge_lstm(
            e_vv.reshape(1, B * A, H),
            (h_vv_prev, c_vv_prev)
        )

        amask_flat = amask.reshape(1, B * A, 1)
        h_vv = torch.where(amask_flat, h_vv_new, h_vv_prev)
        c_vv = torch.where(amask_flat, c_vv_new, c_vv_prev)
        h_vv_last = h_vv[-1].reshape(B, A, H)

        # attention
        H_attn, attn = self._spatial_attention(h_vv_last, h_uv_last, edge_mask)

        # node rnn
        e_v = self.node_embed_fc((pos_t * amask_f[..., None]).reshape(B * A, 2)).reshape(B, A, H)
        a_v = self.node_h_fc(torch.cat([h_vv_last, H_attn], dim=-1).reshape(B * A, 2 * H)).reshape(B, A, H)

        node_in = torch.cat([e_v, a_v], dim=-1).reshape(1, B * A, 2 * H)

        h_v_prev, c_v_prev = h_v, c_v
        _, (h_v_new, c_v_new) = self.node_lstm(node_in, (h_v_prev, c_v_prev))

        h_v = torch.where(amask_flat, h_v_new, h_v_prev)
        c_v = torch.where(amask_flat, c_v_new, c_v_prev)

        return (h_uv, c_uv), (h_vv, c_vv), (h_v, c_v), attn

    def forward(self, x, xm, y, ym, teacher_forcing=False, sample=False):
        B, T, A, _ = x.shape
        _, Tp, _, _ = y.shape

        device = x.device
        H = self.hidden_size

        h_uv = torch.zeros(self.num_layers, B * A * A, H, device=device)
        c_uv = torch.zeros(self.num_layers, B * A * A, H, device=device)

        h_vv = torch.zeros(self.num_layers, B * A, H, device=device)
        c_vv = torch.zeros(self.num_layers, B * A, H, device=device)

        h_v = torch.zeros(self.num_layers, B * A, H, device=device)
        c_v = torch.zeros(self.num_layers, B * A, H, device=device)

        edge_states = (h_uv, c_uv)
        temp_states = (h_vv, c_vv)
        node_states = (h_v, c_v)

        # encoder
        for t in range(T):
            pos_t = x[:, t]
            prev_pos_t = x[:, t - 1] if t > 0 else x[:, t]
            amask_t = xm[:, t]

            edge_states, temp_states, node_states, _ = self._node_step(
                pos_t, prev_pos_t, amask_t, edge_states, temp_states, node_states
            )

        amask = xm[:, T - 1].to(torch.bool)
        amask_f = amask.to(torch.float32)

        start_pos = x[:, T - 1] * amask_f[..., None]

        params = []
        last_params_flat = None
        prev_pos = x[:, T - 2] if T > 1 else x[:, T - 1]

        for t in range(Tp):
            if t == 0:
                pos_in = start_pos
            else:
                if teacher_forcing:
                    pos_in = y[:, t - 1] * amask_f[..., None]
                else:
                    mu_x = last_params_flat[:, 0]
                    mu_y = last_params_flat[:, 1]

                    if sample:
                        sx = last_params_flat[:, 2]
                        sy = last_params_flat[:, 3]
                        rho = last_params_flat[:, 4]
                        pos_in = self._sample_bivariate(mu_x, mu_y, sx, sy, rho).reshape(B, A, 2)
                    else:
                        pos_in = torch.stack([mu_x, mu_y], dim=-1).reshape(B, A, 2)

                    pos_in = pos_in * amask_f[..., None]

            edge_states, temp_states, node_states, _ = self._node_step(
                pos_in, prev_pos, amask, edge_states, temp_states, node_states
            )

            raw = self.out_fc(node_states[0][-1])   # (B*A, 5)

            pos_flat = pos_in.reshape(B * A, 2)
            mu_x = pos_flat[:, 0] + raw[:, 0]
            mu_y = pos_flat[:, 1] + raw[:, 1]

            log_sx = raw[:, 2].clamp(min=-5, max=1)
            sx = torch.exp(log_sx)

            log_sy = raw[:, 3].clamp(min=-5, max=1)
            sy = torch.exp(log_sy)

            rho = torch.tanh(raw[:, 4])

            p = torch.stack([mu_x, mu_y, sx, sy, rho], dim=-1)
            last_params_flat = p
            params.append(p.reshape(B, A, 5))

            prev_pos = pos_in

        return torch.stack(params, dim=1)