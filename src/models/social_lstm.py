import torch
from torch import nn


def get_social_lstm(hidden_size=32, num_layers=1, N=32, n=8):
    return lambda: SocialLSTM(hidden_size=hidden_size, num_layers=num_layers, N=N, n=n)


class SocialPooling(nn.Module):
    """Aggregates neighboring hidden states into an n x n spatial grid per agent.

    Positions are interpreted relative to each target agent within an N x N region.
    Invalid agents and self-interactions are excluded.
    """
    def __init__(self, N=32, n=8):
        super().__init__()
        self.N = N
        self.n = n
        self.cell_size = self.N / self.n

    def forward(self, x, pos, amask=None):  # x:(B,A,D), pos:(B,A,2), amask:(B,A) optional
        device = x.device
        B, A, D = x.shape
        n = self.n

        C = pos[:, None, :, :] - pos[:, :, None, :]     # (B,A,A,2): pos[j] - pos[i]
        C = C + (self.N / 2)

        mask = (
            (C[..., 0] >= 0) & (C[..., 0] < self.N) &
            (C[..., 1] >= 0) & (C[..., 1] < self.N)
        )

        eye = torch.eye(A, dtype=torch.bool, device=device)[None, :, :]
        mask = mask & ~eye

        if amask is not None:
            amask = amask.to(torch.bool)
            mask = mask & (amask[:, :, None] & amask[:, None, :])

        cx = torch.floor_divide(C[..., 0], self.cell_size).to(torch.long)  # (B,A,A)
        cy = torch.floor_divide(C[..., 1], self.cell_size).to(torch.long)

        b, i, j = mask.nonzero(as_tuple=True)            # alle gültigen Kanten
        gxv = cx[b, i, j]
        gyv = cy[b, i, j]

        pool = torch.zeros((B, A, n, n, D), device=device)

        # Flatten: (B*A*n*n, D)
        pool_flat = pool.view(B * A * n * n, D)

        base = b * (A * n * n) + i * (n * n) + gxv * n + gyv  # (E,)
        pool_flat.scatter_add_(0, base[:, None].expand(-1, D), x[b, j])

        return pool
    
    
class SocialLSTM(nn.Module):
    """Social LSTM trajectory predictor with grid-based pooling.

    Input:
    x:  (B, T_obs, A, 2)
    xm: (B, T_obs, A)
    y:  (B, T_pred, A, 2)
    ym: (B, T_pred, A)

    Output:
    params: (B, T_pred, A, 5), representing mu_x, mu_y, sigma_x, sigma_y, rho.
    """
    def __init__(self, hidden_size=32, num_layers=1, N=32, n=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.spool = SocialPooling(N=N, n=n)

        self.embed_fc = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU()
        )

        self.pool_fc = nn.Sequential(
            nn.Linear(n*n*hidden_size, hidden_size),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(input_size=2*hidden_size, hidden_size=hidden_size, num_layers=num_layers)
        self.out_fc = nn.Linear(hidden_size, 5)

    def _sample_bivariate(self, mu_x, mu_y, sx, sy, rho):
        eps1 = torch.randn_like(mu_x)
        eps2 = torch.randn_like(mu_x)

        one_minus_r2 = (1.0 - rho * rho).clamp_min(0.0)

        z2 = rho * eps1 + torch.sqrt(one_minus_r2) * eps2
        x = mu_x + sx * eps1
        y = mu_y + sy * z2
        return torch.stack([x, y], dim=-1)

    def forward(self, x, xm, y, ym, teacher_forcing=False, sample=False):
        B, T, A, _ = x.shape
        _, Tp, _, _ = y.shape

        device = x.device
        H = self.hidden_size

        x_flat = x.permute(1, 0, 2, 3).reshape(T, B*A, 2)

        h = torch.zeros(self.num_layers, B*A, H, device=device)
        c = torch.zeros(self.num_layers, B*A, H, device=device)
        state = (h, c)

        for t in range(T):
            m_t = xm[:, t].to(torch.float32)
            m_flat = m_t.reshape(B*A, 1)

            pos_t_flat = x_flat[t] * m_flat
            r_t = self.embed_fc(pos_t_flat)

            h_last = state[0][-1].reshape(B, A, H)
            pos_agents = x[:, t]
            
            pooled = self.spool(h_last, pos_agents, amask=xm[:, t])     # (B,A,n,n,H)
            p_t = pooled.reshape(B * A, -1)
            p_t = self.pool_fc(p_t)

            e_t = torch.cat([r_t, p_t], dim=-1)

            h_prev, c_prev = state
            _, (h_new, c_new) = self.lstm(e_t.unsqueeze(0), state)

            mask = m_flat.view(1, B*A, 1).bool()
            h = torch.where(mask, h_new, h_prev)
            c = torch.where(mask, c_new, c_prev)
            state = (h, c)

        amask = xm[:, T-1].to(torch.bool)           # (B, A)
        amask_f = amask.to(torch.float32)
        amask_flat = amask_f.reshape(B*A, 1)

        start_pos = x[:, T-1] * amask_f[..., None]  # (B, A, 2)

        params = []
        last_params_flat = None

        for t in range(Tp):
            if t == 0:
                pos_in = start_pos
            else:
                if teacher_forcing:
                    pos_in = y[:, t-1] * amask_f[..., None]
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

            pos_t_flat = pos_in.reshape(B*A, 2)
            r_t = self.embed_fc(pos_t_flat)

            h_last = state[0][-1].reshape(B, A, H)

            pooled = self.spool(h_last, pos_in, amask=amask)            # (B,A,n,n,H)
            p_t = pooled.reshape(B * A, -1)
            p_t = self.pool_fc(p_t)

            e_t = torch.cat([r_t, p_t], dim=-1)

            h_prev, c_prev = state
            _, (h_new, c_new) = self.lstm(e_t.unsqueeze(0), state)

            mask = amask_flat.view(1, B*A, 1).bool()
            h = torch.where(mask, h_new, h_prev)
            c = torch.where(mask, c_new, c_prev)
            state = (h, c)

            raw = self.out_fc(state[0][-1])

            pos_flat = pos_in.reshape(B*A, 2)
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

        return torch.stack(params, dim=1)