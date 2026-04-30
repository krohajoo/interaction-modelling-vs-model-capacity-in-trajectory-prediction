from torch import nn
import torch


def get_ego_lstm(hidden_size=32, num_layers=1):
    return lambda: EgoLSTM(hidden_size=hidden_size, num_layers=num_layers)


class EgoLSTM(nn.Module):
    """Ego-only LSTM trajectory predictor without social pooling.

    Each agent is encoded independently using its own observed trajectory.

    Input:
    x:  (B, T_obs, A, 2)
    xm: (B, T_obs, A)
    y:  (B, T_pred, A, 2)
    ym: (B, T_pred, A)

    Output:
    params: (B, T_pred, A, 5), representing mu_x, mu_y, sigma_x, sigma_y, rho.
    """
    def __init__(self, hidden_size=32, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embed_fc = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, num_layers=num_layers)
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

        x_flat = x.permute(1, 0, 2, 3).reshape(T, B * A, 2)

        h = torch.zeros(self.num_layers, B * A, H, device=device)
        c = torch.zeros(self.num_layers, B * A, H, device=device)
        state = (h, c)

        for t in range(T):
            m_t = xm[:, t].to(torch.float32).reshape(B * A, 1)
            pos_t_flat = x_flat[t] * m_t

            r_t = self.embed_fc(pos_t_flat)

            h_prev, c_prev = state
            _, (h_new, c_new) = self.lstm(r_t.unsqueeze(0), state)

            mask = m_t.view(1, B * A, 1).bool()
            h = torch.where(mask, h_new, h_prev)
            c = torch.where(mask, c_new, c_prev)
            state = (h, c)

        amask = xm[:, T - 1].to(torch.bool)            # (B, A)
        amask_f = amask.to(torch.float32)
        amask_flat = amask_f.reshape(B * A, 1)

        start_pos = x[:, T - 1] * amask_f[..., None]   # (B, A, 2)

        params = []
        last_params_flat = None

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

            pos_t_flat = pos_in.reshape(B * A, 2)
            r_t = self.embed_fc(pos_t_flat)

            h_prev, c_prev = state
            _, (h_new, c_new) = self.lstm(r_t.unsqueeze(0), state)

            mask = amask_flat.view(1, B * A, 1).bool()
            h = torch.where(mask, h_new, h_prev)
            c = torch.where(mask, c_new, c_prev)
            state = (h, c)

            raw = self.out_fc(state[0][-1])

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

        return torch.stack(params, dim=1)