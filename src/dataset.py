import re
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


def flatten(l):
    return [item for sublist in l for item in sublist]


def collate_fn(batch):
    """Pads variable-agent samples and returns tensors in time-major layout.

    Output:
    x:  (B, T_obs, A_max, 2)
    xm: (B, T_obs, A_max)
    y:  (B, T_pred, A_max, 2)
    ym: (B, T_pred, A_max)
    """
    obs_batch, pred_batch = zip(*batch)

    x, xm = zip(*obs_batch)
    y, ym = zip(*pred_batch)

    x = pad_sequence(x, batch_first=True, padding_value=0.0)            # (B, Amax, Tobs, 2)
    xm = pad_sequence(xm, batch_first=True, padding_value=False)        # (B, Amax, Tobs)
    y = pad_sequence(y, batch_first=True, padding_value=0.0)            # (B, Amax, Tp, 2)
    ym = pad_sequence(ym, batch_first=True, padding_value=False)        # (B, Amax, Tp)

    x = x.permute(0, 2, 1, 3)                                           # (B, Tobs, A, 2)
    xm = xm.permute(0, 2, 1)                                            # (B, Tobs, A)
    y = y.permute(0, 2, 1, 3)                                           # (B, Tp, A, 2)
    ym = ym.permute(0, 2, 1)                                            # (B, Tp, A)

    return (x, xm), (y, ym)


class ETHDatasetViewBase(Dataset):
    def __init__(self, view, T_obs, T_pred):
        self.view = view
        self.T_obs = T_obs
        self.T_pred = T_pred

    def __len__(self):
        return len(self.view)

    def __getitem__(self, idx):
        raise NotImplementedError
    

class MaskedETHDatasetView(ETHDatasetViewBase):
    """Dataset view returning observed and prediction windows with validity masks.

    Trajectories are centered per sample using the median position of agents
    valid at the last observed frame.
    """
    def __getitem__(self, idx):
        traj, mask = self.view[idx]

        traj = torch.tensor(traj, dtype=torch.float32)   # (A, T, 2)
        mask = torch.tensor(mask, dtype=torch.bool)      # (A, T)

        valid = mask[:, self.T_obs - 1]                   
        ref = traj[valid, self.T_obs - 1, :].median(dim=0).values  # (2,)

        traj = traj - ref[None, None, :]                  

        return (
            (traj[:, :self.T_obs, :], mask[:, :self.T_obs]),
            (traj[:, self.T_obs:self.T_obs + self.T_pred, :],
             mask[:, self.T_obs:self.T_obs + self.T_pred])
        )


class ETHDataset:
    """Builds ETH/UCY trajectory windows from scene split files.

    If m is False, only fully observed agents are kept.
    If m is True, agents are kept when valid in the last k observed frames;
    missing frames are represented by masks.
    """
    def __init__(self, config, T_obs=8, T_pred=12, m=False, k=3):
        self.root = config.root
        self.scenes = config.scenes
        self.splits = config.splits

        self.T = T_obs + T_pred
        self.T_obs = T_obs
        self.T_pred = T_pred

        self.m = m
        self.k = k

    def _build_view(self, split, fold):
        folder = os.path.join(self.root, fold, split)

        scenes = flatten(self.scenes.values())
        expected = {f"{scene}{self.splits[split]}.txt" for scene in scenes}

        files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f in expected
        ]

        sequences, masks = [], []

        obs_keep_start = max(0, self.T_obs - self.k)  # last k frames in T_obs: [T_obs-k : T_obs)

        for file in files:
            arr = self._parse(file)

            curridx = 0
            curr, last = arr[0, 0], arr[-1, 0]

            while curr + self.T * 10 <= last:
                i = np.searchsorted(arr[:, 0], curr + self.T * 10, side='left')

                uniq = np.unique(arr[curridx:i, 1]).astype(np.int64)
                if len(uniq) == 0:
                    curridx = np.searchsorted(arr[:, 0], curr + 10, side='left')
                    curr += 10
                    continue

                mapping = {int(pid): idx for idx, pid in enumerate(uniq)}

                seqxy = np.zeros((len(uniq), self.T, 2), dtype=np.float32)
                mask = np.zeros((len(uniq), self.T), dtype=bool)

                kptr, j = curridx, 0
                while kptr < i and j < self.T:
                    maxidx = np.searchsorted(arr[:, 0], curr + j * 10, side='right')
                    while kptr < maxidx:
                        pid = int(arr[kptr, 1])
                        mi = mapping.get(pid)
                        if mi is not None:
                            seqxy[mi, j, :] = arr[kptr, 2:4]
                            mask[mi, j] = True
                        kptr += 1
                    j += 1

                if not self.m:
                    keep = np.all(mask, axis=1)
                else:
                    keep = np.all(mask[:, obs_keep_start:self.T_obs], axis=1)

                if not np.any(keep):
                    curridx = np.searchsorted(arr[:, 0], curr + 10, side='left')
                    curr += 10
                    continue

                seqxy = seqxy[keep]
                mask = mask[keep]

                if not self.m:
                    mask = np.ones_like(mask, dtype=bool)

                sequences.append(seqxy)
                masks.append(mask)

                curridx = np.searchsorted(arr[:, 0], curr + 10, side='left')
                curr += 10

        return sequences, masks

    def _parse(self, filepath):
        def count(f):
            return sum(1 for _ in f)

        with open(filepath, "r") as f:
            data = np.zeros((count(f), 4), dtype=np.float32)

            f.seek(0)
            for i, line in enumerate(f):
                parts = re.split(r"\s+", line.strip())
                frame, pid = int(float(parts[0])), int(float(parts[1]))
                x, y = float(parts[2]), float(parts[3])
                data[i] = np.array([frame, pid, x, y], dtype=np.float32)

        data = data[np.lexsort((data[:, 1], data[:, 0]))]
        return data

    def view(self, split, fold):
        sequences, masks = self._build_view(split, fold)
        view = list(zip(sequences, masks))
        return MaskedETHDatasetView(view, self.T_obs, self.T_pred)
    

class LeaveOneOutCV:
    """Yields train, validation and test DataLoaders for leave-one-scene-out CV."""
    
    def __init__(self, config, dataset, batch_size=16, num_workers=0, pin_memory=True):
        self.config = config
        self.dataset = dataset

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

    def __iter__(self):
        for fold in self.config.scenes.keys():
            train = self.dataset.view("train", fold)
            test = self.dataset.view("test", fold)
            val = self.dataset.view("val", fold)

            train_loader = DataLoader(train, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=self.pin_memory, collate_fn=collate_fn)
            val_loader = DataLoader(val, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=self.pin_memory, collate_fn=collate_fn)
            test_loader = DataLoader(test, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=self.pin_memory, collate_fn=collate_fn)

            yield fold, (train_loader, test_loader, val_loader)