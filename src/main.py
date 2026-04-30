import argparse

from utils import load_config
from dataset import ETHDataset, LeaveOneOutCV
from train import train
from models.ego import EgoLSTM
from models.social_lstm import SocialLSTM
from models.social_attention import SocialAttentionLSTM


MODEL_REGISTRY = {
    "EgoLSTM": EgoLSTM,
    "SocialLSTM": SocialLSTM,
    "SocialAttentionLSTM": SocialAttentionLSTM,
}


def make_model_fn(model_name, model_cfg):
    model_cls = MODEL_REGISTRY[model_name]
    return lambda: model_cls(**model_cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--model", required=True, choices=MODEL_REGISTRY.keys())
    parser.add_argument("--size", required=True, choices=["small", "medium", "large"])
    args = parser.parse_args()

    cfg = load_config(args.config)

    dataset = ETHDataset(cfg)
    cv = LeaveOneOutCV(
        cfg,
        dataset,
        batch_size=cfg.training["batch_size"],
        num_workers=cfg.training.get("num_workers", 0),
        pin_memory=cfg.training.get("pin_memory", True),
    )

    model_cfg = cfg.models[args.size][args.model]
    model_fn = make_model_fn(args.model, model_cfg)

    results = train(
        model_fn,
        cv,
        seeds=tuple(cfg.training["seeds"]),
        H=model_cfg["hidden_size"],
    )

    print(results)


if __name__ == "__main__":
    main()