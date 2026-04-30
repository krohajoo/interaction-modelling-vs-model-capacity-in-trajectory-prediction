import requests, os
import yaml
from types import SimpleNamespace


def download_github_folder(owner, repo, path, branch="main", out_dir="download"):
    """Recursively downloads all files from a GitHub repository folder via the REST API.

    Only file contents are saved; directory structure is recreated locally.
    """
    api = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={branch}"
    r = requests.get(api)
    r.raise_for_status()

    os.makedirs(out_dir, exist_ok=True)

    for item in r.json():
        if item["type"] == "file":
            data = requests.get(item["download_url"]).content
            with open(os.path.join(out_dir, item["name"]), "wb") as f:
                f.write(data)

        elif item["type"] == "dir":
            download_github_folder(owner, repo, item["path"], branch,
                                   os.path.join(out_dir, item["name"]))
            

def load_config(path):
    """Loads YAML config and returns a SimpleNamespace with dataset, training and model settings."""

    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    folders = raw["folders"]

    return SimpleNamespace(
        root=folders["root"],
        scenes=folders["scenes"],
        splits=folders["splits"],
        training=raw["training"],
        models=raw["models"]
    )


def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_all_params(model):
    return sum(p.numel() for p in model.parameters())