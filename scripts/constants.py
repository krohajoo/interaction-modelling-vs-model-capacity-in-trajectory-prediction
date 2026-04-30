COLOR_MAP = {
    "EgoLSTM": "#4C72B0",
    "SocialLSTM": "#DD8452",
    "SocialAttentionLSTM": "#55A868",
}

SCENE_TITLES = {
    "eth": "ETH",
    "hotel": "Hotel",
    "univ": "Univ",
    "zara1": "Zara1",
    "zara2": "Zara2",
}

SCENE_ORDER = ["eth", "hotel", "univ", "zara1", "zara2"]

METRIC_CANDIDATES = {
    "ade": ["test/ade", "test_ade", "ade"],
    "fde": ["test/fde", "test_fde", "fde"],
    "nl_ade": ["test/nl_ade", "test_nl_ade", "nl_ade"],
}

METRICS = ["ade", "fde", "nl_ade"]

DATASET_ORDER = {
    "eth": 0,
    "hotel": 1,
    "univ": 2,
    "zara1": 3,
    "zara2": 4,
    "Average": 5,
}