# Interaction Modeling vs. Model Capacity in Trajectory Prediction 
### A controlled study isolating architectural effects from parameter count in human trajectory prediction

## Motivation
Many trajectory prediction models report improvements from social interaction modeling. However, these comparisons often
confound **architecture** with **model capacity**.
This project explicity tests:
**Do interaction-based models actually outperform ego-centric models when capacity is controlled?**

## Approach
- Parameter-matches comparison across model families (max. ~3% deviation)
- Identical training pipeline for all models
- Evaluation on ETH/UCY
- Multiple random seeds

## Main Result
<p align="">
  <img src="images/ade_vs_capacity.png" width="800">
</p>

### Observations
- Social-LSTM does not consequently outperform Ego-LSTM
- Attention-based models outperform Social-LSTM across capacities
- Increasing model capacity does not realiably improve performance

### Interpretation
Reported improvements from interaction modelling can be partially explained by differences in model capacity, rather than architecture alone.
At the same time, flexible interaction modelling can provide benefits, depending on the scenario.

## Models
Three architectures with increasing interaction complexity: 
- Ego-LSTM: Independent per-agent modeling (no interaction)
- Social-LSTM: Grid-based spatial interaction pooling
- Social-Attention-LSTM: Attention-based interaction modeling over neighbors
All models predict parameters of a **bivariate Gaussian distribution per timestep**: 
$(\mu_x, \mu_y, \sigma_x, \sigma_y, \rho)$

## Dataset
ETH/UCY benchmark including 5 scenes:
- ETH
- Hotel
- Univ
- Zara1
- Zara2

## Training
```bash
python src/main.py --model SocialLSTM --size medium
```

Configuration:
```bash 
config/config.yaml
```

## Evaluation
Metrics:
- ADE (Average Displacement Error)
- FDE (Final Displacement Error)
- NL-ADE (Non-linear ADE)
Aggregate results:
```bash
python scripts/summarize_results.py --root logs --out results/summary.csv
```

## Visualization
Capacity scaling:
```bash
python scripts/plot_capacity.py
```
Scene-wise analysis:
```bash
python scripts/plot_scene_results.py
```

## Project Structure
```bash
project/
├── src/                 # models, training, dataset
├── scripts/             # evaluation and plotting
├── config/              # experiment configuration
├── results/             # summary + plots
├── logs/                # training outputs (not tracked)
└── README.md
```

## Limitations
- Evaluation limited to ETH/UCY (moderate interaction complexity)
- Parameter count is only an approximation of effective capacity

## Writeup
Detailed analysis, full results and discussion:
```bash
summary/Writeup.pdf
```

## Summary
This project provides a **controlled empirical comparison** of:
- model capacity
- interaction modeling complexity
>It shows that architectural improvements in trajectory prediction cannot be interpreted without accounting for model capacity.
