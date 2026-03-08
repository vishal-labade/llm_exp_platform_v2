
# Experiment Methodology

The experimentation framework follows a randomized A/B testing design.

![alt text](experiment_pipeline_corrected.png)


## Pipeline

1. Experiment configuration
2. Conversation simulation
3. JSONL log generation
4. Metric computation
5. Experiment analysis
6. Leaderboard + plots

## Treatment vs Control

Each conversation is randomly assigned to either:

- Control configuration
- Treatment configuration

The two arms differ in model parameters such as prompt strategy, temperature, or model size.

## Outcome Variable

The primary outcome metric is the Response Quality Index (RQI).

Average Treatment Effect (ATE) is estimated as:

$$
ATE = E[RQI | treatment] − E[RQI | control]

$$

## Variance Reduction

To improve statistical efficiency, CUPED variance reduction is applied.

$$
RQI_CUPED = RQI − θ(pre\_metric − mean\_pre\_metric)
$$

Where θ is estimated using covariance between pre-experiment metrics and outcomes.

## Confidence Intervals

Treatment effects are reported with 95% confidence intervals using standard error estimates.

This framework mirrors experimentation systems used in large-scale product platforms.