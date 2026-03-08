

1. Run the Experiment:

```
    python -m scripts.run_experiment \
        --experiment-config config/experiment.yaml \
        --personas-config config/personas.yaml \
        --tasks-config config/tasks.yaml

```

2. Calculate results:

```
    python -m scripts.compute_metrics \
        --experiment-config config/experiment.yaml

```

3. Run experiment analysis:

```
    python -m scripts.analyze_experiment \
        --experiment-config config/experiment.yaml \
        --sample-per-arm 10

```


## Running the Experiment Suite:

1. Run the suite"

```
    python -m scripts.run_experiment_suite \
        --suite-config config/experiment_suite.yaml \
        --project-root .

```

2. Build the leaderboard:

```
    python -m scripts.build_leaderboard \
        --suite-config config/experiment_suite.yaml \
        --project-root .

```

3. Plot the results:

```
    python -m scripts.plot_leaderboard \
        --leaderboard-csv results/suites/prompt_strategy_suite/leaderboard.csv \
        --output-dir results/suites/prompt_strategy_suite/plots

```

### Run Temperature Suite:

1. Run the suite:

``` 
    python -m scripts.run_experiment_suite \
        --suite-config config/temperature_suite.yaml \
        --project-root .

```

2. Update Leaderboard:

``` 
    python -m scripts.build_leaderboard \
        --suite-config config/temperature_suite.yaml \
        --project-root .

```

3. Plot Results:

```
    python -m scripts.plot_leaderboard \
        --leaderboard-csv results/suites/temperature_suite/leaderboard.csv \
        --output-dir results/suites/temperature_suite/plots

```

### Run Model Size Suite:

1. Run the suite:

``` 
    python -m scripts.run_experiment_suite \
        --suite-config config/model_size_suite.yaml \
        --project-root .

```

2. Update Leaderboard:

```
    python -m scripts.build_leaderboard \
        --suite-config config/model_size_suite.yaml \
        --project-root .

```

3. Plot Results:

```
    python -m scripts.plot_leaderboard \
        --leaderboard-csv results/suites/model_size_suite/leaderboard.csv \
        --output-dir results/suites/model_size_suite/plots

```