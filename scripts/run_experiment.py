from __future__ import annotations

import argparse
from pathlib import Path

from src.experiment.assignment import assign_arm
from src.experiment.router import get_model_spec
from src.models.factory import build_model_adapter
from src.simulator.conversation_engine import simulate_conversation
from src.simulator.persona_sampler import (
    load_personas,
    persona_weights,
    sample_persona,
)
from src.simulator.task_generator import load_tasks, sample_task
from src.utils.config_loader import load_yaml
from src.utils.logging_jsonl import append_jsonl
from src.utils.seeds import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-config", required=True)
    parser.add_argument("--personas-config", required=True)
    parser.add_argument("--tasks-config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    exp_cfg = load_yaml(args.experiment_config)
    personas_cfg = load_yaml(args.personas_config)
    tasks_cfg = load_yaml(args.tasks_config)

    set_global_seed(int(exp_cfg["seed"]))

    personas = load_personas(personas_cfg)
    p_weights = persona_weights(personas_cfg)
    tasks = load_tasks(tasks_cfg)

    sim_cfg = exp_cfg["simulation"]
    num_users = int(sim_cfg["num_users"])
    conversations_per_user = int(sim_cfg["conversations_per_user"])
    max_turns = int(sim_cfg["max_turns"])

    log_dir = Path(exp_cfg["output"]["log_dir"])
    experiment_name = exp_cfg["experiment_name"]
    log_path = log_dir / f"{experiment_name}.jsonl"

    if log_path.exists():
        log_path.unlink()

    conversation_counter = 0
    for user_idx in range(num_users):
        user_id = f"user_{user_idx:04d}"
        persona = sample_persona(personas, p_weights)

        for conv_idx in range(conversations_per_user):
            conversation_counter += 1
            conversation_id = f"conv_{conversation_counter:06d}"
            arm = assign_arm(user_id=user_id, conversation_index=conv_idx)

            model_spec = get_model_spec(exp_cfg, arm)
            model_adapter = build_model_adapter(str(model_spec.get("adapter", "simulated")))

            task = sample_task(tasks)

            events = simulate_conversation(
                conversation_id=conversation_id,
                user_id=user_id,
                persona=persona,
                task=task,
                arm=arm,
                model_spec=model_spec,
                model_adapter=model_adapter,
                max_turns=max_turns,
            )

            for event in events:
                append_jsonl(log_path, event)

    print(f"Wrote logs to: {log_path}")


if __name__ == "__main__":
    main()