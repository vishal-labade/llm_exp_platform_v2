from __future__ import annotations

import random
from typing import Dict, List

from src.simulator.user_agent import Persona


def load_personas(personas_cfg: Dict) -> List[Persona]:
    personas = []
    for name, cfg in personas_cfg["personas"].items():
        personas.append(
            Persona(
                name=name,
                patience=float(cfg["patience"]),
                retry_rate=float(cfg["retry_rate"]),
                clarify_rate=float(cfg["clarify_rate"]),
                abandon_if_bad_response=float(cfg["abandon_if_bad_response"]),
                verbosity=float(cfg["verbosity"]),
            )
        )
    return personas


def persona_weights(personas_cfg: Dict) -> Dict[str, float]:
    return {
        name: float(cfg["weight"])
        for name, cfg in personas_cfg["personas"].items()
    }


def sample_persona(personas: List[Persona], weights: Dict[str, float]) -> Persona:
    names = [p.name for p in personas]
    probs = [weights[name] for name in names]
    chosen_name = random.choices(names, weights=probs, k=1)[0]
    for persona in personas:
        if persona.name == chosen_name:
            return persona
    raise ValueError(f"Persona {chosen_name} not found.")