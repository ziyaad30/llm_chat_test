"""Synthetic CPU validation for opt-in legacy attention-gate checkpoint migration."""
from __future__ import annotations

import torch
from torch import nn

from scripts.train_image_dataset import _migrate_legacy_gate_checkpoint


class FakeBank:
    def __init__(self, parameters):
        self.values = {"0": parameters}
        self.parameters_by_name = {
            name: nn.Parameter(value.clone()) for name, value in parameters.items()
        }

    def state_dict(self):
        return self.values

    def load_state_dict(self, state):
        if set(state) != set(self.values):
            raise AssertionError("block keys changed")
        if set(state["0"]) != set(self.values["0"]):
            raise AssertionError("parameter keys changed")
        for name, value in state["0"].items():
            self.parameters_by_name[name].data.copy_(value)

    def parameters(self):
        return iter(self.parameters_by_name.values())


def main():
    regular = {
        "attention_prefix.self_attention.to_q.lora_A.weight": torch.randn(2, 3),
        "attention_prefix.self_attention.to_q.lora_B.weight": torch.randn(3, 2),
        "feed_forward.proj_in.lora_A.weight": torch.randn(2, 3),
        "feed_forward.proj_in.lora_B.weight": torch.randn(3, 2),
    }
    gates = {
        "attention_prefix.self_attention.to_gate.lora_A.weight": torch.randn(2, 3),
        "attention_prefix.self_attention.to_gate.lora_B.weight": torch.randn(3, 2),
        "attention_prefix.text_attention.attention.to_gate.lora_A.weight": torch.randn(2, 3),
        "attention_prefix.text_attention.attention.to_gate.lora_B.weight": torch.randn(3, 2),
    }
    legacy_values = {**regular, **gates}
    current_bank = FakeBank(regular)
    legacy_parameters = [nn.Parameter(value.clone()) for value in legacy_values.values()]
    legacy_optimizer = torch.optim.AdamW(legacy_parameters, lr=1e-4)
    sum(parameter.square().sum() for parameter in legacy_parameters).backward()
    legacy_optimizer.step()
    legacy_state = legacy_optimizer.state_dict()

    expected_exp_avg = {}
    for name, parameter_id in zip(legacy_values, legacy_state["param_groups"][0]["params"]):
        if name in regular:
            expected_exp_avg[name] = legacy_state["state"][parameter_id]["exp_avg"].clone()

    current_optimizer = torch.optim.AdamW(list(current_bank.parameters()), lr=1e-4)
    checkpoint = {
        "bank": {"0": legacy_values},
        "optimizer": legacy_state,
    }
    _migrate_legacy_gate_checkpoint(checkpoint, bank=current_bank, optimizer=current_optimizer)

    assert set(checkpoint["bank"]["0"]) == set(regular)
    assert checkpoint["gate_lora_migration"] == {
        "removed_gate_factors": 4, "blocks": 1,
    }
    assert len(checkpoint["optimizer"]["param_groups"][0]["params"]) == len(regular)
    assert len(checkpoint["optimizer"]["state"]) == len(regular)
    current_optimizer.load_state_dict(checkpoint["optimizer"])
    for name, parameter in current_bank.parameters_by_name.items():
        assert torch.equal(parameter, regular[name])
    for name, parameter_id in zip(
        current_bank.parameters_by_name,
        current_optimizer.state_dict()["param_groups"][0]["params"],
    ):
        actual = current_optimizer.state_dict()["state"][parameter_id]["exp_avg"]
        assert torch.equal(actual, expected_exp_avg[name])

    print("PASS: removed only four gate factors and their AdamW state; retained LoRA and optimizer state.")


if __name__ == "__main__":
    main()
