"""Entry for immutable roots103. Require its duplicate budget argument to match."""
import sys
from unittest.mock import patch
import roots103
from protocol100 import ROOTS, config, contract, p


def single_budget(*args, budget_policy, **kwargs):
    assert args[0] == ROOTS and budget_policy == config()
    return contract(*args, **kwargs)


def design():
    with patch.object(roots103, "contract", single_budget):
        plan = roots103.design()
    assert plan["campaign"]["budget_policy"] == config()
    assert plan["budget"] == {"cpu": 4, "captures": 30, "gpu_seconds": 1080}
    for task in plan["tasks"]:
        task["script"] = "src/prefix103.py"
    return plan


def execute(stage, plan):
    return roots103.execute(stage, plan)


if __name__ == "__main__":
    p.STUDIES[ROOTS] = "prefix103"
    p.main(sys.argv[1:])
