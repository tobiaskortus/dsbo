from __future__ import annotations

import warnings

import networkx as nx

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dsbo.workflow.workflow import Workflow


def assert_no_mixed_surrogate_usage(workflow: Workflow) -> None:
    if (workflow.surrogate_execution.workflow_surrogate is not None and
        workflow.surrogate_execution.uses_module_surrogates):
        raise ValueError("Workflow cannot use both a workflow surrogate and module surrogates simultaneously.")


def assert_leaf_surrogates(workflow: Workflow) -> None:
    for module in workflow.task_graph.nodes:
        if hasattr(module, "surrogate") and module.surrogate is not None:
            if len(list(workflow.task_graph.successors(module))) > 0:
                raise ValueError("Module surrogates must be leaf nodes in the task graph.")


def assert_unique_surrogate_artifacts(workflow: Workflow) -> None:
    from dsbo.modules import TrainableModule

    by_name: dict[str, tuple[object, object]] = {}
    for module in workflow.task_graph.nodes:
        surrogate = getattr(module, "surrogate", None)
        if not isinstance(surrogate, TrainableModule):
            continue

        name = surrogate.artifact_name
        existing = by_name.get(name)
        if existing is not None and existing[1] is not surrogate:
            raise ValueError(
                f"Modules '{existing[0].name}' and '{module.name}' share the "
                f"surrogate artifact name '{name}'. Set distinct aliases "
                "with set_alias() to disambiguate them."
            )
        by_name[name] = (module, surrogate)


def validate_workflow_dependencies(workflow: Workflow, on_error: str = "warn"):
    #TODO: change default on_error from "warn" to "raise" once the implementation is stable
    assert on_error in ["raise", "warn", "ignore"]

    G = workflow.task_graph
    outputs = set()

    def handle_on_error(node, input):
        msg = f"Node {node} requires {input} but it is not available"

        match on_error:
            case "raise":  raise Exception(msg)
            case "warn":   warnings.warn(msg)
            case "ignore": pass

    for node in nx.topological_sort(G):
        if G.in_degree(node) != 0:
            for input in node.registered_inputs:
                if input not in outputs:
                    handle_on_error(node, input)

        outputs.update(node.registered_outputs)
