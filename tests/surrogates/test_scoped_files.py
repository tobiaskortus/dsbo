"""Regression tests for operation-scoped file declarations.

``ScopedFile`` binds a single logical file to the operations that read or
write it. The planner then sees the file as an input while the reading
operation runs and as an output while the writing operation runs.
"""

import pytest

from dsbo.modules import Module, dynamic_submodule
from dsbo.modules.fused import resolve_input_overlay_paths
from dsbo.parameters import ParameterSpace, Continuous, Candidate
from dsbo.surrogates import SurrogateStrategy
from dsbo.surrogates.graph_transformations import build_module_surrogate_eval_graph
from dsbo.surrogates.module_surrogate import (
    ModuleSurrogate,
    ModuleSurrogateContract,
)
from dsbo.utils.io import Input, Output, ScopedFile, Workdir
from dsbo.workflow import Workflow
from dsbo.workflow.runner import candidate_subdirs


class Strategy(SurrogateStrategy):
    def is_in_trust_region(self, candidate):
        return False

    def generate_candidates(self, candidate, space, finetune=False):
        return [candidate]


class MockModuleSurrogate(ModuleSurrogate):
    @dynamic_submodule
    def train(self, design, **kwargs):
        return {}

    def __call__(self, design, **kwargs):
        return {}

    def state_dict(self):
        return {}

    def from_state_dict(self, state):
        return None


class TwoPhaseSurrogate(MockModuleSurrogate):
    @dynamic_submodule
    def pretrain(self, design, **kwargs):
        return {}

    @dynamic_submodule
    def finetune(self, design, **kwargs):
        return {}


class Simulation(Module):
    def __init__(self):
        super().__init__()
        self.data = Output(Workdir.register_file("simulation", "simulation.h5"))
        self.conditional = Output(Workdir.register_file("simulation", "cond.h5"))

    @property
    def surrogate_contract(self):
        return ModuleSurrogateContract(
            (2,),
            2,
            (1,),
            None,
            self.data,
            self.conditional,
        )


class Reconstruction(Module):
    def __init__(self, simulation):
        super().__init__()
        self.data = Input(simulation.data.path)

    def __call__(self, design):
        return {}


def test_scoped_file_registers_as_input_for_reader_and_output_for_writer():
    surrogate = MockModuleSurrogate(Strategy())
    file = ScopedFile(
        Workdir.register_file("simulation", "simulation.h5"),
        read_by=surrogate.train,
        written_by=surrogate.__call__,
    )

    assert file.role_for("train") == "read"
    assert file.role_for("__call__") == "write"


def test_scoped_file_accepts_multiple_reader_and_writer_operations():
    surrogate = TwoPhaseSurrogate(Strategy())
    file = ScopedFile(
        Workdir.register_file("simulation", "simulation.h5"),
        read_by=(surrogate.train, surrogate.pretrain, surrogate.finetune),
        written_by=surrogate.__call__,
    )

    assert file.role_for("train") == "read"
    assert file.role_for("pretrain") == "read"
    assert file.role_for("finetune") == "read"
    assert file.role_for("__call__") == "write"


def test_scoped_file_rejects_operation_declared_as_reader_and_writer():
    surrogate = MockModuleSurrogate(Strategy())

    with pytest.raises(ValueError, match="cannot be both read and written"):
        ScopedFile(
            Workdir.register_file("simulation", "simulation.h5"),
            read_by=surrogate.train,
            written_by=surrogate.train,
        )


def test_module_surrogate_registers_contract_files_for_training_and_evaluation():
    surrogate = MockModuleSurrogate(Strategy())
    module = Simulation().patch(surrogate)

    assert surrogate.registered_inputs == []
    assert {"simulation.h5", "cond.h5"} <= {
        path.filename for path in surrogate.registered_outputs
    }

    assert [path.filename for path in surrogate.train.registered_inputs] == [
        "simulation.h5",
        "cond.h5",
    ]
    assert f"{surrogate._artifact_name}_{module.name}.pt" in {
        path.filename for path in surrogate.train.registered_outputs
    }

    assert isinstance(surrogate.data_file, ScopedFile)
    assert isinstance(surrogate.conditional_file, ScopedFile)


def test_module_surrogate_registers_all_lifecycle_tasks_as_readers():
    surrogate = TwoPhaseSurrogate(Strategy())
    Simulation().patch(surrogate)

    for operation in (surrogate.train, surrogate.pretrain, surrogate.finetune):
        assert [path.filename for path in operation.registered_inputs] == [
            "simulation.h5",
            "cond.h5",
        ]
        assert {"simulation.h5", "cond.h5"}.isdisjoint(
            {path.filename for path in operation.registered_outputs}
        )

    assert surrogate.registered_inputs == []
    assert {"simulation.h5", "cond.h5"} <= {
        path.filename for path in surrogate.registered_outputs
    }


def test_downstream_module_resolves_surrogate_prediction_file():
    surrogate = MockModuleSurrogate(Strategy())
    simulation = Simulation().patch(surrogate)
    reconstruction = Reconstruction(simulation)
    workflow = Workflow(simulation >> reconstruction)

    graph = build_module_surrogate_eval_graph(
        workflow.task_graph,
        workflow.surrogate_execution.dependency_groups,
    )

    sources, indices = resolve_input_overlay_paths(
        graph,
        reconstruction,
        reconstruction.data.path,
        0,
        candidate_subdirs(1),
    )

    assert indices == [0]
    assert len(sources) == 1
    assert sources[0].endswith("simulation_0.h5")
