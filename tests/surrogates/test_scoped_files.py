"""Regression tests for operation-scoped file declarations.

``ScopedFile`` binds a single logical file to the operations that read or
write it. The planner then sees the file as an input while the reading
operation runs and as an output while the writing operation runs.
"""

import pytest

from dsbo.modules import Module, dynamic_submodule
from dsbo.modules.fused import resolve_input_overlay_paths
from dsbo.surrogates.graph_transformations import build_module_surrogate_eval_graph
from dsbo.utils.io import Input, ScopedFile, Workdir
from dsbo.workflow import Workflow
from dsbo.workflow.runner import candidate_subdirs
from tests.surrogates.conftest import MockModuleSurrogate


class TwoPhaseSurrogate(MockModuleSurrogate):
    @dynamic_submodule
    def pretrain(self, design, **kwargs):
        return {}

    @dynamic_submodule
    def finetune(self, design, **kwargs):
        return {}


class Reconstruction(Module):
    def __init__(self, simulation):
        super().__init__()
        self.data = Input(simulation.data.path)

    def __call__(self, design):
        return {}


def test_scoped_file_registers_as_input_for_reader_and_output_for_writer(make_surrogate):
    surrogate = make_surrogate()
    file = ScopedFile(
        Workdir.register_file("simulation", "simulation.h5"),
        read_by=surrogate.train,
        written_by=surrogate.__call__,
    )

    assert file.role_for("train") == "read"
    assert file.role_for("__call__") == "write"


def test_scoped_file_accepts_multiple_reader_and_writer_operations():
    surrogate = TwoPhaseSurrogate()
    file = ScopedFile(
        Workdir.register_file("simulation", "simulation.h5"),
        read_by=(surrogate.train, surrogate.pretrain, surrogate.finetune),
        written_by=surrogate.__call__,
    )

    assert file.role_for("train") == "read"
    assert file.role_for("pretrain") == "read"
    assert file.role_for("finetune") == "read"
    assert file.role_for("__call__") == "write"


def test_scoped_file_rejects_operation_declared_as_reader_and_writer(make_surrogate):
    surrogate = make_surrogate()

    with pytest.raises(ValueError, match="cannot be both read and written"):
        ScopedFile(
            Workdir.register_file("simulation", "simulation.h5"),
            read_by=surrogate.train,
            written_by=surrogate.train,
        )


def test_module_surrogate_registers_contract_files_for_training_and_evaluation(
    make_simulation, make_surrogate
):
    surrogate = make_surrogate()
    make_simulation().patch(surrogate)

    assert surrogate.registered_inputs == []
    assert {"simulation.h5", "cond.h5"} <= {
        path.filename for path in surrogate.registered_outputs
    }

    assert [path.filename for path in surrogate.train.registered_inputs] == [
        "simulation.h5",
        "cond.h5",
    ]
    assert surrogate.model_file_path.path in surrogate.train.registered_outputs

    assert isinstance(surrogate.data_file, ScopedFile)
    assert isinstance(surrogate.conditional_file, ScopedFile)


def test_module_surrogate_registers_all_lifecycle_tasks_as_readers(make_simulation):
    surrogate = TwoPhaseSurrogate()
    make_simulation().patch(surrogate)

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


def test_downstream_module_resolves_surrogate_prediction_file(make_simulation, make_surrogate):
    simulation = make_simulation().patch(make_surrogate())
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
