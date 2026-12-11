import pytest

from dsbo.modules import Module, dynamic_submodule
from dsbo.surrogates import SurrogateStrategy
from dsbo.surrogates.module_surrogate import ModuleSurrogate, ModuleSurrogateContract
from dsbo.utils.io import Output, Workdir
from tests.workflow.conftest import (
    SimpleModule,
    MultiOutputModule,
    _isolated_study_storage,
    _suppress_tqdm,
    _temp_workdir,
)


class Strategy(SurrogateStrategy):
    def is_in_trust_region(self, candidate):
        return False

    def generate_candidates(self, candidate, space, finetune=False):
        return [candidate]


class MockModuleSurrogate(ModuleSurrogate):
    def __init__(self):
        super().__init__(Strategy())

    @dynamic_submodule
    def train(self, design, **kwargs):
        return {}

    def __call__(self, design, **kwargs):
        return {}

    def state_dict(self):
        return {}

    def from_state_dict(self, state):
        return None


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


@pytest.fixture
def make_simulation():
    return Simulation


@pytest.fixture
def make_surrogate():
    return MockModuleSurrogate
