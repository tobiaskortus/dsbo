import pytest

from dsbo.workflow import Workflow


def test_model_file_uses_artifact_name(make_simulation, make_surrogate):
    surrogate = make_surrogate()
    assert surrogate.model_file_path.path.filename == "mockmodulesurrogate.pt"

    make_simulation().patch(surrogate)
    assert surrogate.model_file_path.path.filename == "mockmodulesurrogate_simulation.pt"


def test_patched_module_surrogates_use_distinct_artifact_names(tmp_path, make_simulation, make_surrogate):
    a_surrogate = make_surrogate()
    b_surrogate = make_surrogate()
    make_simulation().set_alias("a").patch(a_surrogate)
    make_simulation().set_alias("b").patch(b_surrogate)

    a_checkpoint = tmp_path / "a.pt"
    b_checkpoint = tmp_path / "b.pt"
    a_checkpoint.touch()
    b_checkpoint.touch()

    a_ref = a_surrogate.publish_trained_model(str(a_checkpoint))
    b_ref = b_surrogate.publish_trained_model(str(b_checkpoint))

    assert a_ref.name == "mockmodulesurrogate_a"
    assert b_ref.name == "mockmodulesurrogate_b"
    assert a_surrogate._resolve_model_ref() == a_ref
    assert b_surrogate._resolve_model_ref() == b_ref


def test_workflow_rejects_unaliased_modules_with_shared_artifact_name(make_simulation, make_surrogate):
    a = make_simulation().patch(make_surrogate())
    b = make_simulation().patch(make_surrogate())

    with pytest.raises(ValueError, match="share the surrogate artifact name"):
        Workflow(a | b)


def test_workflow_allows_aliased_modules_with_distinct_artifact_names(make_simulation, make_surrogate):
    a = make_simulation().set_alias("a").patch(make_surrogate())
    b = make_simulation().set_alias("b").patch(make_surrogate())

    Workflow(a | b)


def test_workflow_allows_replicas_sharing_one_surrogate(make_simulation, make_surrogate):
    template = make_simulation().patch(make_surrogate())
    Workflow(template * 2)


def test_artifact_name_ignores_replication_index(make_simulation, make_surrogate):
    indexed = make_simulation()
    indexed.i = 3
    indexed_surrogate = make_surrogate()
    indexed.patch(indexed_surrogate)

    plain_surrogate = make_surrogate()
    make_simulation().patch(plain_surrogate)

    assert indexed_surrogate.artifact_name == plain_surrogate.artifact_name


def test_patched_module_surrogate_availability_is_isolated(tmp_path, make_simulation, make_surrogate):
    a_surrogate = make_surrogate()
    b_surrogate = make_surrogate()
    make_simulation().set_alias("a").patch(a_surrogate)
    make_simulation().set_alias("b").patch(b_surrogate)

    assert not a_surrogate.is_available
    assert not b_surrogate.is_available

    checkpoint = tmp_path / "a.pt"
    checkpoint.touch()
    a_surrogate.publish_trained_model(str(checkpoint))

    assert a_surrogate.is_available
    assert not b_surrogate.is_available
