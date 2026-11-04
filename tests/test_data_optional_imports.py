import importlib


def test_data_package_import_without_dgl_requirement_for_dataset():
    data_pkg = importlib.import_module('pycd.data')

    assert hasattr(data_pkg, 'CDMDataset')
    assert hasattr(data_pkg, 'load_q_matrix')


def test_data_graph_utils_optional_dependency_behavior():
    data_pkg = importlib.import_module('pycd.data')

    try:
        fn = getattr(data_pkg, 'construct_local_map')
        assert callable(fn)
    except ModuleNotFoundError as exc:
        assert 'optional dependencies' in str(exc)
