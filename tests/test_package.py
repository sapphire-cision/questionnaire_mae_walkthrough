import qmae


def test_package_imports_with_a_version():
    assert qmae.__version__.count(".") == 2
