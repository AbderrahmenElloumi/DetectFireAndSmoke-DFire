import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    ["feufumee", "feufumee.donnees", "feufumee.evaluation", "feufumee.yolo", "feufumee.demonstration"],
)
def test_le_module_s_importe(module):
    importlib.import_module(module)
