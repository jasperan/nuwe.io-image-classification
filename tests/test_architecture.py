"""Structural conventions of the stage packages: nn, preprocessing and postprocessing.

Each stage is a real package that is run with ``python -m <package>.<module>``. The failure messages say what to
change; the checks read the source with ``ast`` and never import ultralytics, torch or PIL.
"""

import ast
import fnmatch
import inspect
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE_PACKAGES = ("nn", "preprocessing", "postprocessing")


def _stage_modules():
    return sorted(
        path for package in STAGE_PACKAGES for path in (ROOT / package).glob("*.py") if path.name != "__init__.py"
    )


def _label(path):
    return path.relative_to(ROOT).as_posix()


def _is_main_guard(node):
    if not (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)):
        return False
    test = node.test
    return (
        isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )


def _uses_argparse(tree):
    return any(
        (isinstance(node, ast.Import) and any(alias.name == "argparse" for alias in node.names))
        or (isinstance(node, ast.ImportFrom) and node.module == "argparse")
        for node in ast.walk(tree)
    )


def _is_logging_basic_config(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "basicConfig"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "logging"
    )


def test_stage_packages_are_real_packages_that_pip_ships():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(r"\[tool\.setuptools\.packages\.find\]\s*include\s*=\s*\[([^\]]*)\]", pyproject)
    assert block, "pyproject.toml needs [tool.setuptools.packages.find] with an include list"
    patterns = re.findall(r'"([^"]+)"', block.group(1))
    for package in STAGE_PACKAGES:
        assert (ROOT / package / "__init__.py").is_file(), (
            f"{package}/ needs an __init__.py or `pip install -e .` will not ship it"
        )
        assert any(fnmatch.fnmatch(package, pattern) for pattern in patterns), (
            f"{package} is missing from [tool.setuptools.packages.find] include in pyproject.toml"
        )


def test_stage_modules_run_as_package_modules_not_as_scripts():
    offenders = []
    for path in _stage_modules():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            where = f"{_label(path)}:{getattr(node, 'lineno', 0)}"
            if isinstance(node, ast.ImportFrom) and node.level:
                offenders.append(f"{where} relative import; use `from nn.prediction_utils import ...`")
            if isinstance(node, ast.Name) and node.id == "__package__":
                offenders.append(f"{where} __package__ branch for script-mode imports")
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "path"
                and isinstance(node.value, ast.Name)
                and node.value.id == "sys"
            ):
                offenders.append(f"{where} sys.path edit; run the stage with `python -m` instead")
    assert not offenders, "\n".join(offenders)


def test_cli_modules_have_a_main_block_and_configure_logging_only_there():
    offenders = []
    for path in _stage_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        body = tree.body
        if _uses_argparse(tree) and not any(_is_main_guard(node) for node in body):
            offenders.append(f'{_label(path)} has a command line but no `if __name__ == "__main__":` block')
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or _is_main_guard(node):
                continue
            for call in ast.walk(node):
                if _is_logging_basic_config(call):
                    where = f"{_label(path)}:{call.lineno}"
                    offenders.append(f"{where} logging.basicConfig at import time; move it into __main__")
    assert not offenders, "\n".join(offenders)


def test_training_and_tta_prediction_default_to_the_same_image_size(fake_inference_modules):
    train = fake_inference_modules("nn_train", object).train
    predict_new = fake_inference_modules("predict_new", object, with_pil=True)

    sizes = {
        name: inspect.signature(function).parameters["imgsz"].default
        for name, function in {
            "nn_train.train": train,
            "predict_new.predict": predict_new.predict,
            "predict_new.predict_with_tta": predict_new.predict_with_tta,
        }.items()
    }

    assert len(set(sizes.values())) == 1, f"train and TTA prediction must default to one image size: {sizes}"
