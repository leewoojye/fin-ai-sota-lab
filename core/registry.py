"""Discovery of the numbered model modules.

The lab keeps its per-paper modules in directories named after the paper order
(``01_kronos``, ``02_master`` ...) so the repository reads like a survey.  A
directory name cannot start with a digit in a normal ``import`` statement, so
modules are loaded by file path here.  Adding a new paper is therefore: create
``05_yourmodel/predictor.py`` with a :class:`core.base.BaseStockPredictor`
subclass and export it as ``PREDICTOR`` – no registration file to edit.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional, Type

from .base import BaseStockPredictor

REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_CACHE: Dict[str, ModuleType] = {}


def discover_modules(root: Optional[Path] = None) -> List[Path]:
    """Return the numbered module directories, in paper order."""

    base = Path(root) if root is not None else REPO_ROOT
    return sorted(
        p
        for p in base.iterdir()
        if p.is_dir() and p.name[:2].isdigit() and (p / "predictor.py").is_file()
    )


def load_predictor_module(dir_name: str, root: Optional[Path] = None) -> ModuleType:
    """Import ``<dir_name>/predictor.py`` as a module object (cached)."""

    if dir_name in _MODULE_CACHE:
        return _MODULE_CACHE[dir_name]

    base = Path(root) if root is not None else REPO_ROOT
    path = base / dir_name / "predictor.py"
    if not path.is_file():
        raise FileNotFoundError(f"no predictor.py in module {dir_name!r} under {base}")

    if str(base) not in sys.path:
        sys.path.insert(0, str(base))

    mod_name = f"_fin_ai_sota_lab_{dir_name}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot build an import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    _MODULE_CACHE[dir_name] = module
    return module


def _predictor_class(module: ModuleType) -> Type[BaseStockPredictor]:
    explicit = getattr(module, "PREDICTOR", None)
    if explicit is not None:
        return explicit
    for value in vars(module).values():
        if (
            isinstance(value, type)
            and issubclass(value, BaseStockPredictor)
            and value is not BaseStockPredictor
            and value.__module__ == module.__name__
        ):
            return value
    raise ImportError(f"{module.__name__} does not define a BaseStockPredictor subclass")


def load_predictor(
    dir_name: str,
    class_name: Optional[str] = None,
    root: Optional[Path] = None,
    **kwargs,
) -> BaseStockPredictor:
    """Instantiate a module's predictor, e.g. ``load_predictor("01_kronos")``."""

    module = load_predictor_module(dir_name, root=root)
    cls = getattr(module, class_name) if class_name else _predictor_class(module)
    return cls(**kwargs)


def available_predictors(
    horizon: int = 1,
    offline: bool = True,
    **kwargs,
) -> Dict[str, BaseStockPredictor]:
    """Build one default predictor per module, keyed by module directory.

    ``offline=True`` (the default) keeps every module on its dependency-free
    fallback so the benchmark runs anywhere; ``offline=False`` lets each module
    try its real backbone first.
    """

    instances: Dict[str, BaseStockPredictor] = {}
    for path in discover_modules():
        kwargs_for_module = dict(kwargs)
        kwargs_for_module.setdefault("horizon", horizon)
        kwargs_for_module.setdefault("use_pretrained", not offline)
        try:
            instances[path.name] = load_predictor(path.name, **kwargs_for_module)
        except TypeError:
            # modules whose constructor does not take ``use_pretrained``
            kwargs_for_module.pop("use_pretrained", None)
            instances[path.name] = load_predictor(path.name, **kwargs_for_module)
    return instances
