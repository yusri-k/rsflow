"""Safe, vectorized universal band math expressions via AST evaluation."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeAlias

import numpy as np

from rsflow.io import RasterData, read_raster, write_raster

RasterInput: TypeAlias = str | Path | RasterData
BandExpression: TypeAlias = str | Callable[[Mapping[str, np.ndarray]], np.ndarray]

_SAFE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": np.abs,
    "sqrt": np.sqrt,
    "log": np.log,
    "log10": np.log10,
    "log1p": np.log1p,
    "exp": np.exp,
    "power": np.power,
    "clip": np.clip,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "where": np.where,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "arctan2": np.arctan2,
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.round,
}

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


class _SafeExpressionEvaluator:
    """Strict AST-based evaluator for vectorized NumPy band math expressions.

    Parses expressions with ``ast.parse(..., mode="eval")`` and evaluates only
    whitelisted arithmetic, comparison, bitwise, and NumPy math function nodes.
    Never calls Python ``eval()`` or ``exec()``.
    """

    def __init__(self, namespace: Mapping[str, np.ndarray]) -> None:
        self._namespace = namespace
        self.referenced_names: set[str] = set()

    def evaluate(self, expr: str) -> Any:
        """Parse and evaluate a band math string expression safely."""
        if not isinstance(expr, str) or not expr.strip():
            msg = "Band math expression must be a non-empty string."
            raise ValueError(msg)
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            msg = f"Invalid syntax in band math expression {expr!r}: {exc.msg}."
            raise ValueError(msg) from exc
        self.referenced_names = set()
        return self._eval_node(tree.body)

    def _eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)):
                return node.value
            msg = (
                f"Unsupported constant type {type(node.value).__name__!r} "
                "in band math expression; only numeric/boolean constants are allowed."
            )
            raise ValueError(msg)

        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                msg = f"Unsupported variable context for {node.id!r}."
                raise ValueError(msg)
            if node.id not in self._namespace:
                available = ", ".join(sorted(self._namespace.keys()))
                msg = (
                    f"Unknown band or variable {node.id!r}. "
                    f"Available names: {available}."
                )
                raise ValueError(msg)
            self.referenced_names.add(node.id)
            return self._namespace[node.id]

        if isinstance(node, ast.BinOp):
            bin_fn = _BIN_OPS.get(type(node.op))
            if bin_fn is None:
                msg = f"Unsupported binary operator: {type(node.op).__name__}."
                raise ValueError(msg)
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            return bin_fn(left, right)

        if isinstance(node, ast.UnaryOp):
            unary_fn = _UNARY_OPS.get(type(node.op))
            if unary_fn is None:
                msg = f"Unsupported unary operator: {type(node.op).__name__}."
                raise ValueError(msg)
            return unary_fn(self._eval_node(node.operand))

        if isinstance(node, ast.Compare):
            cur_left = self._eval_node(node.left)
            combined: Any = None
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                cmp_fn = _CMP_OPS.get(type(op))
                if cmp_fn is None:
                    msg = f"Unsupported comparison operator: {type(op).__name__}."
                    raise ValueError(msg)
                cur_right = self._eval_node(comparator)
                step = cmp_fn(cur_left, cur_right)
                combined = step if combined is None else (combined & step)
                cur_left = cur_right
            return combined

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                msg = (
                    "Only direct calls to whitelisted math functions are allowed "
                    "(attribute or dynamic calls are forbidden)."
                )
                raise ValueError(msg)
            func_name = node.func.id
            func = _SAFE_FUNCTIONS.get(func_name)
            if func is None:
                allowed = ", ".join(sorted(_SAFE_FUNCTIONS.keys()))
                msg = (
                    f"Function {func_name!r} is not allowed in band math expressions. "
                    f"Allowed functions: {allowed}."
                )
                raise ValueError(msg)
            args = [self._eval_node(arg) for arg in node.args]
            kwargs: dict[str, Any] = {}
            for kw in node.keywords:
                if kw.arg is None:
                    msg = "Keyword unpacking (**kwargs) is not allowed in band math."
                    raise ValueError(msg)
                kwargs[kw.arg] = self._eval_node(kw.value)
            try:
                return func(*args, **kwargs)
            except TypeError as exc:
                msg = f"Invalid arguments for function {func_name!r}: {exc}"
                raise ValueError(msg) from exc

        msg = f"Unsupported syntax in band math expression: {type(node).__name__}."
        raise ValueError(msg)


def _load_raster(raster: RasterInput) -> RasterData:
    """Load a raster path or return an existing :class:`RasterData` instance."""
    if isinstance(raster, RasterData):
        return raster
    if isinstance(raster, (str, Path)):
        return read_raster(raster)
    msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
    raise TypeError(msg)


def _extract_bands_f64(
    raster: RasterData,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract each band as read-only float64 (NaN at nodata) and its 2D valid mask."""
    if isinstance(raster.data, np.ma.MaskedArray):
        raw_3d = np.asarray(raster.data.data)
        mask_3d = np.array(np.ma.getmaskarray(raster.data), dtype=bool, copy=True)
    else:
        raw_3d = np.asarray(raster.data)
        mask_3d = np.zeros(raw_3d.shape, dtype=bool)

    nodata = raster.nodata
    has_concrete_nodata = nodata is not None and not (
        isinstance(nodata, (float, np.floating)) and math.isnan(float(nodata))
    )

    arrays: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    for idx in range(raster.count):
        band_raw = raw_3d[idx]
        invalid = mask_3d[idx].copy()
        band_f64 = band_raw.astype(np.float64, copy=True)
        invalid |= ~np.isfinite(band_f64)
        if has_concrete_nodata:
            invalid |= band_raw == nodata
        band_f64[invalid] = np.nan
        band_f64.setflags(write=False)
        arrays.append(band_f64)
        valid_masks.append(~invalid)
    return arrays, valid_masks


def _resolve_band_index(
    spec: int | str,
    descriptions: tuple[str | None, ...],
    count: int,
) -> int:
    """Resolve a 1-based band index or case-insensitive name to a 0-based index."""
    if isinstance(spec, bool):
        msg = "Band selector must be a 1-based int or band name str, not bool."
        raise ValueError(msg)
    if isinstance(spec, int):
        if spec < 1 or spec > count:
            msg = f"Band index {spec} is out of bounds for raster with {count} bands."
            raise ValueError(msg)
        return spec - 1
    if isinstance(spec, str):
        needle = spec.strip().lower()
        for idx, desc in enumerate(descriptions):
            if isinstance(desc, str) and desc.strip().lower() == needle:
                return idx
        if needle.startswith("b") and needle[1:].isdigit():
            pos = int(needle[1:])
            if 1 <= pos <= count:
                return pos - 1
        available_desc = [d for d in descriptions if isinstance(d, str) and d.strip()]
        pos_names = [f"b{i}" for i in range(1, count + 1)]
        msg = (
            f"Unknown band reference {spec!r}. "
            f"Available descriptions: {available_desc!r}; positional: {pos_names!r}."
        )
        raise ValueError(msg)
    msg = f"Band selector must be int or str, got {type(spec).__name__}."
    raise TypeError(msg)


def _build_namespace(
    raster: RasterData,
    band_arrays: list[np.ndarray],
    band_valid_masks: list[np.ndarray],
    bands: Mapping[str, int | str] | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build band alias namespace and corresponding 2D validity masks."""
    namespace: dict[str, np.ndarray] = {}
    valid_masks: dict[str, np.ndarray] = {}

    for idx in range(raster.count):
        pos_key = f"b{idx + 1}"
        namespace[pos_key] = band_arrays[idx]
        valid_masks[pos_key] = band_valid_masks[idx]

    for idx, desc in enumerate(raster.descriptions):
        if (
            idx < raster.count
            and isinstance(desc, str)
            and desc.isidentifier()
            and desc not in _SAFE_FUNCTIONS
        ):
            namespace[desc] = band_arrays[idx]
            valid_masks[desc] = band_valid_masks[idx]

    if bands is not None:
        for alias, spec in bands.items():
            if not isinstance(alias, str) or not alias.isidentifier():
                msg = (
                    f"Invalid band alias {alias!r}: must be a valid Python identifier."
                )
                raise ValueError(msg)
            if alias in _SAFE_FUNCTIONS:
                msg = (
                    f"Band alias {alias!r} conflicts with a reserved math function "
                    "name."
                )
                raise ValueError(msg)
            idx0 = _resolve_band_index(spec, raster.descriptions, raster.count)
            namespace[alias] = band_arrays[idx0]
            valid_masks[alias] = band_valid_masks[idx0]

    return namespace, valid_masks


def _normalize_result_2d(raw_result: Any, height: int, width: int) -> np.ndarray:
    """Convert expression result (scalar or 2D array) into a 2D float64 array."""
    if np.ndim(raw_result) == 0:
        return np.full((height, width), float(raw_result), dtype=np.float64)
    arr = np.asarray(raw_result, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (height, width):
        msg = (
            f"Expression result must be a scalar or 2D array of shape "
            f"({height}, {width}), got shape {arr.shape}."
        )
        raise ValueError(msg)
    return arr.copy()


def band_math(
    raster: RasterInput,
    expressions: Mapping[str, BandExpression],
    *,
    bands: Mapping[str, int | str] | None = None,
    append: bool = False,
    nodata: int | float | None = None,
    clip: tuple[float, float] | None = None,
    out_path: str | Path | None = None,
    overwrite: bool = True,
) -> RasterData:
    """Evaluate one or more vectorized band math expressions on a raster.

    String expressions are parsed and evaluated using a strict AST whitelist
    (never ``eval()`` or ``exec()``). Expressions are evaluated in insertion
    order and valid derived band names are added to the namespace automatically,
    enabling multi-step expression chaining in a single call.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input raster stack. Never mutated.
    expressions : Mapping[str, str | Callable[[Mapping[str, np.ndarray]], np.ndarray]]
        Non-empty ordered mapping of ``{output_band_name: expression}``. Each
        expression may be a safe math string or a callable receiving a read-only
        mapping of 2D ``float64`` band arrays (with ``NaN`` at NoData pixels).
    bands : Mapping[str, int | str] | None, optional
        Optional custom band aliases mapping ``{alias: 1-based index or name}``.
        Positional aliases ``b1..bN`` and valid identifier ``descriptions`` are
        registered automatically.
    append : bool, optional
        If ``True``, prepends the original raster bands (cast to ``float32``)
        ahead of the newly computed bands, by default ``False``.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``raster.nodata`` if defined, otherwise
        ``np.nan``.
    clip : tuple[float, float] | None, optional
        Optional ``(vmin, vmax)`` range (with ``vmin < vmax``) applied only to
        valid output pixels, by default ``None``.
    out_path : str | Path | None, optional
        If provided, writes the resulting raster via
        :func:`rsflow.io.write_raster`.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        New 3D ``float32`` raster containing the derived bands (or original +
        derived bands when ``append=True``).
    """
    if len(expressions) == 0:
        msg = "expressions must be a non-empty mapping of {name: expression}."
        raise ValueError(msg)

    if clip is not None:
        if len(clip) != 2:
            msg = f"clip must be a 2-tuple (vmin, vmax), got {clip!r}."
            raise ValueError(msg)
        vmin, vmax = float(clip[0]), float(clip[1])
        if not (math.isfinite(vmin) and math.isfinite(vmax)) or vmin >= vmax:
            msg = f"clip must satisfy finite vmin < vmax, got {clip!r}."
            raise ValueError(msg)

    src_raster = _load_raster(raster)
    height, width = src_raster.height, src_raster.width

    band_arrays, band_valid_masks = _extract_bands_f64(src_raster)
    namespace, valid_masks = _build_namespace(
        src_raster,
        band_arrays,
        band_valid_masks,
        bands,
    )

    if nodata is not None:
        effective_nodata = float(nodata)
    elif src_raster.nodata is not None:
        effective_nodata = float(src_raster.nodata)
    else:
        effective_nodata = float("nan")
    nodata_f32 = np.float32(effective_nodata)

    derived_bands: list[np.ndarray] = []
    derived_names: list[str] = []

    for out_name, expr in expressions.items():
        if not isinstance(out_name, str) or not out_name.strip():
            msg = f"Output band name must be a non-empty string, got {out_name!r}."
            raise ValueError(msg)

        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(expr, str):
                evaluator = _SafeExpressionEvaluator(namespace)
                raw_res = evaluator.evaluate(expr)
                result_f64 = _normalize_result_2d(raw_res, height, width)
                ref_valid = np.ones((height, width), dtype=bool)
                for ref_name in evaluator.referenced_names:
                    ref_valid &= valid_masks[ref_name]
                combined_valid = ref_valid & np.isfinite(result_f64)
            elif callable(expr):
                raw_res = expr(MappingProxyType(namespace))
                result_f64 = _normalize_result_2d(raw_res, height, width)
                combined_valid = np.isfinite(result_f64)
            else:
                msg = (
                    f"Expression for {out_name!r} must be a str or callable, "
                    f"got {type(expr).__name__}."
                )
                raise TypeError(msg)

        if clip is not None:
            result_f64[combined_valid] = np.clip(
                result_f64[combined_valid],
                float(clip[0]),
                float(clip[1]),
            )

        # Register derived band in namespace for downstream chaining
        if out_name.isidentifier() and out_name not in _SAFE_FUNCTIONS:
            chained = result_f64.copy()
            chained[~combined_valid] = np.nan
            chained.setflags(write=False)
            namespace[out_name] = chained
            valid_masks[out_name] = combined_valid

        band_f32 = result_f64.astype(np.float32)
        band_f32[~combined_valid] = nodata_f32
        derived_bands.append(band_f32)
        derived_names.append(out_name)

    if append:
        orig_bands_f32: list[np.ndarray] = []
        orig_names: list[str] = []
        for idx in range(src_raster.count):
            b_f32 = band_arrays[idx].astype(np.float32, copy=True)
            b_f32[~band_valid_masks[idx]] = nodata_f32
            orig_bands_f32.append(b_f32)
            desc = (
                src_raster.descriptions[idx]
                if idx < len(src_raster.descriptions)
                else None
            )
            orig_names.append(
                desc if isinstance(desc, str) and desc.strip() else f"band_{idx + 1}"
            )
        all_bands = orig_bands_f32 + derived_bands
        all_names = tuple(orig_names + derived_names)
    else:
        all_bands = derived_bands
        all_names = tuple(derived_names)

    out_data = np.stack(all_bands, axis=0)
    out_profile: dict[str, Any] = dict(src_raster.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype="float32",
        count=int(out_data.shape[0]),
        height=height,
        width=width,
        crs=src_raster.crs,
        transform=src_raster.transform,
        nodata=effective_nodata,
    )

    result = RasterData(
        data=out_data,
        profile=out_profile,
        crs=src_raster.crs,
        transform=src_raster.transform,
        nodata=effective_nodata,
        descriptions=all_names,
    )

    if out_path is not None:
        write_raster(
            out_path,
            result.data,
            result.profile,
            nodata=result.nodata,
            descriptions=result.descriptions,
            overwrite=overwrite,
        )

    return result


def normalized_difference(
    raster: RasterInput,
    band_a: int | str,
    band_b: int | str,
    *,
    name: str = "ND",
    append: bool = False,
    nodata: int | float | None = None,
    clip: tuple[float, float] | None = None,
    out_path: str | Path | None = None,
    overwrite: bool = True,
) -> RasterData:
    """Compute the normalized difference ``(A - B) / (A + B)`` between two bands.

    Delegates internally to :func:`band_math` for consistent NoData handling,
    zero-division safety, optional clipping, appending, and GeoTIFF export.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input raster stack.
    band_a : int | str
        Numerator/positive band (1-based index or case-insensitive band name /
        positional alias ``b1..bN``).
    band_b : int | str
        Subtracted band (1-based index or case-insensitive band name /
        positional alias ``b1..bN``).
    name : str, optional
        Output band description name, by default ``"ND"``.
    append : bool, optional
        If ``True``, appends the computed band onto the original raster bands,
        by default ``False``.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``raster.nodata`` or ``np.nan``.
    clip : tuple[float, float] | None, optional
        Optional ``(vmin, vmax)`` range applied to valid pixels, by default ``None``.
    out_path : str | Path | None, optional
        Optional destination path to save the output raster.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        3D ``float32`` raster with the normalized difference band (or original
        bands plus the normalized difference band when ``append=True``).
    """
    return band_math(
        raster,
        {name: "(_nd_a - _nd_b) / (_nd_a + _nd_b)"},
        bands={"_nd_a": band_a, "_nd_b": band_b},
        append=append,
        nodata=nodata,
        clip=clip,
        out_path=out_path,
        overwrite=overwrite,
    )
