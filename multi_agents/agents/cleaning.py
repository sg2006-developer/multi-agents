"""Cleaning agent: deterministic, auditable data cleaning. Every change is logged as an action."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..profiling import infer_kind, is_texty, null_mask, to_datetime, to_numeric
from ..schemas import (
    AgentName,
    AnalysisPlan,
    CleaningAction,
    CleaningReport,
    CleaningResult,
    ColumnKind,
)
from .base import Agent

DROP_MISSING_PCT = 60.0


@dataclass
class CleaningInput:
    data: pd.DataFrame
    plan: AnalysisPlan


class CleaningAgent(Agent[CleaningInput, CleaningResult]):
    name = AgentName.cleaning

    def run(self, inp: CleaningInput) -> CleaningResult:
        df = inp.data.copy()
        rows_before, cols_before = df.shape
        actions: list[CleaningAction] = []
        target = inp.plan.target_column

        # 1. Standardise null tokens ("null", "N/A", "", "?") to real missing values.
        for col in df.columns:
            if is_texty(df[col]):
                mask = null_mask(df[col])
                df[col] = df[col].where(~mask, np.nan)
                df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)

        # 2. Drop empty rows/columns.
        empty_cols = [c for c in df.columns if df[c].isna().all()]
        if empty_cols:
            df = df.drop(columns=empty_cols)
            for c in empty_cols:
                actions.append(
                    CleaningAction(
                        action="drop_column", column=c, detail="column is entirely empty"
                    )
                )
        n = len(df)
        df = df.dropna(how="all")
        if n - len(df):
            actions.append(
                CleaningAction(
                    action="drop_rows", detail="rows entirely empty", affected=n - len(df)
                )
            )

        # 3. Fix types: numbers stored as text ("$1,200"), dates, booleans.
        kinds: dict[str, ColumnKind] = {}
        for col in df.columns:
            kind = infer_kind(df[col])
            kinds[col] = kind
            if kind in (ColumnKind.numeric, ColumnKind.identifier) and is_texty(df[col]):
                converted = to_numeric(df[col])
                if kind == ColumnKind.numeric or converted.notna().all():
                    lost = int(df[col].notna().sum() - converted.notna().sum())
                    df[col] = converted
                    actions.append(
                        CleaningAction(
                            action="convert_type",
                            column=col,
                            detail="parsed as numeric"
                            + (f"; {lost} unparsable -> missing" if lost else ""),
                            affected=lost,
                        )
                    )
            elif kind == ColumnKind.datetime and not pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = to_datetime(df[col])
                actions.append(
                    CleaningAction(action="convert_type", column=col, detail="parsed as datetime")
                )
            elif kind == ColumnKind.boolean and is_texty(df[col]):
                df[col] = (
                    df[col]
                    .str.lower()
                    .map({"true": True, "yes": True, "false": False, "no": False})
                )
                actions.append(
                    CleaningAction(action="convert_type", column=col, detail="parsed as boolean")
                )

        # 4. Duplicates (after normalisation, so " 100" and "100" count as the same row).
        dupes = int(df.duplicated().sum())
        if dupes:
            df = df.drop_duplicates().reset_index(drop=True)
            actions.append(
                CleaningAction(
                    action="drop_duplicates", detail="exact duplicate rows removed", affected=dupes
                )
            )

        # 5. Rows with a missing target cannot be used for modelling, and imputing the
        #    target would leak made-up labels into evaluation, so drop them.
        if target and target in df.columns:
            missing_target = int(df[target].isna().sum())
            if missing_target:
                df = df[df[target].notna()].reset_index(drop=True)
                actions.append(
                    CleaningAction(
                        action="drop_rows",
                        column=target,
                        detail="target value missing",
                        affected=missing_target,
                    )
                )

        # 6. Mostly-empty columns are dropped; the rest are imputed.
        for col in list(df.columns):
            missing = int(df[col].isna().sum())
            if not missing:
                continue
            pct = 100 * missing / len(df)
            if pct > DROP_MISSING_PCT and col != target:
                df = df.drop(columns=col)
                kinds.pop(col, None)
                actions.append(
                    CleaningAction(
                        action="drop_column",
                        column=col,
                        detail=f"{pct:.0f}% missing",
                        affected=missing,
                    )
                )
                continue
            kind = kinds[col]
            if kind == ColumnKind.numeric:
                fill = df[col].median()
                df[col] = df[col].fillna(fill)
                detail = f"filled with median ({fill:.4g})"
            elif kind in (ColumnKind.categorical, ColumnKind.boolean, ColumnKind.text):
                mode = df[col].mode(dropna=True)
                if mode.empty:
                    continue
                df[col] = df[col].fillna(mode.iloc[0])
                detail = f"filled with most frequent value ({mode.iloc[0]!r})"
            else:  # dates and ids: imputing would invent facts, so leave them
                actions.append(
                    CleaningAction(
                        action="leave_missing",
                        column=col,
                        detail=f"{kind.value} column; not imputed",
                        affected=missing,
                    )
                )
                continue
            actions.append(
                CleaningAction(action="impute", column=col, detail=detail, affected=missing)
            )

        # 7. Constant columns carry no information.
        for col in list(df.columns):
            if col != target and df[col].nunique(dropna=True) <= 1 and len(df) > 1:
                df = df.drop(columns=col)
                kinds.pop(col, None)
                actions.append(
                    CleaningAction(action="drop_column", column=col, detail="constant value")
                )

        # 8. Flag (not remove) outliers with the IQR rule; removal is a judgement call.
        outliers: dict[str, int] = {}
        for col, kind in kinds.items():
            if kind != ColumnKind.numeric:
                continue
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                count = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
                if count:
                    outliers[col] = count

        report = CleaningReport(
            rows_before=rows_before,
            rows_after=len(df),
            columns_before=cols_before,
            columns_after=df.shape[1],
            actions=actions,
            outliers=outliers,
            column_kinds={c: kinds[c] for c in df.columns},
        )
        return CleaningResult(data=df, report=report)
