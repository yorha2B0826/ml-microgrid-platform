"""Cross-sectional preprocessing: MAD winsorization -> Z-Score -> Industry/Size neutralization.

Owner: Member 2 (因子工程 + 回归)
"""

import numpy as np
import pandas as pd


def winsorize_mad(series: pd.Series, n_mad: float = 3.0) -> pd.Series:
    """Cross-sectional Median Absolute Deviation (MAD) winsorization."""
    median = series.median()
    mad = (series - median).abs().median()
    if pd.isna(mad) or mad == 0:
        return series
    scaled_mad = 1.4826 * mad
    lower = median - n_mad * scaled_mad
    upper = median + n_mad * scaled_mad
    return series.clip(lower=lower, upper=upper)


def zscore_standardize(series: pd.Series) -> pd.Series:
    """Cross-sectional Z-Score standardization."""
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / std


def _neutralize_single_date(
    day_df: pd.DataFrame,
    factor_cols: list[str],
    industry_col: str,
    log_cap_col: str,
    n_mad: float,
) -> pd.DataFrame:
    """Execute MAD -> Z-Score -> Industry + Log-Market-Cap OLS residualization for one day."""
    out = day_df[factor_cols].astype(float).copy()

    # Step 1 & 2: MAD winsorize -> Z-Score cross-sectionally
    for col in factor_cols:
        s = out[col]
        if s.notna().sum() < 5:
            continue
        s = winsorize_mad(s, n_mad=n_mad)
        out[col] = zscore_standardize(s)

    # Step 3: Build design matrix X = [industry dummies, standardized log_market_cap]
    cap = pd.to_numeric(day_df[log_cap_col], errors="coerce")
    cap_valid = cap.notna()
    if cap_valid.sum() < 10:
        return out

    cap_filled = cap.fillna(cap.median())
    cap_z = zscore_standardize(cap_filled)

    ind_series = day_df[industry_col].fillna("Unknown").astype(str)
    ind_dummies = pd.get_dummies(ind_series, dtype=float)
    X_full = np.column_stack([ind_dummies.to_numpy(dtype=float), cap_z.to_numpy(dtype=float)])

    Y_mat = out.to_numpy(dtype=float)
    has_nan_col = np.isnan(Y_mat).any(axis=0)

    # Fast vectorized OLS for complete columns (einsum avoids macOS Accelerate warnings)
    complete_cols = np.flatnonzero(~has_nan_col)
    if len(complete_cols) > 0 and X_full.shape[0] > X_full.shape[1]:
        Y_sub = Y_mat[:, complete_cols]
        coef, *_ = np.linalg.lstsq(X_full, Y_sub, rcond=None)
        Y_mat[:, complete_cols] = Y_sub - np.einsum("ij,jk->ik", X_full, coef)

    # Per-column masked OLS for columns with partial NaNs
    for col_idx in np.flatnonzero(has_nan_col):
        y = Y_mat[:, col_idx]
        valid = np.isfinite(y)
        if valid.sum() <= X_full.shape[1] + 2:
            continue
        X_v = X_full[valid]
        y_v = y[valid]
        coef, *_ = np.linalg.lstsq(X_v, y_v, rcond=None)
        resid = np.full_like(y, np.nan)
        resid[valid] = y_v - np.einsum("ij,j->i", X_v, coef)
        Y_mat[:, col_idx] = resid

    # Step 4: Re-standardize residuals to mean=0, std=1
    result = pd.DataFrame(Y_mat, index=day_df.index, columns=factor_cols)
    for col in factor_cols:
        if result[col].notna().sum() >= 5:
            result[col] = zscore_standardize(result[col])
    return result


def neutralize_cross_section(
    df: pd.DataFrame,
    factor_cols: list[str],
    date_col: str = "date",
    industry_col: str = "industry",
    log_cap_col: str = "log_market_cap",
    n_mad: float = 3.0,
) -> pd.DataFrame:
    """Run strictly daily cross-sectional MAD -> Z-Score -> Industry/Size OLS neutralization.

    Guarantees zero time-series look-ahead bias: every day's statistics and OLS weights use
    only stocks on that single trade date.
    """
    result = df.copy()
    neutral_chunks = []
    for _, day_df in result.groupby(date_col, sort=False):
        neutral_chunks.append(
            _neutralize_single_date(
                day_df=day_df,
                factor_cols=factor_cols,
                industry_col=industry_col,
                log_cap_col=log_cap_col,
                n_mad=n_mad,
            )
        )
    neutral_all = pd.concat(neutral_chunks, axis=0).reindex(result.index)
    result[factor_cols] = neutral_all[factor_cols]
    return result
