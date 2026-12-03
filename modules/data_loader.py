import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLUMN_ALIASES = {
    "video_id": ["video", "video_id", "name"],
    "bitrate": ["bitrate", "bitrate_encode", "bit_rate", "kbps"],
    "resolution": ["resolution", "res", "height"],
    "codec": ["codec", "encoder"],
    "si": ["SI", "SI_encode", "si", "si_encode"],
    "ti": ["TI", "TI_encode", "ti", "ti_encode"],
    "framerate": ["framerate", "fps", "frame_rate"],
    "qp": ["qp", "crf"],
    "vmaf": ["vmaf", "VMAF", "vmaf_encode", "VMAF_encode"],
}


def _find_col(df: pd.DataFrame, key: str) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in COLUMN_ALIASES[key]:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    raise KeyError(
        f"Nie znaleziono kolumny dla '{key}'. Dostępne kolumny: {list(df.columns)}"
    )


def _parse_resolution(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)

    def convert(val):
        s = str(val).strip().lower()
        m_wh = re.match(r"^(\d+)\s*[x×]\s*(\d+)$", s)
        if m_wh:
            return float(int(m_wh.group(1)) * int(m_wh.group(2)))
        m_p = re.match(r"^(\d+)p?$", s)
        if m_p:
            return float(m_p.group(1))
        return np.nan

    return series.apply(convert)


def _parse_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = series.astype(str).str.lower().str.replace("fps", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def _load_merged_raw(mvcd_dir: str | Path = "MVCD", merged_csv: str | Path | None = None) -> pd.DataFrame:
    if merged_csv is not None and Path(merged_csv).exists():
        return pd.read_csv(merged_csv)
    mvcd_path = Path(mvcd_dir)
    df_enc = pd.read_csv(mvcd_path / "Encoding" / "encoding.csv")
    df_comp = pd.read_csv(mvcd_path / "Video complexity" / "complexity.csv")
    return pd.merge(df_enc, df_comp, on="video", how="inner")


def load_mvcd_data(
    mvcd_dir: str | Path = "MVCD",
    merged_csv: str | Path | None = None,
    use_siti: bool = True,
    sample_n: int | None = None,
):
    """
    Wersja bazowa (5 cech: bitrate, resolution_num, SI, TI, codec)
    dla skryptu run_rf_experiment.py.
    """
    df = _load_merged_raw(mvcd_dir=mvcd_dir, merged_csv=merged_csv)

    col_res = _find_col(df, "resolution")
    data = pd.DataFrame({
        "video_id": df[_find_col(df, "video_id")].astype(str),
        "bitrate": _parse_numeric(df[_find_col(df, "bitrate")]),
        "resolution_num": _parse_resolution(df[col_res]),
        "resolution_raw": df[col_res].astype(str),
        "codec": df[_find_col(df, "codec")].astype(str),
        "vmaf": _parse_numeric(df[_find_col(df, "vmaf")]),
    })
    num_cols = ["bitrate", "resolution_num"]

    if use_siti:
        data["SI"] = _parse_numeric(df[_find_col(df, "si")])
        data["TI"] = _parse_numeric(df[_find_col(df, "ti")])
        num_cols.extend(["SI", "TI"])

    cat_cols = ["codec"]
    data = data.dropna().reset_index(drop=True)
    data = data[(data["vmaf"] >= 0) & (data["vmaf"] <= 100)].reset_index(drop=True)

    if sample_n is not None and len(data) > sample_n:
        data = data.sample(n=sample_n, random_state=42).reset_index(drop=True)

    X = data[num_cols + cat_cols]
    y = data["vmaf"]
    groups = data["video_id"]
    meta = data[["video_id", "codec", "resolution_raw", "bitrate"]]

    return X, y, groups, meta, num_cols, cat_cols


def load_mvcd_dataset(mvcd_dir: str | Path = "MVCD", merged_csv: str | Path | None = None):
    """
    Wersja docelowa (7 cech: bitrate, resolution_num, SI, TI, framerate, qp, codec)
    dla skryptów RandomForestRegressor_exp.py, GradientBoostingRegressor_exp.py
    i CustomRidgeRegressor_exp.py.
    """
    df = _load_merged_raw(mvcd_dir=mvcd_dir, merged_csv=merged_csv)

    col_res = _find_col(df, "resolution")
    data = pd.DataFrame({
        "video_id": df[_find_col(df, "video_id")].astype(str),
        "bitrate": _parse_numeric(df[_find_col(df, "bitrate")]),
        "resolution_num": _parse_resolution(df[col_res]),
        "resolution_raw": df[col_res].astype(str),
        "SI": _parse_numeric(df[_find_col(df, "si")]),
        "TI": _parse_numeric(df[_find_col(df, "ti")]),
        "framerate": _parse_numeric(df[_find_col(df, "framerate")]),
        "qp": _parse_numeric(df[_find_col(df, "qp")]),
        "codec": df[_find_col(df, "codec")].astype(str),
        "vmaf": _parse_numeric(df[_find_col(df, "vmaf")]),
    })

    data = data.dropna().reset_index(drop=True)
    data = data[(data["vmaf"] >= 0) & (data["vmaf"] <= 100)].reset_index(drop=True)

    num_cols = ["bitrate", "resolution_num", "SI", "TI", "framerate", "qp"]
    cat_cols = ["codec"]

    X = data[num_cols + cat_cols]
    y = data["vmaf"]
    groups = data["video_id"]
    meta = data[["video_id", "codec", "resolution_raw", "bitrate", "framerate", "qp"]]

    return X, y, groups, meta, num_cols, cat_cols


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )