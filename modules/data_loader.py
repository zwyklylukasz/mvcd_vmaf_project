import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Możliwe nazwy kolumn w bazie MVCD (z lub bez sufiksu '_encode')
COLUMN_ALIASES = {
    "video_id": ["video", "video_id", "name"],
    "bitrate": ["bitrate", "bitrate_encode", "bit_rate", "kbps"],
    "resolution": ["resolution", "res", "height"],
    "codec": ["codec", "encoder"],
    "si": ["SI", "SI_encode", "si", "si_encode"],
    "ti": ["TI", "TI_encode", "ti", "ti_encode"],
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


def load_mvcd_data(
    mvcd_dir: str | Path = "MVCD",
    merged_csv: str | Path | None = None,
    use_siti: bool = True,
    sample_n: int | None = None,
):
    """Wczytuje i łączy Encoding + Video complexity z repozytorium MVCD."""
    if merged_csv is not None and Path(merged_csv).exists():
        df = pd.read_csv(merged_csv)
    else:
        mvcd_path = Path(mvcd_dir)
        df_enc = pd.read_csv(mvcd_path / "Encoding" / "encoding.csv")
        df_comp = pd.read_csv(mvcd_path / "Video complexity" / "complexity.csv")
        df = pd.merge(df_enc, df_comp, on="video", how="inner")

    col_video = _find_col(df, "video_id")
    col_bitrate = _find_col(df, "bitrate")
    col_res = _find_col(df, "resolution")
    col_codec = _find_col(df, "codec")
    col_vmaf = _find_col(df, "vmaf")

    data = pd.DataFrame({
        "video_id": df[col_video].astype(str),
        "bitrate": pd.to_numeric(df[col_bitrate], errors="coerce"),
        "resolution_num": _parse_resolution(df[col_res]),
        "resolution_raw": df[col_res].astype(str),
        "codec": df[col_codec].astype(str),
        "vmaf": pd.to_numeric(df[col_vmaf], errors="coerce"),
    })
    num_cols = ["bitrate", "resolution_num"]

    if use_siti:
        data["SI"] = pd.to_numeric(df[_find_col(df, "si")], errors="coerce")
        data["TI"] = pd.to_numeric(df[_find_col(df, "ti")], errors="coerce")
        num_cols.extend(["SI", "TI"])

    cat_cols = ["codec"]

    # Czyszczenie braków i wartości spoza skali 0-100
    data = data.dropna().reset_index(drop=True)
    data = data[(data["vmaf"] >= 0) & (data["vmaf"] <= 100)].reset_index(drop=True)

    # Opcjonalne zmniejszenie próbki do szybkich testów
    if sample_n is not None and len(data) > sample_n:
        data = data.sample(n=sample_n, random_state=42).reset_index(drop=True)

    X = data[num_cols + cat_cols]
    y = data["vmaf"]
    groups = data["video_id"]
    meta = data[["video_id", "codec", "resolution_raw", "bitrate"]]

    return X, y, groups, meta, num_cols, cat_cols


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )