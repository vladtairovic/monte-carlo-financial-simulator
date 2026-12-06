"""Coleta e backup de fechamentos diários BTC-USD, em UTC."""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import yfinance as yf


TICKER = "BTC-USD"
SOURCE = "Yahoo Finance via yfinance"
SOURCE_URL = "https://finance.yahoo.com/quote/BTC-USD/history/"
REQUIRED_CLOSES = 366 + 30
BACKUP = Path(__file__).resolve().parents[1] / "data" / "btc_usd_daily.csv"


class MarketDataError(RuntimeError):
    pass


@dataclass(frozen=True)
class MarketData:
    close: pd.Series
    collected_at: pd.Timestamp
    status: str
    note: str = ""


def clean_closes(dates, values, today: pd.Timestamp) -> pd.Series:
    index = pd.DatetimeIndex(pd.to_datetime(dates, errors="coerce", utc=True), name="date_utc").normalize()
    numeric = pd.to_numeric(np.asarray(values), errors="coerce").astype(np.float64)
    valid = index.notna() & (index < today) & np.isfinite(numeric) & (numeric > 0)
    close = pd.Series(numeric[valid], index=index[valid], name="close_usd").sort_index(kind="stable")
    close = close[~close.index.duplicated(keep="last")]
    if len(close) >= REQUIRED_CLOSES:
        days = close.index.to_numpy(dtype="datetime64[ns]")
        gaps = np.flatnonzero(np.diff(days) != np.timedelta64(1, "D")) + 1
        boundaries = np.r_[0, gaps, len(close)]
        eligible = boundaries[1:][np.diff(boundaries) >= REQUIRED_CLOSES]
        if eligible.size:
            end = int(eligible[-1])
            return close.iloc[end - REQUIRED_CLOSES:end]
    raise MarketDataError(f"A série precisa conter {REQUIRED_CLOSES} fechamentos diários consecutivos e válidos.")


def read_backup(today: pd.Timestamp, path: Path = BACKUP) -> MarketData:
    try:
        frame = pd.read_csv(path, float_precision="round_trip")
        metadata = frame[["source", "collected_at_utc"]].drop_duplicates()
        if len(metadata) != 1 or metadata.iloc[0]["source"] != SOURCE:
            raise MarketDataError("A origem do CSV deve identificar a coleta via yfinance.")
        collected = pd.to_datetime(metadata.iloc[0]["collected_at_utc"], utc=True)
        if pd.isna(collected):
            raise MarketDataError("O CSV precisa informar a data de coleta.")
        return MarketData(clean_closes(frame["date_utc"], frame["close_usd"], today), collected, "CSV local")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise MarketDataError(f"Não foi possível ler o CSV em {path.name}.") from exc


def save_backup(data: MarketData, path: Path = BACKUP) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"date_utc": data.close.index.strftime("%Y-%m-%d"),
                          "close_usd": data.close.to_numpy(), "source": SOURCE,
                          "collected_at_utc": data.collected_at.isoformat()})
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False) as file:
        temporary = Path(file.name)
        try:
            frame.to_csv(file, index=False)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def refresh(today: pd.Timestamp, path: Path = BACKUP) -> MarketData:
    try:
        history = yf.Ticker(TICKER).history(
            interval="1d", start=(today.date() - timedelta(days=450)).isoformat(),
            end=today.date().isoformat(), auto_adjust=False, actions=False, timeout=6,
        )
        online = MarketData(clean_closes(history.index, history["Close"], today),
                            pd.Timestamp.now(tz="UTC"), "Yahoo Finance")
    except Exception as exc:
        raise MarketDataError("A consulta ao Yahoo Finance falhou ou retornou uma série incompleta.") from exc

    try:
        backup = read_backup(today, path)
    except MarketDataError:
        backup = None
    if backup is not None and backup.close.index[-1] > online.close.index[-1]:
        return MarketData(backup.close, backup.collected_at, backup.status,
                          "O CSV contém fechamentos mais recentes que a resposta do Yahoo Finance.")
    note = ""
    if online.close.index[-1].date() < today.date() - timedelta(days=1):
        note = "A projeção usa a série consecutiva mais recente disponível. O dia UTC anterior ficou fora dessa série."
    online = MarketData(online.close, online.collected_at, online.status, note)
    try:
        save_backup(online, path)
    except OSError:
        return MarketData(online.close, online.collected_at, online.status,
                          f"{note} A gravação do backup CSV falhou.".strip())
    return online


def load_market(today: pd.Timestamp, offline: bool = False, path: Path = BACKUP) -> MarketData:
    if offline:
        return read_backup(today, path)
    try:
        return refresh(today, path)
    except MarketDataError as online_error:
        try:
            backup = read_backup(today, path)
        except MarketDataError as backup_error:
            raise MarketDataError(f"{online_error} {backup_error}") from online_error
        return MarketData(backup.close, backup.collected_at, backup.status,
                          f"{online_error} Usando o backup local.")


if __name__ == "__main__":
    data = refresh(pd.Timestamp.now(tz="UTC").normalize())
    print(f"{data.status} | {len(data.close)} fechamentos | {data.close.index[0].date()} a {data.close.index[-1].date()}")
    if data.note:
        print(data.note)
