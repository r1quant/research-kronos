"""
kronos_features.py — gerador FINAL de features de volatilidade do Kronos.

Autossuficiente: importa só a biblioteca Kronos (pasta model/ do repo clonado),
não importa nenhum dos scripts de análise que construímos. Coloque na raiz do
repo Kronos (mesmo nível de model/), com seu CSV de OHLCV na mesma pasta.

================================ O QUE ISTO GERA ================================
Para cada barra (âncora), roda UMA previsão do Kronos (o "cone" de caminhos
amostrados) e extrai features da DISPERSÃO do cone — a única coisa que, na nossa
análise, teve skill: prever VOLATILIDADE. NÃO há features de direção (a mediana
do Kronos empata com persistência; sem skill direcional).

FEATURES CORE (validadas: batem trailing/Parkinson, generalizam, IV-neutras no curto prazo):
  kvol_{h}h    : vol anualizada prevista pelo cone no horizonte h
  volexp_{h}h  : kvol_{h}h / trailing_vol  (Kronos diz vol acima/abaixo do recente; squeeze/thrust)
  trail_vol    : vol realizada trailing close-to-close (baseline, anualizada)
  park_vol     : vol Parkinson trailing (baseline, anualizada)

FEATURES EXPLORATÓRIAS (NÃO validadas; use com ceticismo, teste antes de confiar):
  coneskew_{h}h: assimetria dos retornos terminais entre caminhos
  conedu_{h}h  : razão semivol downside/upside dos retornos terminais

================================ CONFIG DO KRONOS ==============================
Decidida pelos testes: mini | lookback 400 | sample_count 32 | T=1.0 top_p=0.9 |
volume corrigido (base=turnover, quote=volume) | horizontes 6/12/24h.

Pré-requisitos:
    git clone https://github.com/shiyu-coder/Kronos.git ; cd Kronos
    pip install torch pandas numpy einops huggingface_hub tqdm
Uso:
    uv run kronos_features.py     # gera features_kronos.csv (indexado por data)
"""

import math
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# --- biblioteca Kronos (NÃO são nossos scripts) ---
from model import Kronos, KronosTokenizer
from model.kronos import sample_from_logits, calc_time_stamps

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
CSV_PATH       = "btc-usd_h1.csv"     # OHLCV (date,open,high,low,close,volume[,turnover])
OUT_CSV        = "features_kronos_btc.csv"
START_DATE     = None                  # ex.: "2025-08-01" p/ limitar o período; None = tudo
STRIDE         = 1                      # gera feature a cada STRIDE barras (1 = toda barra; suba p/ acelerar)

MODEL_NAME     = "mini"                # decidido: mini (maiores não agregam)
LOOKBACK       = 400
HORIZONS       = [6, 12, 24]           # horas (dados h1); 6h é o sweet spot validado
SAMPLE_COUNT   = 32                    # 20-40 basta (validado); 32 é seguro/rápido
BATCH_SIZE     = 32
T, TOP_P, TOP_K = 1.0, 0.9, 0
VOL_TRAIL_BARS = 24
VOLUME_MODE    = "corrected"           # volume=base(turnover), amount=quote(volume)
CLIP           = 5
FLUSH_EVERY    = 200                   # salva CSV parcial a cada N âncoras (segurança em runs longos)
# ----------------------------------------------------------------------

REGISTRY = {
    "mini":  ("NeoQuasar/Kronos-Tokenizer-2k",   "NeoQuasar/Kronos-mini",  2048),
    "small": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-small",  512),
    "base":  ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-base",   512),
}
TOK_ID, MDL_ID, MAX_CONTEXT = REGISTRY[MODEL_NAME]
PRED_LEN = max(HORIZONS)

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda:0"
else:
    DEVICE = "cpu"


# ======================== carregamento de dados ========================
def load_ohlcv(csv_path):
    """OHLC + volume(base) + amount(quote). 'turnover'=base(BTC), 'volume'=quote(USD)."""
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    ohlc = ["open", "high", "low", "close"]
    meanp = df[ohlc].mean(axis=1)
    out = df[["date"] + ohlc].copy()
    if VOLUME_MODE == "baseline":
        out["volume"] = df["volume"]; out["amount"] = df["volume"] * meanp
    else:
        if "turnover" in df.columns:
            out["volume"] = df["turnover"]; out["amount"] = df["volume"]
        else:
            out["amount"] = df["volume"]; out["volume"] = df["volume"] / meanp
    return out.dropna().reset_index(drop=True)


# ======================== inferência do cone ===========================
@torch.no_grad()
def cone_paths(tokenizer, model, x, x_stamp, y_stamp, pred_len, sample_count):
    """Roda a geração autoregressiva e devolve TODOS os caminhos (sem média).
    Retorna (sample_count, win, feat) em espaço NORMALIZADO."""
    x = torch.clip(x, -CLIP, CLIP)
    dev = x.device
    x = x.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(-1, x.size(1), x.size(2)).to(dev)
    x_stamp = x_stamp.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(-1, x_stamp.size(1), x_stamp.size(2)).to(dev)
    y_stamp = y_stamp.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(-1, y_stamp.size(1), y_stamp.size(2)).to(dev)

    x_token = tokenizer.encode(x, half=True)
    initial = x.size(1)
    bsz = x_token[0].size(0)
    total = initial + pred_len
    full_stamp = torch.cat([x_stamp, y_stamp], dim=1)

    gen_pre = x_token[0].new_empty(bsz, pred_len)
    gen_post = x_token[1].new_empty(bsz, pred_len)
    pre_buf = x_token[0].new_zeros(bsz, MAX_CONTEXT)
    post_buf = x_token[1].new_zeros(bsz, MAX_CONTEXT)
    blen = min(initial, MAX_CONTEXT)
    if blen > 0:
        s = max(0, initial - MAX_CONTEXT)
        pre_buf[:, :blen] = x_token[0][:, s:s + blen]
        post_buf[:, :blen] = x_token[1][:, s:s + blen]

    for i in range(pred_len):
        cur = initial + i
        wlen = min(cur, MAX_CONTEXT)
        inp = [pre_buf[:, :wlen], post_buf[:, :wlen]] if cur <= MAX_CONTEXT else [pre_buf, post_buf]
        cs = max(0, cur - MAX_CONTEXT)
        stamp = full_stamp[:, cs:cur, :].contiguous()
        s1, ctx = model.decode_s1(inp[0], inp[1], stamp)
        sp = sample_from_logits(s1[:, -1, :], temperature=T, top_k=TOP_K, top_p=TOP_P, sample_logits=True)
        s2 = model.decode_s2(ctx, sp)
        spo = sample_from_logits(s2[:, -1, :], temperature=T, top_k=TOP_K, top_p=TOP_P, sample_logits=True)
        gen_pre[:, i] = sp.squeeze(-1); gen_post[:, i] = spo.squeeze(-1)
        if cur < MAX_CONTEXT:
            pre_buf[:, cur] = sp.squeeze(-1); post_buf[:, cur] = spo.squeeze(-1)
        else:
            pre_buf.copy_(torch.roll(pre_buf, -1, 1)); post_buf.copy_(torch.roll(post_buf, -1, 1))
            pre_buf[:, -1] = sp.squeeze(-1); post_buf[:, -1] = spo.squeeze(-1)

    fpre = torch.cat([x_token[0], gen_pre], dim=1)
    fpost = torch.cat([x_token[1], gen_post], dim=1)
    cs = max(0, total - MAX_CONTEXT)
    inp = [fpre[:, cs:total].contiguous(), fpost[:, cs:total].contiguous()]
    z = tokenizer.decode(inp, half=True)
    return z.reshape(-1, sample_count, z.size(1), z.size(2)).cpu().numpy()


@torch.no_grad()
def forecast_cone(tokenizer, model, hist_df, x_ts, y_ts):
    """Devolve os caminhos de close previstos: (sample_count, PRED_LEN). Denormalizado."""
    price_cols = ["open", "high", "low", "close", "volume", "amount"]
    x = hist_df[price_cols].values.astype(np.float32)
    x_stamp = calc_time_stamps(x_ts).values.astype(np.float32)
    y_stamp = calc_time_stamps(y_ts).values.astype(np.float32)
    mean, std = x.mean(0), x.std(0)
    xn = np.clip((x - mean) / (std + 1e-5), -CLIP, CLIP)
    xt = torch.from_numpy(xn[None]).to(DEVICE)
    xs = torch.from_numpy(x_stamp[None]).to(DEVICE)
    ys = torch.from_numpy(y_stamp[None]).to(DEVICE)

    chunks, rem = [], SAMPLE_COUNT
    while rem > 0:
        c = min(BATCH_SIZE, rem)
        chunks.append(cone_paths(tokenizer, model, xt, xs, ys, PRED_LEN, c))
        rem -= c
    paths = np.concatenate(chunks, axis=1)[:, :, -PRED_LEN:, :]  # (1, S, PRED_LEN, feat)
    paths = paths * (std + 1e-5) + mean
    return paths[0, :, :, 3]  # close: (S, PRED_LEN)


# ======================== features ========================
def realized_vol(closes):
    closes = np.asarray(closes, float)
    return float(np.diff(np.log(np.clip(closes, 1e-9, None))).std())

def parkinson_vol(high, low):
    hl = np.log(np.asarray(high, float) / np.asarray(low, float))
    return float(np.sqrt(np.mean(hl ** 2) / (4 * np.log(2))))

def cone_features(cp, anchor_close, h, ann):
    """Features do cone no horizonte h (em barras). cp: (S, PRED_LEN) closes."""
    sub = cp[:, :h]
    full = np.concatenate([np.full((sub.shape[0], 1), anchor_close), sub], axis=1)
    logret = np.diff(np.log(np.clip(full, 1e-9, None)), axis=1)      # (S, h)
    kvol = float(logret.std(axis=1).mean()) * ann                    # vol anualizada do cone
    term = np.log(np.clip(sub[:, -1], 1e-9, None) / anchor_close)    # retorno terminal por caminho
    m = term.mean(); s = term.std()
    skew = float(((term - m) ** 3).mean() / (s ** 3 + 1e-12))
    down = math.sqrt(np.mean(np.clip(term, None, 0) ** 2))
    up = math.sqrt(np.mean(np.clip(term, 0, None) ** 2))
    du = float(down / (up + 1e-12))
    return kvol, skew, du


def main():
    df = load_ohlcv(CSV_PATH)
    if START_DATE is not None:
        df = df[df["date"] >= pd.Timestamp(START_DATE)].reset_index(drop=True)

    # fator de anualização a partir do passo temporal mediano
    dt_sec = df["date"].diff().dt.total_seconds().median()
    periods_per_year = (365.25 * 24 * 3600) / dt_sec
    ann = math.sqrt(periods_per_year) * 100.0
    print(f"[info] modelo={MODEL_NAME} device={DEVICE} | barras={len(df)} | "
          f"passo={dt_sec/3600:.2f}h | anualização×{ann:.1f} | horizontes={HORIZONS}")

    print("[info] carregando Kronos...")
    tokenizer = KronosTokenizer.from_pretrained(TOK_ID).to(DEVICE)
    model = Kronos.from_pretrained(MDL_ID).to(DEVICE)

    # features só usam o passado (hist [a-LOOKBACK, a)); o y_timestamp futuro é sintético,
    # então geramos âncora até a última barra sem precisar de barras "à frente".
    anchors = list(range(LOOKBACK, len(df), STRIDE))
    freq = df["date"].iloc[1] - df["date"].iloc[0]

    rows = []
    print(f"[info] gerando features em {len(anchors)} âncoras (stride={STRIDE})...")
    t0 = time.perf_counter()
    for a in tqdm(anchors, desc="features"):
        hist = df.iloc[a - LOOKBACK: a]                 # [a-LOOKBACK, a)  (não inclui a âncora futura)
        if len(hist) < LOOKBACK:
            continue
        x_ts = hist["date"]
        anchor_close = float(hist["close"].iloc[-1])
        # y_timestamps futuros (sintéticos, mesma cadência) — só p/ o modelo saber o prazo
        y_ts = pd.Series(pd.date_range(start=x_ts.iloc[-1] + freq, periods=PRED_LEN, freq=freq))

        try:
            cp = forecast_cone(tokenizer, model, hist, x_ts, y_ts)
        except Exception as e:
            print(f"  [skip @{a}] {e}"); continue

        trail = hist.iloc[-VOL_TRAIL_BARS:]
        tvol = realized_vol(trail["close"].values) * ann
        pvol = parkinson_vol(trail["high"].values, trail["low"].values) * ann

        row = {"date": x_ts.iloc[-1], "close": anchor_close,
               "trail_vol": round(tvol, 3), "park_vol": round(pvol, 3)}
        for h in HORIZONS:
            kvol, skew, du = cone_features(cp, anchor_close, h, ann)
            row[f"kvol_{h}h"] = round(kvol, 3)
            row[f"volexp_{h}h"] = round(kvol / (tvol + 1e-9), 4)   # core: squeeze/thrust
            row[f"coneskew_{h}h"] = round(skew, 4)                 # exploratória
            row[f"conedu_{h}h"] = round(du, 4)                     # exploratória
        rows.append(row)

        if len(rows) % FLUSH_EVERY == 0:
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"\n[ok] {len(rows)} linhas | {len(rows[0]) if rows else 0} colunas -> {OUT_CSV}")
    print(f"[tempo] {time.perf_counter() - t0:.1f}s")
    print("[lembrete] core = kvol_/volexp_/trail_vol/park_vol (validadas). "
          "coneskew_/conedu_ são EXPLORATÓRIAS — teste antes de confiar.")
    print("[lembrete] feature relativa à IV (kvol - IV) é um join downstream com seus dados Deribit.")


if __name__ == "__main__":
    main()