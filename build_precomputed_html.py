"""
事前計算＋純JS切り替え式の単一インタラクティブ HTML ビルダー（プロトタイプ）。
Python / Pyodide (WASM) を使わずに、スライダー操作を 0ms（60fps）で再現する。
"""
import json
import pathlib
import numpy as np
import pandas as pd


def unfold(X: np.ndarray, mode: int) -> np.ndarray:
    return np.moveaxis(X, mode, 0).reshape(X.shape[mode], -1, order="F")


def fold(mat: np.ndarray, mode: int, shape: tuple[int, ...]) -> np.ndarray:
    full_shape = (shape[mode],) + tuple(s for m, s in enumerate(shape) if m != mode)
    return np.moveaxis(mat.reshape(full_shape, order="F"), 0, mode)


def mode_n_product(X: np.ndarray, M: np.ndarray, mode: int) -> np.ndarray:
    new_shape = list(X.shape)
    new_shape[mode] = M.shape[0]
    return fold(M @ unfold(X, mode), mode, tuple(new_shape))


def khatri_rao(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    R = A.shape[1]
    return np.einsum("ir,jr->ijr", A, B).reshape(A.shape[0] * B.shape[0], R)


def cp_als(X: np.ndarray, rank: int, max_iter: int = 80, seed: int = 42):
    rng = np.random.default_rng(seed)
    I, J, K = X.shape
    A = rng.standard_normal((I, rank))
    B = rng.standard_normal((J, rank))
    C = rng.standard_normal((K, rank))
    eps = 1e-10 * np.eye(rank)
    norm_X = float(np.linalg.norm(X)) + 1e-12
    X1, X2, X3 = unfold(X, 0), unfold(X, 1), unfold(X, 2)
    weights = np.ones(rank)
    for _ in range(max_iter):
        A = X1 @ khatri_rao(C, B) @ np.linalg.inv((C.T @ C) * (B.T @ B) + eps)
        A /= np.where(np.linalg.norm(A, axis=0) < 1e-12, 1.0, np.linalg.norm(A, axis=0))
        B = X2 @ khatri_rao(C, A) @ np.linalg.inv((C.T @ C) * (A.T @ A) + eps)
        B /= np.where(np.linalg.norm(B, axis=0) < 1e-12, 1.0, np.linalg.norm(B, axis=0))
        C = X3 @ khatri_rao(B, A) @ np.linalg.inv((B.T @ B) * (A.T @ A) + eps)
        weights = np.linalg.norm(C, axis=0)
        C /= np.where(weights < 1e-12, 1.0, weights)
    order = np.argsort(-weights)
    weights, A, B, C = weights[order], A[:, order], B[:, order], C[:, order]
    # 符号を揃えて見やすくする
    for M in (A, B, C):
        for r in range(rank):
            if M[np.argmax(np.abs(M[:, r])), r] < 0:
                M[:, r] = -M[:, r]
    X_hat = np.einsum("r,ir,jr,kr->ijk", weights, A, B, C)
    rel_err = float(np.linalg.norm(X - X_hat)) / norm_X
    return weights, (A, B, C), X_hat, rel_err


def tucker_hooi(X: np.ndarray, ranks: tuple[int, int, int], max_iter: int = 18):
    factors = [np.linalg.svd(unfold(X, m), full_matrices=False)[0][:, :r] for m, r in enumerate(ranks)]
    norm_X = float(np.linalg.norm(X)) + 1e-12
    for _ in range(max_iter):
        for mode in range(3):
            Y = X
            for m in range(3):
                if m != mode:
                    Y = mode_n_product(Y, factors[m].T, m)
            factors[mode] = np.linalg.svd(unfold(Y, mode), full_matrices=False)[0][:, : ranks[mode]]
    G = mode_n_product(mode_n_product(mode_n_product(X, factors[0].T, 0), factors[1].T, 1), factors[2].T, 2)
    X_hat = mode_n_product(mode_n_product(mode_n_product(G, factors[0], 0), factors[1], 1), factors[2], 2)
    rel_err = float(np.linalg.norm(X - X_hat)) / norm_X
    return G, factors, X_hat, rel_err


def cmtf_als(shape, indices, values, u_base, Y_mat, rank=3, alpha=1.0, reg=4.0, max_iter=30, seed=42):
    rng = np.random.default_rng(seed)
    ii, jj, kk = indices
    y = values - u_base[ii]
    I, J, K = shape
    G = Y_mat.shape[1]
    A = 0.2 * rng.standard_normal((I, rank))
    B = 0.2 * rng.standard_normal((J, rank))
    C = 0.2 * rng.standard_normal((K, rank))
    D = 0.2 * rng.standard_normal((G, rank))
    eye = reg * np.eye(rank)
    by_i = [np.where(ii == i)[0] for i in range(I)]
    by_j = [np.where(jj == j)[0] for j in range(J)]
    by_k = [np.where(kk == k)[0] for k in range(K)]
    for _ in range(max_iter):
        for i, pos in enumerate(by_i):
            if len(pos):
                M = B[jj[pos]] * C[kk[pos]]
                A[i] = np.linalg.solve(M.T @ M + eye, M.T @ y[pos])
        DtD, YD = D.T @ D, Y_mat @ D
        for j, pos in enumerate(by_j):
            if len(pos):
                M = A[ii[pos]] * C[kk[pos]]
                B[j] = np.linalg.solve(M.T @ M + alpha * DtD + eye, M.T @ y[pos] + alpha * YD[j])
            else:
                B[j] = np.linalg.solve(alpha * DtD + eye, alpha * YD[j])
        for k, pos in enumerate(by_k):
            if len(pos):
                M = A[ii[pos]] * B[jj[pos]]
                C[k] = np.linalg.solve(M.T @ M + eye, M.T @ y[pos])
        if alpha > 0:
            D = np.linalg.solve(alpha * (B.T @ B) + eye, alpha * (B.T @ Y_mat)).T
    return A, B, C, D


def rlist(arr: np.ndarray, nd: int = 3):
    return np.round(arr, nd).tolist()


def precompute_all() -> dict:
    # 1. Mode-n Unfolding (3 x 4 x 2)
    X_demo = np.array([[[100*(i+1)+10*(j+1)+(k+1) for k in range(2)] for j in range(4)] for i in range(3)])
    unfold_data = {}
    for m in range(3):
        mat = unfold(X_demo, m)
        unfold_data[str(m)] = {
            "shape": list(mat.shape),
            "values": mat.tolist(),
        }

    # 2. CP-ALS (R=1..6 x noise=[0.0, 0.05, 0.15, 0.30])
    ig, jg, kg = np.linspace(0, 1, 12), np.linspace(0, 1, 12), np.linspace(0, 1, 8)
    At = np.column_stack([np.exp(-((ig-0.25)/0.16)**2), np.exp(-((ig-0.75)/0.16)**2), 0.5+0.5*np.sin(2*np.pi*ig)])
    Bt = np.column_stack([np.exp(-((jg-0.30)/0.18)**2), 0.5+0.5*np.cos(np.pi*jg), np.exp(-((jg-0.72)/0.15)**2)])
    Ct = np.column_stack([np.linspace(1.0, 0.2, 8), np.linspace(0.2, 1.0, 8), np.sin(np.pi*kg)+0.25])
    X_cp_clean = np.einsum("ir,jr,kr->ijk", At, Bt, Ct)
    noises = [0.0, 0.05, 0.15, 0.30]
    cp_data = {}
    for sig in noises:
        rng = np.random.default_rng(0)
        X_obs = X_cp_clean + sig * rng.standard_normal(X_cp_clean.shape)
        for R in range(1, 7):
            w, (Ah, Bh, Ch), Xh, err = cp_als(X_obs, rank=R)
            cp_data[f"{R}_{sig:.2f}"] = {
                "obs": rlist(X_obs[:, :, 0]),
                "hat": rlist(Xh[:, :, 0]),
                "diff": rlist(np.abs(X_obs[:, :, 0] - Xh[:, :, 0])),
                "A": rlist(Ah), "B": rlist(Bh), "C": rlist(Ch),
                "w": rlist(w, 2), "err": round(err, 4),
                "params": int(R * sum(X_obs.shape)),
                "comp": round(R * sum(X_obs.shape) / X_obs.size * 100, 1),
            }

    # 3. Tucker-HOOI (R1=R2 in 1..6, R3 in 1..4)
    xt, yt = np.linspace(-1, 1, 16), np.linspace(-1, 1, 16)
    XX, YY = np.meshgrid(xt, yt, indexing="ij")
    tg = np.linspace(0, 2*np.pi, 10, endpoint=False)
    X_tk = np.stack([
        np.cos(t)*np.exp(-3.0*((XX-0.35)**2+(YY+0.25)**2))
        + np.sin(t)*np.exp(-3.5*((XX+0.35)**2+(YY-0.30)**2))
        + 0.35*np.sin(2.5*XX+t)*np.cos(2.0*YY)
        for t in tg
    ], axis=2)
    tk_data = {"orig": rlist(X_tk[:, :, 0]), "states": {}}
    for r12 in range(1, 7):
        for r3 in range(1, 5):
            G, _, Xh, err = tucker_hooi(X_tk, (r12, r12, r3))
            n_p = r12*r12*r3 + 16*r12 + 16*r12 + 10*r3
            tk_data["states"][f"{r12}_{r3}"] = {
                "hat": rlist(Xh[:, :, 0]),
                "diff": rlist(np.abs(X_tk[:, :, 0] - Xh[:, :, 0])),
                "core": rlist(np.abs(unfold(G, 0))),
                "err": round(err, 4),
                "params": int(n_p),
                "comp": round(n_p / X_tk.size * 100, 1),
            }

    # 4. MovieLens CMTF Cold-Start (alpha sweep)
    r_df = pd.read_csv("data/ml-latest-small/ratings.csv")
    m_df = pd.read_csv("data/ml-latest-small/movies.csv")
    dt = pd.to_datetime(r_df["timestamp"], unit="s")
    r_df["period"] = pd.cut(dt.dt.hour, bins=[-1, 5, 11, 17, 23], labels=[0, 1, 2, 3]).astype(int)
    top_u = r_df["userId"].value_counts().head(50).index.tolist()
    top_m = r_df["movieId"].value_counts().head(120).index.tolist()
    sub = r_df[r_df["userId"].isin(top_u) & r_df["movieId"].isin(top_m)].copy()
    sub["u"] = sub["userId"].map({u: i for i, u in enumerate(top_u)})
    sub["m"] = sub["movieId"].map({mi: i for i, mi in enumerate(top_m)})
    agg = sub.groupby(["u", "m", "period"], as_index=False)["rating"].mean()
    meta = m_df.set_index("movieId").loc[top_m].reset_index()
    genres = sorted({g for gs in meta["genres"] for g in gs.split("|") if g != "(no genres listed)"})
    Y = np.zeros((120, len(genres)))
    for j, gs in enumerate(meta["genres"]):
        for g in gs.split("|"):
            if g in genres:
                Y[j, genres.index(g)] = 1.0
    Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    top_g_idx = np.argsort(-Y.sum(axis=0))[:10]
    top_g_names = [genres[i] for i in top_g_idx]

    cold_m = sorted(np.random.default_rng(7).choice(120, size=24, replace=False).tolist())
    tr, te = agg[~agg["m"].isin(cold_m)], agg[agg["m"].isin(cold_m)]
    mu_g = float(tr["rating"].mean())
    u_base = tr.groupby("u")["rating"].mean().reindex(range(50)).fillna(mu_g).values

    alphas = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0]
    cmtf_states = {}
    rmses = []
    cold_arr = np.array(cold_m)
    for al in alphas:
        A, B, C, D = cmtf_als((50, 120, 4), (tr["u"].values, tr["m"].values, tr["period"].values),
                              tr["rating"].values, u_base, Yn, rank=3, alpha=al, reg=4.0)
        res_t = te["rating"].values - u_base[te["u"].values]
        res_p = np.sum(A[te["u"].values] * B[te["m"].values] * C[te["period"].values], axis=1)
        pred = np.clip(u_base[te["u"].values] + res_p, 0.5, 5.0)
        rmse = float(np.sqrt(np.mean((te["rating"].values - pred) ** 2)))
        corr = float(np.corrcoef(res_t, res_p)[0, 1]) if np.std(res_p) > 1e-9 else 0.0
        rmses.append(round(rmse, 4))
        # User 0 (night) cold-start Top-5
        sc = np.clip(u_base[0] + (A[0] * C[3]) @ B[cold_arr].T, 0.5, 5.0)
        recs = []
        for pos in np.argsort(-sc)[:5]:
            row = meta.iloc[int(cold_arr[pos])]
            recs.append({
                "title": row["title"],
                "genres": row["genres"],
                "cmtf": round(float(sc[pos]), 3),
                "cp": round(float(u_base[0]), 3),
            })
        cmtf_states[f"{al:.1f}"] = {
            "rmse": round(rmse, 4),
            "corr": round(corr, 3),
            "D": rlist(D[top_g_idx, :]),
            "recs": recs,
        }

    return {
        "unfold": unfold_data,
        "cp": {"noises": noises, "states": cp_data},
        "tucker": tk_data,
        "cmtf": {"alphas": alphas, "rmses": rmses, "genres": top_g_names, "user_id": int(top_u[0]), "states": cmtf_states},
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>テンソル分解インタラクティブ教材（事前計算・爆速単一HTML版）</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;700&family=Noto+Serif+JP:wght@600;700&display=swap" rel="stylesheet">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root { --bg:#f8fafc; --card:#ffffff; --border:#e2e8f0; --text:#0f172a; --muted:#475569; --accent:#2563eb; }
  * { box-sizing: border-box; }
  body { margin:0; padding:24px 16px 64px; background:var(--bg); color:var(--text); font-family:'Noto Sans JP',sans-serif; line-height:1.65; }
  .wrap { max-width:1080px; margin:0 auto; }
  h1, h2, h3 { font-family:'Noto Serif JP',serif; color:#0f172a; }
  h1 { font-size:28px; margin-bottom:6px; }
  .badge { display:inline-block; background:#dbeafe; color:#1e40af; font-size:12px; font-weight:700; padding:3px 10px; border-radius:999px; margin-bottom:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px 22px; margin:18px 0; box-shadow:0 1px 3px rgba(15,23,42,.04); }
  .controls { display:flex; flex-direction:column; gap:10px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px 16px; margin:12px 0 16px; }
  .ctrl-row { display:flex; align-items:center; gap:12px; flex-wrap:wrap; font-size:13.5px; }
  .ctrl-row label { min-width:190px; font-weight:500; color:#334155; }
  .ctrl-row input[type=range] { width:260px; accent-color:var(--accent); }
  .val { font-weight:700; color:#1d4ed8; min-width:60px; }
  .metric-bar { font-size:14px; background:#eff6ff; border-left:4px solid #2563eb; padding:8px 12px; border-radius:4px; margin-bottom:10px; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media (max-width:820px){ .grid2 { grid-template-columns:1fr; } }
  table { width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid #e2e8f0; }
  th { background:#f8fafc; font-weight:700; }
  .radio-grp { display:flex; gap:10px; flex-wrap:wrap; }
  .radio-btn { padding:6px 14px; border:1px solid #cbd5e1; border-radius:6px; background:#fff; cursor:pointer; font-family:inherit; font-size:13px; }
  .radio-btn.active { background:#2563eb; color:#fff; border-color:#2563eb; font-weight:700; }
</style>
</head>
<body>
<div class="wrap">
  <span class="badge">事前計算・純JS切替プロトタイプ（Pyodide/WASM不要・起動0.1秒・60fps）</span>
  <h1>テンソル分解インタラクティブ教材（事前計算・単一HTML版）</h1>
  <p style="color:var(--muted); margin-top:4px;">
    Python 側で全スライダー状態を事前計算し、コンパクトな JSON としてこの単一 HTML に埋め込んでいます。
    ブラウザで開いた瞬間に立ち上がり、スライダー操作も <b>0ms（再計算待ちゼロ）</b> でヌルヌル動きます。
  </p>

  <!-- Section 1: Mode-n Unfolding -->
  <div class="card">
    <h2>1. モード-n 展開（Matricization / Unfolding）</h2>
    <p style="color:var(--muted); font-size:14px;">3階テンソル X (3×4×2) をどのモードのファイバーで並べるかを切り替えます（値 = 100·i + 10·j + k）。</p>
    <div class="controls">
      <div class="radio-grp" id="unfold-btns">
        <button class="radio-btn active" data-mode="0">Mode 1 展開 X_(1) (3×8)</button>
        <button class="radio-btn" data-mode="1">Mode 2 展開 X_(2) (4×6)</button>
        <button class="radio-btn" data-mode="2">Mode 3 展開 X_(3) (2×12)</button>
      </div>
    </div>
    <div id="plot-unfold" style="height:290px;"></div>
  </div>

  <!-- Section 2: CP-ALS -->
  <div class="card">
    <h2>2. CP分解（CP-ALS）— ランク R とノイズ強度の影響</h2>
    <p style="color:var(--muted); font-size:14px;">真のランク R=3 の合成テンソル（12×12×8）に対する CP-ALS の再構成と抽出因子 A, B, C（計 24 パターン事前計算済み）。</p>
    <div class="controls">
      <div class="ctrl-row">
        <label>CP ランク R (1〜6)</label>
        <input type="range" id="cp-r" min="1" max="6" step="1" value="3">
        <span class="val" id="cp-r-val">3</span>
      </div>
      <div class="ctrl-row">
        <label>ノイズ強度 σ</label>
        <input type="range" id="cp-n" min="0" max="3" step="1" value="1">
        <span class="val" id="cp-n-val">0.05</span>
      </div>
    </div>
    <div class="metric-bar" id="cp-metric"></div>
    <div id="plot-cp-hm" style="height:280px;"></div>
    <div id="plot-cp-fac" style="height:280px;"></div>
  </div>

  <!-- Section 3: Tucker-HOOI -->
  <div class="card">
    <h2>3. Tucker分解（HOOI）— モード別ランクとコアエネルギー集中</h2>
    <p style="color:var(--muted); font-size:14px;">16×16×10 テンソルに対する空間ランク (R₁=R₂) と時間ランク (R₃) の圧縮トレードオフ（計 24 パターン事前計算済み）。</p>
    <div class="controls">
      <div class="ctrl-row">
        <label>空間ランク R₁ = R₂ (1〜6)</label>
        <input type="range" id="tk-r12" min="1" max="6" step="1" value="3">
        <span class="val" id="tk-r12-val">3</span>
      </div>
      <div class="ctrl-row">
        <label>時間ランク R₃ (1〜4)</label>
        <input type="range" id="tk-r3" min="1" max="4" step="1" value="2">
        <span class="val" id="tk-r3-val">2</span>
      </div>
    </div>
    <div class="metric-bar" id="tk-metric"></div>
    <div id="plot-tk-hm" style="height:280px;"></div>
    <div id="plot-tk-core" style="height:250px;"></div>
  </div>

  <!-- Section 4: MovieLens CMTF Cold-Start -->
  <div class="card">
    <h2>4. 実データ MovieLens：結合テンソル分解（CMTF）によるコールドスタート推薦</h2>
    <p style="color:var(--muted); font-size:14px;">評価テンソル (50×120×4) と映画ジャンル行列 (120×18) を結合し、評価 0 件の新着 24 映画を予測します。</p>
    <div class="controls">
      <div class="ctrl-row">
        <label>ジャンル結合重み α（0＝通常CP）</label>
        <input type="range" id="cmtf-a" min="0" max="7" step="1" value="4">
        <span class="val" id="cmtf-a-val">3.0</span>
      </div>
    </div>
    <div class="metric-bar" id="cmtf-metric"></div>
    <div class="grid2">
      <div id="plot-cmtf-curve" style="height:310px;"></div>
      <div id="plot-cmtf-d" style="height:310px;"></div>
    </div>
    <h3 style="margin-top:16px; font-size:16px;">評価 0 件の新着映画 Top-5 推薦（夜時間帯）</h3>
    <table id="cmtf-table">
      <thead><tr><th>順位</th><th>新着映画タイトル</th><th>ジャンル</th><th>CMTF 予測</th><th>通常 CP (α=0)</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>
</div>

<script>
const DATA = __PRECOMPUTED_JSON__;
const FONT = { family: "Noto Sans JP, sans-serif", size: 12, color: "#1e293b" };
const PAL = ["#2563eb","#dc2626","#059669","#d97706","#7c3aed","#0891b2","#db2777","#65a30d","#475569","#ea580c","#0d9488","#9333ea"];
const CFG = { responsive: true, displayModeBar: false };

// 1. Unfolding
function renderUnfold(modeStr) {
  const u = DATA.unfold[modeStr];
  const [nr, nc] = u.shape;
  const z = Array.from({length: nr}, () => Array.from({length: nc}, (_, c) => c));
  const cscale = [];
  for (let c = 0; c < nc; c++) {
    const col = PAL[c % PAL.length];
    cscale.push([c / nc, col], [(c + 1) / nc, col]);
  }
  Plotly.react("plot-unfold", [{
    type: "heatmap", z,
    x: Array.from({length: nc}, (_, c) => `col ${c+1}`),
    y: Array.from({length: nr}, (_, r) => `row ${r+1}`),
    text: u.values.map(row => row.map(String)),
    texttemplate: "%{text}",
    textfont: { size: nc <= 8 ? 13 : 11, color: "#fff" },
    colorscale: cscale, zmin: 0, zmax: nc, showscale: false, xgap: 3, ygap: 3,
    hovertemplate: "%{y}, %{x}<br>要素 (i,j,k): %{text}<extra></extra>"
  }], {
    font: FONT, template: "plotly_white",
    title: `Mode ${Number(modeStr)+1} 展開 X_(${Number(modeStr)+1})  shape = (${nr} × ${nc})`,
    yaxis: { autorange: "reversed" }, margin: { l: 60, r: 20, t: 45, b: 40 }
  }, CFG);
}

document.querySelectorAll("#unfold-btns .radio-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#unfold-btns .radio-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderUnfold(btn.dataset.mode);
  });
});

// 2. CP-ALS
function renderCP() {
  const R = Number(document.getElementById("cp-r").value);
  const ni = Number(document.getElementById("cp-n").value);
  const sig = DATA.cp.noises[ni];
  document.getElementById("cp-r-val").textContent = R;
  document.getElementById("cp-n-val").textContent = sig.toFixed(2);
  const st = DATA.cp.states[`${R}_${sig.toFixed(2)}`];
  document.getElementById("cp-metric").innerHTML =
    `<b>CP-ALS (R=${R}, σ=${sig.toFixed(2)})：</b> 相対再構成誤差 = <b>${st.err.toFixed(4)}</b> ／ パラメータ数 = <b>${st.params}</b>（圧縮率 ${st.comp}%）`;

  Plotly.react("plot-cp-hm", [
    { type:"heatmap", z:st.obs, colorscale:"Viridis", xaxis:"x1", yaxis:"y1", showscale:false },
    { type:"heatmap", z:st.hat, colorscale:"Viridis", xaxis:"x2", yaxis:"y2", showscale:false },
    { type:"heatmap", z:st.diff, colorscale:"Magma", zmin:0, zmax:0.6, xaxis:"x3", yaxis:"y3", colorbar:{len:0.85} }
  ], {
    font: FONT, grid:{rows:1, columns:3, pattern:"independent"},
    yaxis:{autorange:"reversed"}, yaxis2:{autorange:"reversed"}, yaxis3:{autorange:"reversed"},
    annotations: [
      {text:"観測スライス X[:,:,0]", x:0.15, y:1.12, xref:"paper", yref:"paper", showarrow:false, font:{size:13}},
      {text:`CP再構成 (R=${R})`, x:0.50, y:1.12, xref:"paper", yref:"paper", showarrow:false, font:{size:13}},
      {text:"残差 |X - X̂|", x:0.85, y:1.12, xref:"paper", yref:"paper", showarrow:false, font:{size:13}},
    ],
    margin:{l:35, r:45, t:40, b:25}
  }, CFG);

  const traces = [];
  for (let r = 0; r < R; r++) {
    const col = PAL[r % PAL.length];
    const lbl = `r=${r+1} (λ=${st.w[r]})`;
    [st.A, st.B, st.C].forEach((M, mi) => {
      traces.push({
        type:"scatter", mode:"lines+markers",
        x: M.map((_, idx) => idx), y: M.map(row => row[r]),
        name: lbl, legendgroup: lbl, showlegend: mi === 0,
        line:{color:col, width:2}, marker:{size:4},
        xaxis:`x${mi+1}`, yaxis:`y${mi+1}`
      });
    });
  }
  Plotly.react("plot-cp-fac", traces, {
    font: FONT, grid:{rows:1, columns:3, pattern:"independent"},
    legend:{orientation:"h", y:1.18, x:0.5, xanchor:"center"},
    annotations: [
      {text:"因子 A (Mode 1)", x:0.15, y:1.05, xref:"paper", yref:"paper", showarrow:false, font:{size:12}},
      {text:"因子 B (Mode 2)", x:0.50, y:1.05, xref:"paper", yref:"paper", showarrow:false, font:{size:12}},
      {text:"因子 C (Mode 3)", x:0.85, y:1.05, xref:"paper", yref:"paper", showarrow:false, font:{size:12}},
    ],
    margin:{l:35, r:20, t:65, b:30}
  }, CFG);
}
document.getElementById("cp-r").addEventListener("input", renderCP);
document.getElementById("cp-n").addEventListener("input", renderCP);

// 3. Tucker-HOOI
function renderTucker() {
  const r12 = Number(document.getElementById("tk-r12").value);
  const r3 = Number(document.getElementById("tk-r3").value);
  document.getElementById("tk-r12-val").textContent = r12;
  document.getElementById("tk-r3-val").textContent = r3;
  const st = DATA.tucker.states[`${r12}_${r3}`];
  document.getElementById("tk-metric").innerHTML =
    `<b>Tucker-HOOI (${r12}, ${r12}, ${r3})：</b> 相対再構成誤差 = <b>${st.err.toFixed(4)}</b> ／ パラメータ数 = <b>${st.params}</b>（圧縮率 ${st.comp}%）`;

  Plotly.react("plot-tk-hm", [
    { type:"heatmap", z:DATA.tucker.orig, colorscale:"RdBu", reversescale:true, zmin:-1, zmax:1, xaxis:"x1", yaxis:"y1", showscale:false },
    { type:"heatmap", z:st.hat, colorscale:"RdBu", reversescale:true, zmin:-1, zmax:1, xaxis:"x2", yaxis:"y2", showscale:false },
    { type:"heatmap", z:st.diff, colorscale:"Magma", zmin:0, zmax:0.4, xaxis:"x3", yaxis:"y3", colorbar:{len:0.85} }
  ], {
    font: FONT, grid:{rows:1, columns:3, pattern:"independent"},
    yaxis:{autorange:"reversed"}, yaxis2:{autorange:"reversed"}, yaxis3:{autorange:"reversed"},
    annotations: [
      {text:"元のスライス X[:,:,0]", x:0.15, y:1.12, xref:"paper", yref:"paper", showarrow:false, font:{size:13}},
      {text:`Tucker再構成 (${r12},${r12},${r3})`, x:0.50, y:1.12, xref:"paper", yref:"paper", showarrow:false, font:{size:13}},
      {text:"残差 |X - X̂|", x:0.85, y:1.12, xref:"paper", yref:"paper", showarrow:false, font:{size:13}},
    ],
    margin:{l:35, r:45, t:40, b:25}
  }, CFG);

  Plotly.react("plot-tk-core", [{
    type:"heatmap", z:st.core, colorscale:"YlOrRd",
    colorbar:{title:"|G_(1)|"}
  }], {
    font: FONT, title:`コアテンソル G のエネルギー分布 |G_(1)| (shape=${r12}×${r12*r3})`,
    yaxis:{autorange:"reversed", title:"Mode 1"}, xaxis:{title:"Mode 2 × Mode 3"},
    margin:{l:55, r:35, t:45, b:40}
  }, CFG);
}
document.getElementById("tk-r12").addEventListener("input", renderTucker);
document.getElementById("tk-r3").addEventListener("input", renderTucker);

// 4. MovieLens CMTF
function renderCMTF() {
  const ai = Number(document.getElementById("cmtf-a").value);
  const al = DATA.cmtf.alphas[ai];
  document.getElementById("cmtf-a-val").textContent = al.toFixed(1);
  const st = DATA.cmtf.states[al.toFixed(1)];
  document.getElementById("cmtf-metric").innerHTML =
    `<b>MovieLens CMTF (α=${al.toFixed(1)}, R=3)：</b> 新着24映画 RMSE = <b>${st.rmse.toFixed(4)}</b> ／ 残差相関 r = <b>${st.corr.toFixed(3)}</b>（通常CP α=0 は ${DATA.cmtf.rmses[0].toFixed(4)}）`;

  Plotly.react("plot-cmtf-curve", [
    { type:"scatter", mode:"lines+markers", x:DATA.cmtf.alphas, y:DATA.cmtf.rmses, name:"CMTF RMSE", line:{color:"#2563eb", width:2.3}, marker:{size:7} },
    { type:"scatter", mode:"markers", x:[al], y:[st.rmse], name:`現在 α=${al.toFixed(1)}`, marker:{color:"#dc2626", size:12} }
  ], {
    font: FONT, title:"結合重み α とコールドスタート RMSE",
    xaxis:{title:"ジャンル結合重み α"}, yaxis:{title:"Test RMSE"},
    legend:{orientation:"h", y:1.15, x:0}, margin:{l:55, r:20, t:65, b:45}
  }, CFG);

  const flatD = st.D.flat().map(Math.abs);
  const vm = Math.max(...flatD, 0.01);
  Plotly.react("plot-cmtf-d", [{
    type:"heatmap", z:st.D, x:["因子 1","因子 2","因子 3"], y:DATA.cmtf.genres,
    colorscale:"RdBu", reversescale:true, zmin:-vm, zmax:vm, colorbar:{title:"重み"}
  }], {
    font: FONT, title:"学習されたジャンル因子行列 D（上位10ジャンル）",
    yaxis:{autorange:"reversed"}, margin:{l:95, r:25, t:45, b:35}
  }, CFG);

  const tbody = document.querySelector("#cmtf-table tbody");
  tbody.innerHTML = st.recs.map((r, i) =>
    `<tr><td>${i+1}</td><td>${r.title}</td><td>${r.genres}</td><td><b>${r.cmtf.toFixed(3)}</b></td><td>${r.cp.toFixed(3)}</td></tr>`
  ).join("");
}
document.getElementById("cmtf-a").addEventListener("input", renderCMTF);

// Initial render
renderUnfold("0");
renderCP();
renderTucker();
renderCMTF();
</script>
</body>
</html>
"""


def main():
    payload = precompute_all()
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html_out = HTML_TEMPLATE.replace("__PRECOMPUTED_JSON__", json_str)
    out_path = pathlib.Path("tensor_precomputed.html")
    out_path.write_text(html_out, encoding="utf-8")
    print(f"Generated {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
