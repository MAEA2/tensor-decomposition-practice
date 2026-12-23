import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
async def setup_and_plotly():
    import pathlib
    import sys
    import marimo as mo
    import numpy as np

    if sys.platform == "emscripten":
        import micropip
        await micropip.install("plotly")

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    PLOTLY_FONT = dict(family="Noto Sans JP, Noto Sans, sans-serif", size=12, color="#1e293b")
    PLOTLY_PALETTE = [
        "#2563eb", "#dc2626", "#059669", "#d97706",
        "#7c3aed", "#0891b2", "#db2777", "#65a30d",
        "#475569", "#ea580c", "#0d9488", "#9333ea",
    ]
    return PLOTLY_FONT, PLOTLY_PALETTE, go, make_subplots, mo, np, pathlib, sys


@app.cell(hide_code=True)
def title_and_styles(mo):
    mo.vstack([
        mo.Html(
            """
            <style>
              @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;700&family=Noto+Serif+JP:wght@500;700&display=swap');
              .markdown, .markdown p, .markdown li, .markdown td, .markdown th {
                font-family: 'Noto Sans JP', 'Noto Sans', sans-serif !important;
              }
              .markdown h1, .markdown h2, .markdown h3 {
                font-family: 'Noto Serif JP', 'Noto Serif', serif !important;
              }
            </style>
            """
        ),
        mo.md(
            r"""
            # テンソル分解入門ノートブック

            このノートブックでは、**テンソル（Tensor）**・**テンソルの展開（Unfolding / Matricization）**・**テンソル分解（Tensor Decomposition）**の基礎定義を、数式・図解・インタラクティブな実験を通じて学びます。

            ---
            """
        ),
    ])


@app.cell(hide_code=True)
def ch1_tensor_definition(mo):
    mo.md(r"""
    ## 1. テンソルの定義

    ### 数学的定義
    **テンソル（Tensor）**とは、スカラー・ベクトル・行列を一般化した**多次元配列（multi-way array）**です（データ解析・機械学習の文脈、Kolda & Bader, 2009 の記法に従います）。

    - **0階テンソル（スカラー）**：$x \in \mathbb{R}$
    - **1階テンソル（ベクトル）**：$\mathbf{x} \in \mathbb{R}^{I_1}$
    - **2階テンソル（行列）**：$\mathbf{X} \in \mathbb{R}^{I_1 \times I_2}$
    - **$N$階テンソル（高階テンソル）**：$\mathcal{X} \in \mathbb{R}^{I_1 \times I_2 \times \dots \times I_N}$

    各添字 $(i_1, i_2, \dots, i_N)$ に対応する要素を $x_{i_1 i_2 \dots i_N}$ と書きます（$1 \le i_n \le I_n$）。

    ### 基本用語
    | 用語 | 英語 | 意味 |
    |---|---|---|
    | **階数（次数）** | Order / Ways | 添字（軸）の個数 $N$。3階テンソルなら $N=3$。 |
    | **モード** | Mode | 各軸のこと。第1軸を「モード1」、第2軸を「モード2」…と呼ぶ。 |
    | **ファイバー** | Fiber | **1つの添字だけを残し、他の添字をすべて固定**して得られる1次元ベクトル（行列の「行・列」の一般化）。<br>3階テンソルでは：モード1（列ファイバー $\mathbf{x}_{:jk}$）、モード2（行ファイバー $\mathbf{x}_{i:k}$）、モード3（チューブファイバー $\mathbf{x}_{ij:}$）。 |
    | **スライス** | Slice | **2つの添字を残し、残りの添字を固定**して得られる2次元行列（断面）。<br>3階テンソルでは：水平スライス $\mathbf{X}_{i::}$、側面スライス $\mathbf{X}_{:j:}$、正面スライス $\mathbf{X}_{::k}$。 |
    """)


@app.cell(hide_code=True)
def ch1_tensor_order_svg(mo):
    mo.Html(
        """
        <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:16px; margin:8px 0;">
          <div style="font-family:'Noto Serif JP', 'Noto Serif', serif; font-weight:700; font-size:15px; color:#1e293b; margin-bottom:8px;">
            図1-A：階数（Order）によるテンソルの広がり
          </div>
          <svg viewBox="0 0 820 210" width="100%" style="max-width:820px; display:block; margin:auto; font-family:'Noto Sans JP', 'Noto Sans', sans-serif;">
            <defs>
              <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
              </marker>
            </defs>

            <!-- 0th order: Scalar -->
            <g transform="translate(30, 20)">
              <rect x="40" y="65" width="32" height="32" rx="4" fill="#3b82f6" fill-opacity="0.2" stroke="#2563eb" stroke-width="2"/>
              <text x="56" y="86" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-style="italic" font-size="15" font-weight="bold" fill="#1d4ed8">x</text>
              <text x="56" y="148" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">0階テンソル</text>
              <text x="56" y="166" text-anchor="middle" font-size="12" fill="#475569">スカラー (ℝ)</text>
            </g>

            <line x1="130" y1="100" x2="165" y2="100" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr)"/>

            <!-- 1st order: Vector -->
            <g transform="translate(180, 20)">
              <rect x="45" y="25" width="30" height="28" fill="#10b981" fill-opacity="0.2" stroke="#059669" stroke-width="1.8"/>
              <rect x="45" y="53" width="30" height="28" fill="#10b981" fill-opacity="0.2" stroke="#059669" stroke-width="1.8"/>
              <rect x="45" y="81" width="30" height="28" fill="#10b981" fill-opacity="0.2" stroke="#059669" stroke-width="1.8"/>
              <text x="35" y="70" text-anchor="end" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#059669">I₁</text>
              <text x="60" y="148" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">1階テンソル</text>
              <text x="60" y="166" text-anchor="middle" font-size="12" fill="#475569">ベクトル (ℝᴵ¹)</text>
            </g>

            <line x1="295" y1="100" x2="330" y2="100" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr)"/>

            <!-- 2nd order: Matrix -->
            <g transform="translate(345, 20)">
              <g stroke="#d97706" stroke-width="1.5" fill="#f59e0b" fill-opacity="0.2">
                <rect x="20" y="30" width="26" height="24"/><rect x="46" y="30" width="26" height="24"/><rect x="72" y="30" width="26" height="24"/><rect x="98" y="30" width="26" height="24"/>
                <rect x="20" y="54" width="26" height="24"/><rect x="46" y="54" width="26" height="24"/><rect x="72" y="54" width="26" height="24"/><rect x="98" y="54" width="26" height="24"/>
                <rect x="20" y="78" width="26" height="24"/><rect x="46" y="78" width="26" height="24"/><rect x="72" y="78" width="26" height="24"/><rect x="98" y="78" width="26" height="24"/>
              </g>
              <text x="12" y="70" text-anchor="end" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#b45309">I₁</text>
              <text x="72" y="22" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#b45309">I₂</text>
              <text x="72" y="148" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">2階テンソル</text>
              <text x="72" y="166" text-anchor="middle" font-size="12" fill="#475569">行列 (ℝᴵ¹×ᴵ²)</text>
            </g>

            <line x1="510" y1="100" x2="545" y2="100" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr)"/>

            <!-- 3rd order: 3D Tensor -->
            <g transform="translate(565, 18)">
              <polygon points="25,40 60,18 164,18 129,40" fill="#a855f7" fill-opacity="0.18" stroke="#7e22ce" stroke-width="1.5"/>
              <polygon points="129,40 164,18 164,90 129,112" fill="#7e22ce" fill-opacity="0.28" stroke="#7e22ce" stroke-width="1.5"/>
              <rect x="25" y="40" width="104" height="72" fill="#c084fc" fill-opacity="0.25" stroke="#7e22ce" stroke-width="1.8"/>
              <line x1="51" y1="40" x2="51" y2="112" stroke="#7e22ce" stroke-width="1" stroke-opacity="0.6"/>
              <line x1="77" y1="40" x2="77" y2="112" stroke="#7e22ce" stroke-width="1" stroke-opacity="0.6"/>
              <line x1="103" y1="40" x2="103" y2="112" stroke="#7e22ce" stroke-width="1" stroke-opacity="0.6"/>
              <line x1="25" y1="64" x2="129" y2="64" stroke="#7e22ce" stroke-width="1" stroke-opacity="0.6"/>
              <line x1="25" y1="88" x2="129" y2="88" stroke="#7e22ce" stroke-width="1" stroke-opacity="0.6"/>
              <line x1="42.5" y1="29" x2="146.5" y2="29" stroke="#7e22ce" stroke-width="1" stroke-opacity="0.6"/>
              <line x1="146.5" y1="29" x2="146.5" y2="101" stroke="#7e22ce" stroke-width="1" stroke-opacity="0.6"/>
              <text x="15" y="80" text-anchor="end" font-size="11" fill="#6b21a8">Mode 1 (I₁)</text>
              <text x="77" y="128" text-anchor="middle" font-size="11" fill="#6b21a8">Mode 2 (I₂)</text>
              <text x="168" y="34" text-anchor="start" font-size="11" fill="#6b21a8">Mode 3 (I₃)</text>
              <text x="90" y="150" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">3階テンソル</text>
              <text x="90" y="168" text-anchor="middle" font-size="12" fill="#475569">3次元配列 (ℝᴵ¹×ᴵ²×ᴵ³)</text>
            </g>
          </svg>
        </div>
        """
    )


@app.cell(hide_code=True)
def ch1_slice_fiber_controls(mo):
    structure_view = mo.ui.dropdown(
        options={
            "正面スライス X[:, :, k] (Frontal slice)": "frontal_slice",
            "水平スライス X[i, :, :] (Horizontal slice)": "horizontal_slice",
            "側面スライス X[:, j, :] (Lateral slice)": "lateral_slice",
            "モード1 ファイバー X[:, j, k] (Column fiber)": "mode1_fiber",
            "モード2 ファイバー X[i, :, k] (Row fiber)": "mode2_fiber",
            "モード3 ファイバー X[i, j, :] (Tube fiber)": "mode3_fiber",
        },
        value="正面スライス X[:, :, k] (Frontal slice)",
        label="ハイライトする部分構造",
    )
    idx_i = mo.ui.slider(0, 2, value=0, label="i (Mode 1: 0〜2)")
    idx_j = mo.ui.slider(0, 3, value=1, label="j (Mode 2: 0〜3)")
    idx_k = mo.ui.slider(0, 1, value=0, label="k (Mode 3: 0〜1)")

    mo.vstack([structure_view, idx_i, idx_j, idx_k], gap=0.5)
    return idx_i, idx_j, idx_k, structure_view


@app.cell(hide_code=True)
def ch1_slice_fiber_3d_plotly(
    PLOTLY_FONT,
    go,
    idx_i,
    idx_j,
    idx_k,
    mo,
    np,
    structure_view,
):
    # 3階テンソル X (shape: 3 x 4 x 2)
    X_demo = np.array(
        [
            [[100 * (i + 1) + 10 * (j + 1) + (k + 1) for k in range(2)] for j in range(4)]
            for i in range(3)
        ]
    )


    def make_voxel_3d_fig(shape, highlight_mask=None, color_map_3d=None, title="", values_3d=None):
        """3階テンソル (I, J, K) をマウスで回転できる Plotly 3D ボクセル図として描画"""
        I, J, K = shape
        fig = go.Figure()
        gap = 0.06
        # 立方体の 12 三角形インデックス
        _ii = [0, 0, 4, 4, 0, 0, 2, 2, 0, 0, 1, 1]
        _jj = [1, 2, 5, 6, 1, 5, 3, 7, 3, 7, 2, 6]
        _kk = [2, 3, 6, 7, 5, 4, 7, 6, 7, 4, 6, 5]

        for i in range(I):
            for j in range(J):
                for k in range(K):
                    z0 = I - 1 - i
                    x0, y0 = j, k
                    xs = [x0+gap, x0+1-gap, x0+1-gap, x0+gap, x0+gap, x0+1-gap, x0+1-gap, x0+gap]
                    ys = [y0+gap, y0+gap, y0+1-gap, y0+1-gap, y0+gap, y0+gap, y0+1-gap, y0+1-gap]
                    zs = [z0+gap, z0+gap, z0+gap, z0+gap, z0+1-gap, z0+1-gap, z0+1-gap, z0+1-gap]

                    if color_map_3d is not None:
                        col, opa = color_map_3d[i, j, k]
                    elif highlight_mask is not None and highlight_mask[i, j, k]:
                        col, opa = "#ef4444", 0.90
                    else:
                        col, opa = "#cbd5e1", 0.16

                    val_txt = f"値: {values_3d[i, j, k]}" if values_3d is not None else ""
                    fig.add_trace(go.Mesh3d(
                        x=xs, y=ys, z=zs, i=_ii, j=_jj, k=_kk,
                        color=col, opacity=opa, flatshading=True,
                        hovertext=f"(i={i+1}, j={j+1}, k={k+1}) {val_txt}",
                        hoverinfo="text", showlegend=False,
                    ))

        fig.update_layout(
            template="plotly_white", font=PLOTLY_FONT,
            title=title,
            scene=dict(
                xaxis=dict(title="Mode 2 (j)", tickvals=np.arange(J) + 0.5, ticktext=[f"j={j+1}" for j in range(J)]),
                yaxis=dict(title="Mode 3 (k)", tickvals=np.arange(K) + 0.5, ticktext=[f"k={k+1}" for k in range(K)]),
                zaxis=dict(title="Mode 1 (i)", tickvals=np.arange(I) + 0.5, ticktext=[f"i={I-z}" for z in range(I)]),
                aspectmode="manual",
                aspectratio=dict(x=J / 2.2, y=K / 2.2, z=I / 2.2),
                camera=dict(eye=dict(x=1.55, y=-1.65, z=1.15)),
            ),
            height=390, margin=dict(l=10, r=10, t=45, b=10),
        )
        return fig


    _mask = np.zeros_like(X_demo, dtype=bool)
    _v = structure_view.value
    _i, _j, _k = idx_i.value, idx_j.value, idx_k.value

    if _v == "frontal_slice":
        _mask[:, :, _k] = True
        _extracted = X_demo[:, :, _k]
        _desc = f"正面スライス $\\mathbf{{X}}_{{::{_k+1}}}$（shape: {_extracted.shape}）"
    elif _v == "horizontal_slice":
        _mask[_i, :, :] = True
        _extracted = X_demo[_i, :, :]
        _desc = f"水平スライス $\\mathbf{{X}}_{{{_i+1}::}}$（shape: {_extracted.shape}）"
    elif _v == "lateral_slice":
        _mask[:, _j, :] = True
        _extracted = X_demo[:, _j, :]
        _desc = f"側面スライス $\\mathbf{{X}}_{{:{_j+1}:}}$（shape: {_extracted.shape}）"
    elif _v == "mode1_fiber":
        _mask[:, _j, _k] = True
        _extracted = X_demo[:, _j, _k]
        _desc = f"モード1 ファイバー $\\mathbf{{x}}_{{:{_j+1},{_k+1}}}$（shape: {_extracted.shape}）"
    elif _v == "mode2_fiber":
        _mask[_i, :, _k] = True
        _extracted = X_demo[_i, :, _k]
        _desc = f"モード2 ファイバー $\\mathbf{{x}}_{{{_i+1},:,{_k+1}}}$（shape: {_extracted.shape}）"
    else:
        _mask[_i, _j, :] = True
        _extracted = X_demo[_i, _j, :]
        _desc = f"モード3 ファイバー $\\mathbf{{x}}_{{{_i+1},{_j+1},:}}$（shape: {_extracted.shape}）"

    _fig_3d = make_voxel_3d_fig(
        X_demo.shape, highlight_mask=_mask, values_3d=X_demo,
        title="図1-B：3階テンソル X (3×4×2)（ドラッグで回転可能）",
    )

    _arr2d = _extracted[:, None] if _extracted.ndim == 1 else _extracted
    _fig_2d = go.Figure(go.Heatmap(
        z=np.ones_like(_arr2d),
        text=_arr2d.astype(str),
        texttemplate="%{text}",
        textfont=dict(size=15, color="#7f1d1d"),
        colorscale=[[0, "#fee2e2"], [1, "#fecaca"]],
        showscale=False, xgap=3, ygap=3,
        hovertemplate="値 (100·i+10·j+k): %{text}<extra></extra>",
    ))
    _fig_2d.update_yaxes(autorange="reversed", dtick=1)
    _fig_2d.update_xaxes(dtick=1)
    _fig_2d.update_layout(
        template="plotly_white", font=PLOTLY_FONT,
        title=f"抽出された配列 (shape = {_extracted.shape})",
        height=390, margin=dict(l=40, r=20, t=45, b=35),
    )

    mo.vstack([
        mo.md(f"**選択中：** {_desc}（各セルの3桁の数字は 1始まりの座標 `(i, j, k)` を表します）"),
        mo.hstack([mo.ui.plotly(_fig_3d), mo.ui.plotly(_fig_2d)], widths=[1.2, 1.0]),
    ])
    return X_demo, make_voxel_3d_fig


@app.cell(hide_code=True)
def ch2_unfolding_definition(mo):
    mo.md(r"""
    ---
    ## 2. テンソルの展開と $n$-mode 積の定義

        ### 2.1 モード-$n$ 展開（Matricization / Mode-$n$ Unfolding）

    ### 数学的定義
    $N$階テンソル $\mathcal{X} \in \mathbb{R}^{I_1 \times I_2 \times \dots \times I_N}$ の**モード-$n$ 展開（mode-$n$ unfolding / matricization）**とは、テンソルの要素を並べ替えて次のサイズの2次元行列に変換する操作であり、$\mathbf{X}_{(n)}$ と表記します：

    $$\mathbf{X}_{(n)} \in \mathbb{R}^{I_n \times \left(\prod_{m \neq n} I_m\right)}$$

    直感的には、**「モード-$n$ ファイバーをすべて列ベクトルとして横に並べた行列」**です。

    #### 要素の対応規則（Kolda & Bader, 2009 の標準規約）
    元のテンソルの要素 $(i_1, i_2, \dots, i_N)$（1始まり）は、$\mathbf{X}_{(n)}$ の**行 $i_n$、列 $j$** に写像されます：

    $$j = 1 + \sum_{\substack{k=1 \\ k \neq n}}^{N} (i_k - 1) J_k, \qquad \text{ここで } J_k = \prod_{\substack{m=1 \\ m \neq n}}^{k-1} I_m$$

    > **ポイント（なぜ展開が重要か？）**
    > - 展開は要素の並び替えだけなので**情報は一切失われず**、元のテンソルに完全に戻せます（folding）。
    > - 高階テンソルの積（モード積）や低ランク近似（HOSVD、ALSなど）を、よく知られた**行列の線形代数（行列積・SVD・最小二乗法）**に帰着させるための橋渡しになります。
    """)


@app.cell(hide_code=True)
def ch2_unfolding_controls(mo):
    unfold_mode_ui = mo.ui.radio(
        options={
            "Mode 1 展開  X_(1)  (3 × 8)": 0,
            "Mode 2 展開  X_(2)  (4 × 6)": 1,
            "Mode 3 展開  X_(3)  (2 × 12)": 2,
        },
        value="Mode 1 展開  X_(1)  (3 × 8)",
        label="展開するモードを選択",
    )
    unfold_mode_ui
    return (unfold_mode_ui,)


@app.cell(hide_code=True)
def ch2_unfolding_3d_plotly(
    PLOTLY_FONT,
    PLOTLY_PALETTE,
    X_demo,
    go,
    make_voxel_3d_fig,
    mo,
    np,
    unfold_mode_ui,
):
    def unfold(X: np.ndarray, mode: int) -> np.ndarray:
        """Kolda & Bader (2009) の規約に基づくモード-n展開（mode は 0始まり）"""
        return np.moveaxis(X, mode, 0).reshape(X.shape[mode], -1, order="F")


    _mode = unfold_mode_ui.value
    _X_unfolded = unfold(X_demo, _mode)
    _n_rows, _n_cols = _X_unfolded.shape

    _idx_tensor = np.arange(X_demo.size).reshape(X_demo.shape)
    _idx_unfolded = unfold(_idx_tensor, _mode)
    _col_of_flat = {}
    for _r in range(_n_rows):
        for _c in range(_n_cols):
            _col_of_flat[_idx_unfolded[_r, _c]] = _c

    _cmap_3d = np.empty(X_demo.shape, dtype=object)
    for _i in range(X_demo.shape[0]):
        for _j in range(X_demo.shape[1]):
            for _k in range(X_demo.shape[2]):
                _ci = _col_of_flat[_idx_tensor[_i, _j, _k]]
                _cmap_3d[_i, _j, _k] = (PLOTLY_PALETTE[_ci % len(PLOTLY_PALETTE)], 0.85)

    _fig_u3d = make_voxel_3d_fig(
        X_demo.shape, color_map_3d=_cmap_3d, values_3d=X_demo,
        title=f"元の3階テンソル X（同色＝モード{_mode+1}ファイバー）",
    )

    # 2D 展開行列を各列の色で塗った SVG ベクターヒートマップとして描画
    _z_cols = np.tile(np.arange(_n_cols), (_n_rows, 1))
    _cscale = []
    for _ci in range(_n_cols):
        _col = PLOTLY_PALETTE[_ci % len(PLOTLY_PALETTE)]
        _lo = _ci / max(_n_cols, 1)
        _hi = (_ci + 1) / max(_n_cols, 1)
        _cscale.append([_lo, _col])
        _cscale.append([_hi, _col])

    _fig_u2d = go.Figure(go.Heatmap(
        z=_z_cols,
        x=[f"col {c+1}" for c in range(_n_cols)],
        y=[f"row {r+1}" for r in range(_n_rows)],
        text=_X_unfolded.astype(str),
        texttemplate="%{text}",
        textfont=dict(size=12 if _n_cols <= 8 else 10, color="#ffffff"),
        colorscale=_cscale, zmin=0, zmax=_n_cols,
        showscale=False, xgap=3, ygap=3,
        hovertemplate="%{y}, %{x}<br>要素 (i,j,k): %{text}<extra></extra>",
    ))
    _fig_u2d.update_yaxes(autorange="reversed")
    _fig_u2d.update_layout(
        template="plotly_white", font=PLOTLY_FONT,
        title=f"図2：モード{_mode+1}展開 X_({_mode+1})  shape={_X_unfolded.shape}",
        height=390, margin=dict(l=55, r=20, t=45, b=45),
    )

    mo.hstack([mo.ui.plotly(_fig_u3d), mo.ui.plotly(_fig_u2d)], widths=[1.05, 1.25])
    return (unfold,)


@app.cell(hide_code=True)
def ch2_nmode_product_definition(mo):
    mo.md(r"""
    ### 2.2 $n$-mode 積（モード-$n$ 積：$\times_n$）の定義

    テンソル $\mathcal{X} \in \mathbb{R}^{I_1 \times \dots \times I_n \times \dots \times I_N}$ と行列 $\mathbf{U} \in \mathbb{R}^{J \times I_n}$ の **$n$-mode 積** $\mathcal{Y} = \mathcal{X} \times_n \mathbf{U}$ は、モード $n$ のサイズを $I_n$ から $J$ に変換するテンソル $\mathcal{Y} \in \mathbb{R}^{I_1 \times \dots \times I_{n-1} \times J \times I_{n+1} \times \dots \times I_N}$ であり、要素ごとに次で定義されます：

    $$(\mathcal{X} \times_n \mathbf{U})_{i_1 \dots i_{n-1} j i_{n+1} \dots i_N} = \sum_{i_n = 1}^{I_n} x_{i_1 \dots i_n \dots i_N} \, u_{j i_n}$$

    #### モード-$n$ 展開による等価な表現（最も直感的な見方）
    すべてのモード-$n$ ファイバーに対して左から行列 $\mathbf{U}$ を掛ける操作に等しく、**展開行列の積**としてそのまま書けます：

    $$\mathcal{Y} = \mathcal{X} \times_n \mathbf{U} \;\iff\; \mathbf{Y}_{(n)} = \mathbf{U} \mathbf{X}_{(n)}$$

    - 実装上も `fold(U @ unfold(X, mode), mode, new_shape)` の1行で計算できます（第3章の `mode_n_product` 関数）。

    #### よく使う基本性質
    1. **異なるモード同士は交換可能（順序によらない）**：$m \neq n$ のとき、

    $$(\mathcal{X} \times_m \mathbf{A}) \times_n \mathbf{B} = (\mathcal{X} \times_n \mathbf{B}) \times_m \mathbf{A}$$

    2. **同じモードへの連続適用は行列積にまとまる**：

    $$(\mathcal{X} \times_n \mathbf{A}) \times_n \mathbf{B} = \mathcal{X} \times_n (\mathbf{B} \mathbf{A})$$

    3. **ベクトルとの $n$-mode 積**：ベクトル $\mathbf{v} \in \mathbb{R}^{I_n}$ を掛ける場合（$\mathcal{X} \times_n \mathbf{v}^\top$、または $\mathcal{X} \bar{\times}_n \mathbf{v}$）はモード $n$ が縮約され、階数が 1 つ減ります（例：第6章の $\mathbf{M}_r = \mathcal{W} \times_3 \mathbf{w}_r$）。
    """)


@app.cell(hide_code=True)
def ch3_decomposition_definitions(mo):
    mo.vstack([
        mo.md(
            r"""
            ---
            ## 3. テンソル分解（Tensor Decomposition）の定義

            **テンソル分解**とは、高階テンソル $\mathcal{X} \in \mathbb{R}^{I_1 \times \dots \times I_N}$ を、**よりパラメータ数の少ない低ランクな成分（ベクトル・行列・小さなコアテンソル）の積や和として表現・近似すること**です。
            行列における特異値分解（SVD）$\mathbf{X} \approx \sum_{r=1}^R \sigma_r \mathbf{u}_r \mathbf{v}_r^\top$ を高階テンソルへ一般化したものですが、**高階テンソルでは一般化の仕方が一通りではなく**、代表的に次の2つのモデルがあります。

            ---

            ### (1) CP分解（CANDECOMP / PARAFAC 分解）
            テンソルを **$R$ 個のランク1テンソル（ベクトルの外積 $\circ$）の和** として分解します：

            $$\mathcal{X} \approx \sum_{r=1}^{R} \lambda_r \, \mathbf{a}_r^{(1)} \circ \mathbf{a}_r^{(2)} \circ \dots \circ \mathbf{a}_r^{(N)} \equiv \llbracket \boldsymbol{\lambda}; \mathbf{A}^{(1)}, \mathbf{A}^{(2)}, \dots, \mathbf{A}^{(N)} \rrbracket$$

            - 各因子行列は $\mathbf{A}^{(n)} = [\mathbf{a}_1^{(n)}, \dots, \mathbf{a}_R^{(n)}] \in \mathbb{R}^{I_n \times R}$。
            - 要素表示（3階の場合）：$x_{ijk} \approx \sum_{r=1}^R \lambda_r \, a_{ir} b_{jr} c_{kr}$。
            - **テンソルランク**：$\mathcal{X}$ を厳密に表現できる最小の $R$。

            モード-$n$ 展開による行列表現は次の通りです（$\odot$ は Khatri-Rao 積）：

            $$\mathbf{X}_{(n)} \approx \mathbf{A}^{(n)} \operatorname{diag}(\boldsymbol{\lambda}) \left(\mathbf{A}^{(N)} \odot \dots \odot \mathbf{A}^{(n+1)} \odot \mathbf{A}^{(n-1)} \odot \dots \odot \mathbf{A}^{(1)}\right)^\top$$

            ---

            ### (2) Tucker分解（タッカー分解）
            テンソルを、小さな**コアテンソル** $\mathcal{G} \in \mathbb{R}^{R_1 \times R_2 \times \dots \times R_N}$ と各モードの**因子行列** $\mathbf{A}^{(n)} \in \mathbb{R}^{I_n \times R_n}$ の**モード積（$\times_n$）**として分解します：

            $$\mathcal{X} \approx \mathcal{G} \times_1 \mathbf{A}^{(1)} \times_2 \mathbf{A}^{(2)} \times_3 \dots \times_N \mathbf{A}^{(N)} \equiv \llbracket \mathcal{G}; \mathbf{A}^{(1)}, \mathbf{A}^{(2)}, \dots, \mathbf{A}^{(N)} \rrbracket$$

            - 要素表示（3階の場合）：$x_{ijk} \approx \sum_{p=1}^{R_1} \sum_{q=1}^{R_2} \sum_{s=1}^{R_3} g_{pqs} \, a_{ip} b_{jq} c_{ks}$。
            - **多重線形ランク（multilinear rank）**：各モードの展開行列のランクの組 $(R_1, R_2, \dots, R_N)$。
            - **CP分解との関係**：コアテンソル $\mathcal{G}$ が「対角成分だけ非ゼロ（超対角テンソル）」である特殊な Tucker 分解が CP 分解です。

            モード-$n$ 展開による行列表現は次の通りです（$\otimes$ は Kronecker 積）：

            $$\mathbf{X}_{(n)} \approx \mathbf{A}^{(n)} \mathbf{G}_{(n)} \left(\mathbf{A}^{(N)} \otimes \dots \otimes \mathbf{A}^{(n+1)} \otimes \mathbf{A}^{(n-1)} \otimes \dots \otimes \mathbf{A}^{(1)}\right)^\top$$

            ---

            ### 補足：Khatri-Rao積（$\odot$）と Kronecker積（$\otimes$）の定義

            展開による行列表現で使われる2つの行列積を正確に定義しておきます。

            #### Kronecker積（クロネッカー積）$\mathbf{A} \otimes \mathbf{B}$
            $\mathbf{A} \in \mathbb{R}^{I \times K}$, $\mathbf{B} \in \mathbb{R}^{J \times L}$ に対して、$\mathbf{A}$ の各要素に $\mathbf{B}$ を掛けたブロック行列（サイズ $IJ \times KL$）：

            $$\mathbf{A} \otimes \mathbf{B} = \begin{bmatrix} a_{11}\mathbf{B} & \cdots & a_{1K}\mathbf{B} \\ \vdots & \ddots & \vdots \\ a_{I1}\mathbf{B} & \cdots & a_{IK}\mathbf{B} \end{bmatrix} \in \mathbb{R}^{(IJ) \times (KL)}$$

            #### Khatri-Rao積（カトリ・ラオ積）$\mathbf{A} \odot \mathbf{B}$
            **列数が等しい**2つの行列 $\mathbf{A} = [\mathbf{a}_1, \dots, \mathbf{a}_R] \in \mathbb{R}^{I \times R}$ と $\mathbf{B} = [\mathbf{b}_1, \dots, \mathbf{b}_R] \in \mathbb{R}^{J \times R}$ に対する**「列ごとの Kronecker積（column-wise Kronecker product）」**（サイズ $IJ \times R$）：

            $$\mathbf{A} \odot \mathbf{B} = \begin{bmatrix} \mathbf{a}_1 \otimes \mathbf{b}_1 & \mathbf{a}_2 \otimes \mathbf{b}_2 & \cdots & \mathbf{a}_R \otimes \mathbf{b}_R \end{bmatrix} \in \mathbb{R}^{(IJ) \times R}$$

            **具体例**（列数 $R=2$ のみ等しく、行数が異なる $\mathbf{A} \in \mathbb{R}^{2 \times 2}$ と $\mathbf{B} \in \mathbb{R}^{3 \times 2}$）：

            $$\mathbf{A} = \begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix}, \quad \mathbf{B} = \begin{bmatrix} b_{11} & b_{12} \\ b_{21} & b_{22} \\ b_{31} & b_{32} \end{bmatrix} \;\implies\; \mathbf{A} \odot \mathbf{B} = \begin{bmatrix} a_{11} b_{11} & a_{12} b_{12} \\ a_{11} b_{21} & a_{12} b_{22} \\ a_{11} b_{31} & a_{12} b_{32} \\ a_{21} b_{11} & a_{22} b_{12} \\ a_{21} b_{21} & a_{22} b_{22} \\ a_{21} b_{31} & a_{22} b_{32} \end{bmatrix} \in \mathbb{R}^{6 \times 2}$$

            **CP-ALS で大活躍する重要性質**（$*$ は要素ごとの Hadamard 積）：

            $$(\mathbf{A} \odot \mathbf{B})^\top (\mathbf{A} \odot \mathbf{B}) = (\mathbf{A}^\top \mathbf{A}) * (\mathbf{B}^\top \mathbf{B}) \in \mathbb{R}^{R \times R}$$

            巨大な $IJ \times R$ 行列同士を陽に掛けずとも、小さな $R \times R$ 行列の要素積だけで正規方程式を高速に解けます（3.1節の `cp_als` 内の `(C.T @ C) * (B.T @ B)` がまさにこの性質です）。

            ---

            ### 補足：テンソルのランクの定義（行列のランクとの違い）

            行列（2階テンソル）では「ランク1行列の最小和の個数」「行ランク」「列ランク」がすべて一致しますが、**3階以上のテンソルではこれらが分離し、主に2種類のランク**が定義されます。

            #### 1. テンソルランク（CPランク）$\operatorname{rank}(\mathcal{X})$
            テンソル $\mathcal{X}$ を**ランク1テンソル（ベクトルの外積 $\mathbf{a}^{(1)} \circ \dots \circ \mathbf{a}^{(N)}$）の和として厳密に表現できる最小の項数 $R$** を、$\mathcal{X}$ の**ランク（CPランク）**と呼びます：

            $$\operatorname{rank}(\mathcal{X}) = \min \left\{ R \in \mathbb{Z}_{\ge 0} \;\middle|\; \mathcal{X} = \sum_{r=1}^{R} \mathbf{a}_r^{(1)} \circ \mathbf{a}_r^{(2)} \circ \dots \circ \mathbf{a}_r^{(N)} \right\}$$

            #### 2. 多重線形ランク（Tuckerランク / $n$-ランク）
            各モード-$n$ 展開行列 $\mathbf{X}_{(n)}$ の行列ランクを並べた組 $(R_1, R_2, \dots, R_N)$ を**多重線形ランク**と呼びます：

            $$\operatorname{rank}_{\mathrm{ML}}(\mathcal{X}) = \left( \operatorname{rank}(\mathbf{X}_{(1)}), \, \operatorname{rank}(\mathbf{X}_{(2)}), \, \dots, \, \operatorname{rank}(\mathbf{X}_{(N)}) \right)$$

            #### 行列のランクとの決定的な違い（重要な性質）
            - **2種類のランクは一般に一致しない**：常に $\max_n R_n \le \operatorname{rank}(\mathcal{X})$ が成り立ちますが、等号は一般には成立せず、3階テンソルでは $\operatorname{rank}(\mathcal{X})$ が $\max(I_1, I_2, I_3)$ より大きくなることもあります（例：$2 \times 2 \times 2$ テンソルでもランク3になり得る）。
            - **計算の難しさ**：多重線形ランクは各展開行列の SVD で簡単に求まりますが、**CPランクの厳密計算は一般に NP 困難**です。
            - **最良低ランク近似の落とし穴**：行列では SVD の打ち切りが常に最良ランク-$R$ 近似を与えます（Eckart–Young の定理）が、3階以上の CP 近似では「最良のランク-$R$ 近似が存在しない（係数が発散し続ける退化現象）」が起こり得ます。一方、Tucker 分解（多重線形ランク近似）はコンパクト性により常に最良近似が存在します。
            """
        ),
        mo.accordion(
            {
                "詳細解説：なぜ最良ランク-R近似が存在しないことがあるのか？（境界ランクと退化現象）": mo.md(
                    r"""
                    #### 1. 幾何学的な理由（ランク $R$ 以下の集合が閉集合でない）
                    行列（2階）では「ランク $R$ 以下の行列の集合」は**閉集合**なので、任意の行列に対して必ず距離を最小にする最良ランク-$R$ 近似が存在します。
                    しかし 3階以上のテンソルでは「ランク $R$ 以下のテンソルの集合」は**閉集合ではなく**、ランク $R$ のテンソル列の極限が**ランク $R+1$ のテンソル**になり得ます（この極限テンソルの**境界ランク（border rank）**は $R$、真のランクは $R+1$）。

                    #### 2. 有名な具体例（De Silva & Lim, 2008）
                    各モードで線形独立なベクトル対 $(\mathbf{u}_1, \mathbf{u}_2)$, $(\mathbf{v}_1, \mathbf{v}_2)$, $(\mathbf{w}_1, \mathbf{w}_2)$ を用いて次の 3階テンソルを考えます：

                    $$\mathcal{X} = \mathbf{u}_1 \circ \mathbf{v}_1 \circ \mathbf{w}_2 + \mathbf{u}_1 \circ \mathbf{v}_2 \circ \mathbf{w}_1 + \mathbf{u}_2 \circ \mathbf{v}_1 \circ \mathbf{w}_1$$

                    この $\mathcal{X}$ の真の CP ランクは **3** であり、ランク 2 では厳密に表せません。
                    ところが、任意の小さな $\epsilon > 0$ に対して次の **ランク 2 テンソル** $\mathcal{X}(\epsilon)$ を作ることができます：

                    $$\mathcal{X}(\epsilon) = \frac{1}{\epsilon} (\mathbf{u}_1 + \epsilon \mathbf{u}_2) \circ (\mathbf{v}_1 + \epsilon \mathbf{v}_2) \circ (\mathbf{w}_1 + \epsilon \mathbf{w}_2) - \frac{1}{\epsilon} \mathbf{u}_1 \circ \mathbf{v}_1 \circ \mathbf{w}_1$$

                    これを展開すると $O(1/\epsilon)$ の巨大な項同士が打ち消し合い、

                    $$\mathcal{X}(\epsilon) = \mathcal{X} + O(\epsilon) \xrightarrow{\;\epsilon \to 0\;} \mathcal{X}$$

                    となります。$\epsilon \to 0$ とするほど近似誤差 $\|\mathcal{X} - \mathcal{X}(\epsilon)\|_F$ は **いくらでも 0 に近づく** にもかかわらず、極限 $\epsilon = 0$ では係数 $\pm 1/\epsilon$ が $\pm\infty$ に発散してしまい、**ランク 2 のままでは最小値に到達できません**。したがって $\mathcal{X}$ には最良ランク 2 近似が存在しません。

                    #### 3. 実務（CP-ALS など）での症状と対策
                    - **症状（退化 / swamp）**：最適化を進めるほど、2つ以上の成分がほぼ逆向き（互いに打ち消し合う方向）を向きながら重み $\lambda_r$ が際限なく大きくなり、収束が極端に遅くなります。
                    - **実務での対策**：因子行列に **非負制約（非負テンソル分解：NTF）**・**直交制約**・**L2正則化**（第5章の $\lambda$ など）を加えることで、打ち消し合いと係数の発散が禁止され、最良近似の存在が保証されます。
                    - **参考文献**：De Silva, V., & Lim, L.-H. (2008). *Tensor Rank and the Ill-Posedness of the Best Low-Rank Approximation Problem.* SIAM J. Matrix Anal. Appl., 30(3), 1084–1127. → [DOI: 10.1137/06066518X](https://doi.org/10.1137/06066518X) / [arXiv:math/0607647](https://arxiv.org/abs/math/0607647)
                    """
                )
            }
        ),
        mo.md(
            r"""
            ---

            ### CP分解・Tucker分解・NTF（非負CP）の比較
            | 観点 | CP分解 | Tucker分解 | NTF（非負CP分解） |
            |---|---|---|---|
            | **構造** | ランク1テンソルの和（超対角コア） | コアテンソル $\mathcal{G}$ × 因子行列群 | 非負ランク1テンソルの和（$\mathbf{A}^{(n)} \ge 0$） |
            | **ランクの指定** | 1つの整数 $R$ | モードごとの組 $(R_1, \dots, R_N)$ | 1つの整数 $R$ |
            | **パラメータ数（3階）** | $R(I_1 + I_2 + I_3)$ | $R_1 R_2 R_3 + I_1 R_1 + I_2 R_2 + I_3 R_3$ | $R(I_1 + I_2 + I_3)$ |
            | **一意性・安定性** | 緩い条件で本質的に一意（退化の恐れあり） | 回転の自由度あり（最良近似は常に存在） | 一意性が高く**退化が起きない**（最良近似が常に存在） |
            | **主な用途** | 潜在因子の抽出・解釈 | 圧縮・ノイズ除去・特徴抽出（高階PCA） | パーツベースの解釈（医療・トピック・音響・EEG） |
            """
        ),
    ])


@app.cell(hide_code=True)
def ch3_cp_tucker_diagram_svg(mo):
    mo.Html(
        """
        <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:16px; margin:8px 0;">
          <div style="font-family:'Noto Serif JP', 'Noto Serif', serif; font-weight:700; font-size:15px; color:#1e293b; margin-bottom:10px;">
            図3：CP分解 と Tucker分解 の視覚的イメージ（3階テンソルの場合）
          </div>
          <svg viewBox="0 0 860 390" width="100%" style="max-width:860px; display:block; margin:auto; font-family:'Noto Sans JP', 'Noto Sans', sans-serif;">

            <!-- ==================== CP Decomposition ==================== -->
            <text x="16" y="26" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="14" font-weight="700" fill="#1d4ed8">(1) CP分解：ランク1テンソル（3本のベクトルの外積）の和</text>

            <!-- Original Tensor X -->
            <g transform="translate(26, 52)">
              <polygon points="15,24 45,6 120,6 90,24" fill="#93c5fd" fill-opacity="0.45" stroke="#1d4ed8" stroke-width="1.6"/>
              <polygon points="90,24 120,6 120,76 90,94" fill="#60a5fa" fill-opacity="0.55" stroke="#1d4ed8" stroke-width="1.6"/>
              <rect x="15" y="24" width="75" height="70" fill="#bfdbfe" fill-opacity="0.7" stroke="#1d4ed8" stroke-width="1.8"/>
              <text x="52" y="64" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="18" font-weight="bold" fill="#1e3a8a">𝒳</text>
              <text x="6" y="62" text-anchor="end" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#334155">I₁</text>
              <text x="52" y="110" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#334155">I₂</text>
              <text x="124" y="20" text-anchor="start" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#334155">I₃</text>
            </g>

            <text x="172" y="108" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="22" font-weight="bold" fill="#334155">≈</text>

            <!-- Term 1 -->
            <g transform="translate(205, 45)">
              <text x="6" y="62" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="13.5" fill="#475569">λ₁</text>
              <rect x="28" y="34" width="12" height="68" fill="#fca5a5" stroke="#dc2626" stroke-width="1.5"/>
              <text x="34" y="116" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-weight="700" font-size="11.5" fill="#b91c1c">a₁</text>
              <rect x="46" y="22" width="64" height="12" fill="#86efac" stroke="#16a34a" stroke-width="1.5"/>
              <text x="78" y="16" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-weight="700" font-size="11.5" fill="#15803d">b₁</text>
              <polygon points="44,20 72,2 82,8 54,26" fill="#fde047" stroke="#ca8a04" stroke-width="1.5"/>
              <text x="86" y="12" font-family="'Noto Serif JP', 'Noto Serif', serif" font-weight="700" font-size="11.5" fill="#a16207">c₁</text>
            </g>

            <text x="332" y="108" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="22" font-weight="bold" fill="#334155">+</text>

            <!-- Term 2 -->
            <g transform="translate(362, 45)">
              <text x="6" y="62" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="13.5" fill="#475569">λ₂</text>
              <rect x="28" y="34" width="12" height="68" fill="#fca5a5" stroke="#dc2626" stroke-width="1.5"/>
              <text x="34" y="116" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-weight="700" font-size="11.5" fill="#b91c1c">a₂</text>
              <rect x="46" y="22" width="64" height="12" fill="#86efac" stroke="#16a34a" stroke-width="1.5"/>
              <text x="78" y="16" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-weight="700" font-size="11.5" fill="#15803d">b₂</text>
              <polygon points="44,20 72,2 82,8 54,26" fill="#fde047" stroke="#ca8a04" stroke-width="1.5"/>
              <text x="86" y="12" font-family="'Noto Serif JP', 'Noto Serif', serif" font-weight="700" font-size="11.5" fill="#a16207">c₂</text>
            </g>

            <text x="492" y="108" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="20" font-weight="bold" fill="#334155">+  ⋯  +</text>

            <!-- Term R -->
            <g transform="translate(570, 45)">
              <text x="6" y="62" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="13.5" fill="#475569">λᵣ</text>
              <rect x="28" y="34" width="12" height="68" fill="#fca5a5" stroke="#dc2626" stroke-width="1.5"/>
              <text x="34" y="116" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-weight="700" font-size="11.5" fill="#b91c1c">aᵣ</text>
              <rect x="46" y="22" width="64" height="12" fill="#86efac" stroke="#16a34a" stroke-width="1.5"/>
              <text x="78" y="16" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-weight="700" font-size="11.5" fill="#15803d">bᵣ</text>
              <polygon points="44,20 72,2 82,8 54,26" fill="#fde047" stroke="#ca8a04" stroke-width="1.5"/>
              <text x="86" y="12" font-family="'Noto Serif JP', 'Noto Serif', serif" font-weight="700" font-size="11.5" fill="#a16207">cᵣ</text>
            </g>

            <text x="710" y="96" font-size="12" fill="#475569">各成分は</text>
            <text x="710" y="114" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="12.5" fill="#334155">aᵣ ∘ bᵣ ∘ cᵣ</text>
            <text x="710" y="132" font-size="11" fill="#64748b">（ランク1テンソル）</text>

            <!-- Divider -->
            <line x1="16" y1="186" x2="844" y2="186" stroke="#e2e8f0" stroke-width="1.5" stroke-dasharray="6,4"/>

            <!-- ==================== Tucker Decomposition ==================== -->
            <text x="16" y="216" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="14" font-weight="700" fill="#7e22ce">(2) Tucker分解：小さなコアテンソル 𝒢 と 3つの因子行列（A, B, C）のモード積</text>

            <!-- Original Tensor X -->
            <g transform="translate(26, 244)">
              <polygon points="15,24 45,6 120,6 90,24" fill="#d8b4fe" fill-opacity="0.45" stroke="#7e22ce" stroke-width="1.6"/>
              <polygon points="90,24 120,6 120,76 90,94" fill="#c084fc" fill-opacity="0.55" stroke="#7e22ce" stroke-width="1.6"/>
              <rect x="15" y="24" width="75" height="70" fill="#e9d5ff" fill-opacity="0.7" stroke="#7e22ce" stroke-width="1.8"/>
              <text x="52" y="64" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="18" font-weight="bold" fill="#581c87">𝒳</text>
              <text x="6" y="62" text-anchor="end" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#334155">I₁</text>
              <text x="52" y="110" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#334155">I₂</text>
              <text x="124" y="20" text-anchor="start" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#334155">I₃</text>
            </g>

            <text x="172" y="300" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="22" font-weight="bold" fill="#334155">≈</text>

            <!-- Factor A -->
            <g transform="translate(230, 250)">
              <rect x="0" y="12" width="38" height="76" fill="#fca5a5" fill-opacity="0.75" stroke="#dc2626" stroke-width="1.6"/>
              <text x="19" y="55" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="15" font-weight="bold" fill="#991b1b">A</text>
              <text x="-6" y="54" text-anchor="end" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#b91c1c">I₁</text>
              <text x="19" y="102" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#b91c1c">R₁</text>
            </g>

            <!-- Core Tensor G -->
            <g transform="translate(290, 260)">
              <polygon points="10,16 32,2 82,2 60,16" fill="#fde68a" stroke="#b45309" stroke-width="1.6"/>
              <polygon points="60,16 82,2 82,48 60,62" fill="#fcd34d" stroke="#b45309" stroke-width="1.6"/>
              <rect x="10" y="16" width="50" height="46" fill="#fef3c7" stroke="#b45309" stroke-width="1.8"/>
              <text x="35" y="44" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="16" font-weight="bold" fill="#92400e">𝒢</text>
              <text x="35" y="76" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11" fill="#92400e">R₁×R₂×R₃</text>
            </g>

            <!-- Factor B -->
            <g transform="translate(392, 268)">
              <rect x="0" y="12" width="76" height="36" fill="#86efac" fill-opacity="0.75" stroke="#16a34a" stroke-width="1.6"/>
              <text x="38" y="35" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="15" font-weight="bold" fill="#166534">Bᵀ</text>
              <text x="38" y="62" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#15803d">I₂</text>
              <text x="82" y="34" text-anchor="start" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#15803d">R₂</text>
            </g>

            <!-- Factor C -->
            <g transform="translate(340, 224)">
              <polygon points="16,28 54,4 96,4 58,28" fill="#93c5fd" fill-opacity="0.75" stroke="#2563eb" stroke-width="1.6"/>
              <text x="56" y="20" text-anchor="middle" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="14" font-weight="bold" fill="#1e40af">C</text>
              <text x="102" y="14" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="11.5" fill="#1d4ed8">I₃ × R₃</text>
            </g>

            <!-- Explanation Box -->
            <g transform="translate(520, 238)">
              <rect x="0" y="0" width="320" height="122" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
              <text x="14" y="24" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="12.5" font-weight="700" fill="#0f172a">直感的な理解</text>
              <text x="14" y="46" font-size="11.5" fill="#334155">• A, B, C：各モードの「基底（主成分）」</text>
              <text x="14" y="66" font-size="11.5" fill="#334155">• 𝒢（コア）：基底同士の「相互作用の強さ」</text>
              <text x="14" y="88" font-size="11.5" fill="#334155">• 𝒢 が対角成分のみ（R₁=R₂=R₃=R）の</text>
              <text x="22" y="106" font-size="11.5" fill="#334155">特殊なケースが CP分解 に一致！</text>
            </g>
          </svg>
        </div>
        """
    )


@app.cell(hide_code=True)
def ch3_compression_controls(mo):
    dim_slider = mo.ui.slider(10, 100, step=10, value=50, label="各モードのサイズ I = J = K")
    rank_slider = mo.ui.slider(1, 20, step=1, value=5, label="分解ランク R (Tuckerは R₁=R₂=R₃=R)")
    mo.vstack([dim_slider, rank_slider], gap=0.5)
    return dim_slider, rank_slider


@app.cell(hide_code=True)
def ch3_compression_plotly(PLOTLY_FONT, dim_slider, go, mo, rank_slider):
    _I = dim_slider.value
    _R = rank_slider.value
    _n_orig = _I ** 3
    _n_cp = _R * (3 * _I)
    _n_tucker = (_R ** 3) + 3 * _I * _R

    _labels = ["元のテンソル (I³)", f"CP分解 (3IR, R={_R})", f"Tucker分解 (R³+3IR, R={_R})"]
    _vals = [_n_orig, _n_cp, _n_tucker]
    _texts = [f"{v:,} ({v/_n_orig*100:.2f}%)" for v in _vals]

    _fig_cmp = go.Figure(go.Bar(
        x=_labels, y=_vals, text=_texts, textposition="outside",
        marker_color=["#94a3b8", "#3b82f6", "#a855f7"], width=0.5,
        hovertemplate="%{x}<br>パラメータ数: %{y:,}<extra></extra>",
    ))
    _fig_cmp.update_yaxes(type="log", title_text="パラメータ数（対数スケール）")
    _fig_cmp.update_layout(
        template="plotly_white", font=PLOTLY_FONT,
        title=f"パラメータ数の比較（{_I}×{_I}×{_I} テンソル, ランク R={_R}）",
        height=330, margin=dict(l=60, r=25, t=50, b=45),
    )

    mo.vstack([
        mo.md("### 実験：テンソル分解によるパラメータ圧縮効果"),
        mo.ui.plotly(_fig_cmp),
    ])


@app.cell(hide_code=True)
def ch3_decomposition_algorithms(np, unfold):
    def fold(mat: np.ndarray, mode: int, shape: tuple[int, ...]) -> np.ndarray:
        """モード-n展開された行列を元のテンソル形状に戻す（Kolda & Bader, 2009規約）"""
        full_shape = (shape[mode],) + tuple(s for m, s in enumerate(shape) if m != mode)
        tensor_moved = mat.reshape(full_shape, order="F")
        return np.moveaxis(tensor_moved, 0, mode)


    def mode_n_product(X: np.ndarray, M: np.ndarray, mode: int) -> np.ndarray:
        """テンソル X と行列 M のモード-n積 X ×_n M"""
        new_shape = list(X.shape)
        new_shape[mode] = M.shape[0]
        return fold(M @ unfold(X, mode), mode, tuple(new_shape))


    def khatri_rao(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """列ごとの Kronecker 積（Khatri-Rao積 A ⊙ B）"""
        R = A.shape[1]
        return np.einsum("ir,jr->ijr", A, B).reshape(A.shape[0] * B.shape[0], R)


    def cp_als(X: np.ndarray, rank: int, max_iter: int = 80, tol: float = 1e-6, seed: int = 42):
        """3階テンソルに対する CP-ALS（交互最小二乗法）"""
        rng = np.random.default_rng(seed)
        I, J, K = X.shape
        A = rng.standard_normal((I, rank))
        B = rng.standard_normal((J, rank))
        C = rng.standard_normal((K, rank))
        weights = np.ones(rank)
        norm_X = np.linalg.norm(X) + 1e-12
        prev_err = np.inf
        eps = 1e-10 * np.eye(rank)

        X1, X2, X3 = unfold(X, 0), unfold(X, 1), unfold(X, 2)

        for _ in range(max_iter):
            # Update A
            V_a = (C.T @ C) * (B.T @ B) + eps
            A = X1 @ khatri_rao(C, B) @ np.linalg.inv(V_a)
            w = np.linalg.norm(A, axis=0)
            w = np.where(w < 1e-12, 1.0, w)
            A = A / w

            # Update B
            V_b = (C.T @ C) * (A.T @ A) + eps
            B = X2 @ khatri_rao(C, A) @ np.linalg.inv(V_b)
            w = np.linalg.norm(B, axis=0)
            w = np.where(w < 1e-12, 1.0, w)
            B = B / w

            # Update C
            V_c = (B.T @ B) * (A.T @ A) + eps
            C = X3 @ khatri_rao(B, A) @ np.linalg.inv(V_c)
            weights = np.linalg.norm(C, axis=0)
            safe_w = np.where(weights < 1e-12, 1.0, weights)
            C = C / safe_w

            X_hat = np.einsum("r,ir,jr,kr->ijk", weights, A, B, C)
            err = np.linalg.norm(X - X_hat) / norm_X
            if abs(prev_err - err) < tol:
                break
            prev_err = err

        # 重みの大きい順にソート
        order = np.argsort(-weights)
        weights = weights[order]
        A, B, C = A[:, order], B[:, order], C[:, order]
        X_hat = np.einsum("r,ir,jr,kr->ijk", weights, A, B, C)
        rel_err = np.linalg.norm(X - X_hat) / norm_X
        return weights, (A, B, C), X_hat, rel_err


    def tucker_hooi(X: np.ndarray, ranks: tuple[int, int, int], max_iter: int = 20, tol: float = 1e-6):
        """3階テンソルに対する Tucker分解（HOSVD初期化 + HOOI反復）"""
        factors = []
        for mode, r in enumerate(ranks):
            U, _, _ = np.linalg.svd(unfold(X, mode), full_matrices=False)
            factors.append(U[:, :r])

        norm_X = np.linalg.norm(X) + 1e-12
        prev_err = np.inf

        for _ in range(max_iter):
            for mode in range(3):
                Y = X
                for m in range(3):
                    if m != mode:
                        Y = mode_n_product(Y, factors[m].T, m)
                U, _, _ = np.linalg.svd(unfold(Y, mode), full_matrices=False)
                factors[mode] = U[:, : ranks[mode]]

            G = mode_n_product(
                mode_n_product(mode_n_product(X, factors[0].T, 0), factors[1].T, 1),
                factors[2].T,
                2,
            )
            X_hat = mode_n_product(
                mode_n_product(mode_n_product(G, factors[0], 0), factors[1], 1),
                factors[2],
                2,
            )
            err = np.linalg.norm(X - X_hat) / norm_X
            if abs(prev_err - err) < tol:
                break
            prev_err = err

        return G, tuple(factors), X_hat, err


    def ntf_mu(X: np.ndarray, rank: int, max_iter: int = 160, tol: float = 1e-6, seed: int = 42):
        """3階非負テンソルに対する非負CP分解（乗法更新則: Multiplicative Updates）"""
        rng = np.random.default_rng(seed)
        X_pos = np.maximum(X, 0.0)
        I, J, K = X_pos.shape
        scale = (np.mean(X_pos) / max(rank, 1)) ** (1.0 / 3.0) + 1e-3
        A = scale * (0.2 + rng.random((I, rank)))
        B = scale * (0.2 + rng.random((J, rank)))
        C = scale * (0.2 + rng.random((K, rank)))
        eps = 1e-10
        norm_X = np.linalg.norm(X_pos) + 1e-12
        prev_err = np.inf

        X1, X2, X3 = unfold(X_pos, 0), unfold(X_pos, 1), unfold(X_pos, 2)

        for it in range(max_iter):
            # Update A
            Z_a = khatri_rao(C, B)
            A *= (X1 @ Z_a) / (A @ ((C.T @ C) * (B.T @ B)) + eps)
            # Update B
            Z_b = khatri_rao(C, A)
            B *= (X2 @ Z_b) / (B @ ((C.T @ C) * (A.T @ A)) + eps)
            # Update C
            Z_c = khatri_rao(B, A)
            C *= (X3 @ Z_c) / (C @ ((B.T @ B) * (A.T @ A)) + eps)

            if (it + 1) % 10 == 0:
                X_hat = np.einsum("ir,jr,kr->ijk", A, B, C)
                err = np.linalg.norm(X_pos - X_hat) / norm_X
                if abs(prev_err - err) < tol:
                    break
                prev_err = err

        # 各列を正規化して重みを取り出し、大きい順にソート
        w_a = np.linalg.norm(A, axis=0) + eps
        w_b = np.linalg.norm(B, axis=0) + eps
        w_c = np.linalg.norm(C, axis=0) + eps
        weights = w_a * w_b * w_c
        A, B, C = A / w_a, B / w_b, C / w_c

        order = np.argsort(-weights)
        weights = weights[order]
        A, B, C = A[:, order], B[:, order], C[:, order]
        X_hat = np.einsum("r,ir,jr,kr->ijk", weights, A, B, C)
        rel_err = np.linalg.norm(X_pos - X_hat) / norm_X
        return weights, (A, B, C), X_hat, rel_err


    return cp_als, ntf_mu, tucker_hooi


@app.cell(hide_code=True)
def ch3_1_cp_intro(mo):
    mo.md(r"""
    ---
    ### 3.1 CP分解のインタラクティブ可視化（CP-ALS）

    ここでは、**真のランク $R_{\text{true}} = 3$** の明確な潜在パターン（ガウス型・サイン波・指数減衰などの3成分）を合成した 3階テンソル $\mathcal{X} \in \mathbb{R}^{12 \times 12 \times 8}$ に対して、**CP-ALS（交互最小二乗法）** を動かしてみます。

    スライダーを動かして次を観察してみてください：
    - **$R < 3$**：成分が足りず、再構成誤差が大きく残ります。
    - **$R = 3$**：真の3つの因子ベクトル（下段の $\mathbf{A}, \mathbf{B}, \mathbf{C}$）が綺麗に分離・復元されます。
    - **$R > 3$**：ノイズまでフィッティングし始め、余分な成分が現れます。
    """)


@app.cell(hide_code=True)
def ch3_1_cp_controls(mo):
    cp_rank_ui = mo.ui.slider(1, 6, step=1, value=3, label="CP ランク R")
    cp_noise_ui = mo.ui.slider(0.0, 0.40, step=0.05, value=0.05, label="ノイズ強度 σ")
    cp_slice_ui = mo.ui.slider(0, 7, step=1, value=0, label="表示スライス k (0〜7)")
    mo.vstack([cp_rank_ui, cp_noise_ui, cp_slice_ui], gap=0.5)
    return cp_noise_ui, cp_rank_ui, cp_slice_ui


@app.cell(hide_code=True)
def ch3_1_cp_plotly(
    PLOTLY_FONT,
    PLOTLY_PALETTE,
    cp_als,
    cp_noise_ui,
    cp_rank_ui,
    cp_slice_ui,
    go,
    make_subplots,
    mo,
    np,
):
    # 真のランク3テンソルを生成（12 x 12 x 8）
    _i_grid = np.linspace(0, 1, 12)
    _j_grid = np.linspace(0, 1, 12)
    _k_grid = np.linspace(0, 1, 8)

    _A_true = np.column_stack([
        np.exp(-((_i_grid - 0.25) / 0.16) ** 2),
        np.exp(-((_i_grid - 0.75) / 0.16) ** 2),
        0.5 + 0.5 * np.sin(2 * np.pi * _i_grid),
    ])
    _B_true = np.column_stack([
        np.exp(-((_j_grid - 0.30) / 0.18) ** 2),
        0.5 + 0.5 * np.cos(np.pi * _j_grid),
        np.exp(-((_j_grid - 0.72) / 0.15) ** 2),
    ])
    _C_true = np.column_stack([
        np.linspace(1.0, 0.2, 8),
        np.linspace(0.2, 1.0, 8),
        np.sin(np.pi * _k_grid) + 0.25,
    ])

    _X_clean = np.einsum("ir,jr,kr->ijk", _A_true, _B_true, _C_true)
    _rng_cp = np.random.default_rng(0)
    _X_obs = _X_clean + cp_noise_ui.value * _rng_cp.standard_normal(_X_clean.shape)

    _R_cp = cp_rank_ui.value
    _k_cp = cp_slice_ui.value
    _weights, (_A_hat, _B_hat, _C_hat), _X_cp_hat, _rel_err_cp = cp_als(_X_obs, rank=_R_cp)
    _n_params_cp = _R_cp * sum(_X_obs.shape)
    _comp_cp = _n_params_cp / _X_obs.size * 100

    _vmin = float(min(_X_obs[:, :, _k_cp].min(), _X_cp_hat[:, :, _k_cp].min()))
    _vmax = float(max(_X_obs[:, :, _k_cp].max(), _X_cp_hat[:, :, _k_cp].max()))
    _diff_cp = np.abs(_X_obs[:, :, _k_cp] - _X_cp_hat[:, :, _k_cp])

    _fig_cp_top = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            f"観測スライス X[:, :, {_k_cp}]",
            f"CP再構成 (R={_R_cp}, 誤差={_rel_err_cp:.4f})",
            f"残差 |X - X̂| (パラメータ={_n_params_cp}, {_comp_cp:.1f}%)",
        ),
        horizontal_spacing=0.07,
    )
    _fig_cp_top.add_trace(go.Heatmap(z=_X_obs[:, :, _k_cp], colorscale="Viridis", zmin=_vmin, zmax=_vmax, showscale=False), row=1, col=1)
    _fig_cp_top.add_trace(go.Heatmap(z=_X_cp_hat[:, :, _k_cp], colorscale="Viridis", zmin=_vmin, zmax=_vmax, colorbar=dict(x=0.64, len=0.85)), row=1, col=2)
    _fig_cp_top.add_trace(go.Heatmap(z=_diff_cp, colorscale="Magma", zmin=0, zmax=max(0.5, float(_diff_cp.max())), colorbar=dict(x=1.01, len=0.85)), row=1, col=3)
    _fig_cp_top.update_yaxes(autorange="reversed")
    _fig_cp_top.update_layout(template="plotly_white", font=PLOTLY_FONT, height=300, margin=dict(l=40, r=40, t=45, b=30))

    _fig_cp_bot = make_subplots(
        rows=1, cols=3,
        subplot_titles=("因子行列 A (Mode 1)", "因子行列 B (Mode 2)", "因子行列 C (Mode 3)"),
        horizontal_spacing=0.07,
    )
    for _r in range(_R_cp):
        _col = PLOTLY_PALETTE[_r % len(PLOTLY_PALETTE)]
        _lbl = f"r={_r+1} (λ={_weights[_r]:.2f})"
        for _m_idx, _mat in enumerate([_A_hat, _B_hat, _C_hat]):
            _vec = _mat[:, _r]
            if _vec[np.argmax(np.abs(_vec))] < 0:
                _vec = -_vec
            _fig_cp_bot.add_trace(go.Scatter(
                x=list(range(len(_vec))), y=_vec, mode="lines+markers",
                name=_lbl, legendgroup=_lbl, showlegend=(_m_idx == 0),
                line=dict(color=_col, width=2.2), marker=dict(size=5),
            ), row=1, col=_m_idx + 1)
    _fig_cp_bot.update_layout(
        template="plotly_white", font=PLOTLY_FONT, hovermode="x unified",
        height=320, margin=dict(l=45, r=20, t=90, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="center", x=0.5),
    )

    mo.vstack([mo.ui.plotly(_fig_cp_top), mo.ui.plotly(_fig_cp_bot)])


@app.cell(hide_code=True)
def ch3_2_tucker_intro(mo):
    mo.md(r"""
    ---
    ### 3.2 Tucker分解のインタラクティブ可視化（HOSVD / HOOI）

    ここでは、空間方向（Mode 1, 2）に少し複雑な2Dパターンを持ち、時間方向（Mode 3）に滑らかに変化する 3階テンソル $\mathcal{X} \in \mathbb{R}^{16 \times 16 \times 10}$ に対して、**Tucker分解（HOOI）** を適用します。

    モードごとのランク $(R_1, R_2, R_3)$ を個別に動かして次を観察してみてください：
    - **モード別の圧縮**：Mode 3（時間）は $R_3 = 2$ 程度で十分再現できる一方、Mode 1・2 は $R_1, R_2$ を増やすほど細部が鮮明になります。
    - **コアテンソル $\mathcal{G}$ のエネルギー集中**：大きな値が左上の低次成分に集中しています。
    - **特異値プロット（右下）**：各モード展開の特異値減衰と、現在のカットオフ位置 $(R_1, R_2, R_3)$ の関係が一目でわかります。
    """)


@app.cell(hide_code=True)
def ch3_2_tucker_controls(mo):
    tucker_r1_ui = mo.ui.slider(1, 8, step=1, value=3, label="Mode 1 ランク R₁")
    tucker_r2_ui = mo.ui.slider(1, 8, step=1, value=3, label="Mode 2 ランク R₂")
    tucker_r3_ui = mo.ui.slider(1, 6, step=1, value=2, label="Mode 3 ランク R₃")
    tucker_slice_ui = mo.ui.slider(0, 9, step=1, value=0, label="表示スライス k (0〜9)")
    mo.vstack([tucker_r1_ui, tucker_r2_ui, tucker_r3_ui, tucker_slice_ui], gap=0.5)
    return tucker_r1_ui, tucker_r2_ui, tucker_r3_ui, tucker_slice_ui


@app.cell(hide_code=True)
def ch3_2_tucker_plotly(
    PLOTLY_FONT,
    go,
    make_subplots,
    mo,
    np,
    tucker_hooi,
    tucker_r1_ui,
    tucker_r2_ui,
    tucker_r3_ui,
    tucker_slice_ui,
    unfold,
):
    # 空間的にやや複雑で、時間方向に滑らかに変化する 16 x 16 x 10 テンソルを生成
    _x_t = np.linspace(-1, 1, 16)
    _y_t = np.linspace(-1, 1, 16)
    _XX, _YY = np.meshgrid(_x_t, _y_t, indexing="ij")
    _t_grid = np.linspace(0, 2 * np.pi, 10, endpoint=False)

    _X_tucker = np.stack([
        np.cos(_t) * np.exp(-3.0 * ((_XX - 0.35) ** 2 + (_YY + 0.25) ** 2))
        + np.sin(_t) * np.exp(-3.5 * ((_XX + 0.35) ** 2 + (_YY - 0.30) ** 2))
        + 0.35 * np.sin(2.5 * _XX + _t) * np.cos(2.0 * _YY)
        for _t in _t_grid
    ], axis=2)

    _ranks_t = (tucker_r1_ui.value, tucker_r2_ui.value, tucker_r3_ui.value)
    _k_t = tucker_slice_ui.value
    _G_hat, _factors_t, _X_t_hat, _rel_err_t = tucker_hooi(_X_tucker, ranks=_ranks_t)
    _n_params_t = int(np.prod(_ranks_t)) + sum(s * r for s, r in zip(_X_tucker.shape, _ranks_t))
    _comp_t = _n_params_t / _X_tucker.size * 100

    _vmin_t = float(min(_X_tucker[:, :, _k_t].min(), _X_t_hat[:, :, _k_t].min()))
    _vmax_t = float(max(_X_tucker[:, :, _k_t].max(), _X_t_hat[:, :, _k_t].max()))
    _diff_t = np.abs(_X_tucker[:, :, _k_t] - _X_t_hat[:, :, _k_t])

    _fig_t_top = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            f"元のスライス X[:, :, {_k_t}]",
            f"Tucker再構成 {_ranks_t} (誤差={_rel_err_t:.4f})",
            f"残差 |X - X̂| (パラメータ={_n_params_t}, {_comp_t:.1f}%)",
        ),
        horizontal_spacing=0.07,
    )
    _fig_t_top.add_trace(go.Heatmap(z=_X_tucker[:, :, _k_t], colorscale="RdBu_r", zmin=_vmin_t, zmax=_vmax_t, showscale=False), row=1, col=1)
    _fig_t_top.add_trace(go.Heatmap(z=_X_t_hat[:, :, _k_t], colorscale="RdBu_r", zmin=_vmin_t, zmax=_vmax_t, colorbar=dict(x=0.64, len=0.85)), row=1, col=2)
    _fig_t_top.add_trace(go.Heatmap(z=_diff_t, colorscale="Magma", zmin=0, zmax=max(0.3, float(_diff_t.max())), colorbar=dict(x=1.01, len=0.85)), row=1, col=3)
    _fig_t_top.update_yaxes(autorange="reversed")
    _fig_t_top.update_layout(template="plotly_white", font=PLOTLY_FONT, height=300, margin=dict(l=40, r=40, t=45, b=30))

    _G1 = np.abs(unfold(_G_hat, 0))
    _fig_t_bot = make_subplots(
        rows=1, cols=2, column_widths=[0.55, 0.45],
        subplot_titles=(f"コアテンソル G のエネルギー分布 |G_(1)| ({_G1.shape})", "各モード展開の特異値減衰（正規化）"),
        horizontal_spacing=0.10,
    )
    _fig_t_bot.add_trace(go.Heatmap(z=_G1, colorscale="YlOrRd", colorbar=dict(x=0.51, len=0.85)), row=1, col=1)
    _fig_t_bot.update_yaxes(autorange="reversed", title_text="Mode 1 (r1)", row=1, col=1)
    _fig_t_bot.update_xaxes(title_text="Mode 2 × Mode 3 インデックス", row=1, col=1)

    for _m, _mc in enumerate(["#dc2626", "#16a34a", "#2563eb"]):
        _sv = np.linalg.svd(unfold(_X_tucker, _m), compute_uv=False)
        _sv_n = _sv / (_sv[0] + 1e-12)
        _fig_t_bot.add_trace(go.Scatter(
            x=list(range(1, len(_sv_n) + 1)), y=_sv_n, mode="lines+markers",
            name=f"Mode {_m+1} (R={_ranks_t[_m]})", line=dict(color=_mc, width=2.1), marker=dict(size=5),
        ), row=1, col=2)
        _fig_t_bot.add_vline(x=_ranks_t[_m] + 0.12 * (_m - 1), line_dash="dash", line_color=_mc, opacity=0.55, row=1, col=2)

    _fig_t_bot.update_yaxes(type="log", range=[-4, 0.3], title_text="特異値 σ / σ1", row=1, col=2)
    _fig_t_bot.update_xaxes(title_text="成分番号", row=1, col=2)
    _fig_t_bot.update_layout(
        template="plotly_white", font=PLOTLY_FONT,
        height=330, margin=dict(l=50, r=25, t=90, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="right", x=1.0),
    )

    mo.vstack([mo.ui.plotly(_fig_t_top), mo.ui.plotly(_fig_t_bot)])


@app.cell(hide_code=True)
def ch3_3_ntf_intro(mo):
    mo.md(r"""
    ---
    ### 3.3 非負テンソル分解（NTF：Nonnegative Tensor Factorization）

    観測データがカウント・濃度・強度・確率などの**非負値**（$\mathcal{X} \in \mathbb{R}_{\ge 0}^{I_1 \times \dots \times I_N}$）であるとき、すべての因子行列に**非負制約（$\mathbf{A}^{(n)} \ge 0$）**を課して分解するのが **非負テンソル分解（NTF）** です（代表的には非負 CP 分解）：

    $$\min_{\mathbf{A}^{(1)}, \dots, \mathbf{A}^{(N)} \ge 0} \left\| \mathcal{X} - \sum_{r=1}^{R} \mathbf{a}_r^{(1)} \circ \mathbf{a}_r^{(2)} \circ \dots \circ \mathbf{a}_r^{(N)} \right\|_F^2$$

    #### なぜ NTF が実務で広く使われるのか？
    - **パーツベースの直感的な解釈性**：負の値による「引き算・打ち消し合い」が禁止されるため、各成分が**純粋な構成パーツ（疾患クラスタ・トピック・音源・活動パターン）の足し算**としてそのまま解釈できます。
    - **退化現象が起きない**：上のアコーディオンで見た「$\pm 1/\epsilon$ の打ち消し合いによる発散」が非負制約によって不可能になるため、**最良の非負ランク-$R$ 近似が常に存在する**ことが保証されます（Lim & Comon, 2009）。
    - **シンプルな乗法更新則（Multiplicative Updates）**：正の初期値から始め、モード $n$ 以外の Khatri-Rao 積を $\mathbf{Z}^{(n)}$ として次式を反復するだけで、自動的に非負制約を保ちながら誤差を単調減少させられます：

    $$\mathbf{A}^{(n)} \leftarrow \mathbf{A}^{(n)} * \frac{\mathbf{X}_{(n)} \mathbf{Z}^{(n)}}{\mathbf{A}^{(n)} \left({\mathbf{Z}^{(n)}}^\top \mathbf{Z}^{(n)}\right) + \varepsilon}$$

    下のスライダーで、同じ非負テンソルに対する **通常の CP-ALS（符号自由）** と **NTF（非負制約あり）** の抽出因子の違いを比べてみてください。
    """)


@app.cell(hide_code=True)
def ch3_3_ntf_controls(mo):
    ntf_rank_ui = mo.ui.slider(1, 6, step=1, value=3, label="ランク R（CP / NTF 共通）")
    ntf_noise_ui = mo.ui.slider(0.0, 0.30, step=0.05, value=0.05, label="非負ノイズ強度 σ")
    mo.vstack([ntf_rank_ui, ntf_noise_ui], gap=0.5)
    return ntf_noise_ui, ntf_rank_ui


@app.cell(hide_code=True)
def ch3_3_ntf_plotly(
    PLOTLY_FONT,
    PLOTLY_PALETTE,
    cp_als,
    go,
    make_subplots,
    mo,
    np,
    ntf_mu,
    ntf_noise_ui,
    ntf_rank_ui,
):
    # 3つの非負パーツから構成される非負テンソル (12 x 12 x 8) を生成
    _i_n = np.linspace(0, 1, 12)
    _j_n = np.linspace(0, 1, 12)
    _k_n = np.linspace(0, 1, 8)

    _A_ntf_true = np.column_stack([
        np.exp(-((_i_n - 0.20) / 0.14) ** 2),
        np.exp(-((_i_n - 0.52) / 0.14) ** 2),
        np.exp(-((_i_n - 0.82) / 0.14) ** 2),
    ])
    _B_ntf_true = np.column_stack([
        np.exp(-((_j_n - 0.25) / 0.16) ** 2),
        np.exp(-((_j_n - 0.60) / 0.18) ** 2),
        np.exp(-((_j_n - 0.80) / 0.14) ** 2),
    ])
    _C_ntf_true = np.column_stack([
        np.array([1.0, 0.9, 0.5, 0.2, 0.1, 0.05, 0.0, 0.0]),
        np.array([0.0, 0.2, 0.6, 1.0, 0.9, 0.5, 0.2, 0.0]),
        np.array([0.0, 0.0, 0.05, 0.1, 0.3, 0.7, 0.95, 1.0]),
    ])

    _X_ntf_clean = np.einsum("ir,jr,kr->ijk", _A_ntf_true, _B_ntf_true, _C_ntf_true)
    _rng_ntf = np.random.default_rng(12)
    _X_ntf_obs = np.maximum(0.0, _X_ntf_clean + ntf_noise_ui.value * _rng_ntf.standard_normal(_X_ntf_clean.shape))

    _R_n = ntf_rank_ui.value
    _w_cp_n, (_A_cp_n, _B_cp_n, _C_cp_n), _, _err_cp_n = cp_als(_X_ntf_obs, rank=_R_n, seed=7)
    _w_ntf, (_A_ntf, _B_ntf, _C_ntf), _, _err_ntf = ntf_mu(_X_ntf_obs, rank=_R_n, seed=7)
    _neg_ratio_cp = float(np.mean(np.concatenate([_A_cp_n.ravel(), _B_cp_n.ravel(), _C_cp_n.ravel()]) < -1e-4) * 100)

    _fig_ntf = make_subplots(
        rows=2, cols=3,
        subplot_titles=(
            f"CP-ALS：因子 A（負要素 {_neg_ratio_cp:.1f}%）",
            f"CP-ALS：因子 B（誤差 {_err_cp_n:.4f}）",
            "CP-ALS：因子 C（時間軸）",
            "NTF：因子 A+（すべて ≥ 0）",
            f"NTF：因子 B+（誤差 {_err_ntf:.4f}）",
            "NTF：因子 C+（パーツの足し算）",
        ),
        horizontal_spacing=0.06, vertical_spacing=0.16,
    )
    for _r in range(_R_n):
        _col = PLOTLY_PALETTE[_r % len(PLOTLY_PALETTE)]
        _lbl = f"r={_r+1}"
        for _m_i, _mat in enumerate([_A_cp_n, _B_cp_n, _C_cp_n]):
            _fig_ntf.add_trace(go.Scatter(
                x=list(range(len(_mat))), y=_mat[:, _r], mode="lines+markers",
                name=_lbl, legendgroup=_lbl, showlegend=(_m_i == 0),
                line=dict(color=_col, width=2.0), marker=dict(size=5),
            ), row=1, col=_m_i + 1)
        for _m_i, _mat in enumerate([_A_ntf, _B_ntf, _C_ntf]):
            _fig_ntf.add_trace(go.Scatter(
                x=list(range(len(_mat))), y=_mat[:, _r], mode="lines+markers",
                name=_lbl, legendgroup=_lbl, showlegend=False,
                line=dict(color=_col, width=2.2), marker=dict(size=5),
            ), row=2, col=_m_i + 1)

    for _c in range(1, 4):
        _fig_ntf.add_hline(y=0, line_dash="dash", line_color="#dc2626", line_width=1.0, row=1, col=_c)
        _fig_ntf.add_hline(y=0, line_dash="dash", line_color="#16a34a", line_width=1.0, row=2, col=_c)

    _fig_ntf.update_layout(
        template="plotly_white", font=PLOTLY_FONT, hovermode="x unified",
        height=540, margin=dict(l=45, r=20, t=90, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5),
    )
    mo.ui.plotly(_fig_ntf)


@app.cell(hide_code=True)
def ch4_applications_table(mo):
    mo.md(r"""
    ---
    ## 4. 実務におけるテンソル分解の応用例

    実務のデータは「ユーザー × 商品 × 時間帯」「患者 × 診断 × 処方」「道路 × 曜日 × 時刻」のように、**本質的に3つ以上の軸（モード）を持つ多次元データ**が多く存在します。
    これらを無理に行列（2次元）へ潰すと、**軸同士の相互作用**や**構造的な制約**が失われますが、テンソルのまま分解することで以下のメリットが得られます：

    - **解釈しやすい潜在因子の抽出**（特に CP分解・非負制約付き分解）
    - **欠損値の補完・未来予測**（観測されていない組み合わせを低ランク構造から推定）
    - **大規模モデルの圧縮・高速化**（高階パラメータの低ランク近似）

    ### 代表的な実務応用と参考文献

    | 分野 | テンソルの設計例（モード構成） | 主な手法 | 実務での狙い | 代表的な参考文献 |
    |---|---|---|---|---|
    | **1. 推薦システム・行動解析** | ユーザー × アイテム × コンテキスト（時間・場所・端末） | Tucker / CP分解 | 状況に応じたパーソナライズ推薦（Context-Aware CF） | [Karatzoglou et al. (2010), RecSys](https://doi.org/10.1145/1864708.1864727) |
    | **2. 医療・電子カルテ (EHR)** | 患者 × 診断コード × 処方薬 | 非負スパースCP分解 | 人手なしで疾患の表現型（Phenotype）＝「典型的な併存症＋処方パターン」を自動発見 | [Ho et al. (2014), KDD (Marble)](https://doi.org/10.1145/2623330.2623658) |
    | **3. 交通・時空間データ** | 観測地点（道路リンク） × 日 × 時間帯 | ベイズCP分解 | センサー故障による欠損値の補完、周期性を活かした交通量予測・異常検知 | [Chen et al. (2019), Transp. Res. C](https://doi.org/10.1016/j.trc.2018.11.003) |
    | **4. 画像・映像の修復** | 高さ × 幅 × RGB（または時間フレーム） | テンソル補完（低ランク近似） | 欠損ピクセルのインペインティング、ノイズ除去 | [Liu et al. (2013), IEEE TPAMI](https://doi.org/10.1109/TPAMI.2012.39) |
    | **5. 深層学習モデルの圧縮** | 入力ch × 出力ch × カーネル高 × カーネル幅（4階） | CP / Tucker-2分解 + Fine-tuning | モバイル・エッジ端末向けの CNN 推論高速化・メモリ削減 | [Lebedev et al. (2015), ICLR](https://arxiv.org/abs/1412.6553) / [Kim et al. (2016), ICLR](https://arxiv.org/abs/1511.06530) |
    | **6. 生体信号・脳波 (EEG)** | 電極チャネル × 周波数 × 時間（× 被験者） | CP / Tucker / 非負テンソル分解 | 脳活動の空間・周波数・時間パターンを同時に分離・可視化 | [Cong et al. (2015), J. Neurosci. Methods](https://doi.org/10.1016/j.jneumeth.2015.03.018) |
        | **7. 知識グラフ補完・創薬** | 主語エンティティ × 目的語エンティティ × 関係タイプ | Tucker分解（TuckER） | 非対称関係や合成関係（薬×遺伝子×作用など）の未発見リンクを予測 | [Balazevic et al. (2019), EMNLP](https://doi.org/10.18653/v1/D19-1522) |

    ### 全体を俯瞰するための定番サーベイ論文
    - **Kolda, T. G., & Bader, B. W. (2009).** *Tensor Decompositions and Applications.* SIAM Review, 51(3), 455–500. → [DOI: 10.1137/07070111X](https://doi.org/10.1137/07070111X)
      （テンソル分解の記法・アルゴリズム・応用を体系化した最も有名な教科書的サーベイ）
    - **Sidiropoulos, N. D., De Lathauwer, L., Fu, X., Huang, K., Papalexakis, E. E., & Faloutsos, C. (2017).** *Tensor Decomposition for Signal Processing and Machine Learning.* IEEE Transactions on Signal Processing, 65(13), 3551–3582. → [DOI: 10.1109/TSP.2017.2690524](https://doi.org/10.1109/TSP.2017.2690524) / [arXiv:1607.01668](https://arxiv.org/abs/1607.01668)
      （信号処理・機械学習の観点から一意性・計算手法・最新応用までを網羅）
    """)


@app.cell(hide_code=True)
def ch4_applications_map_svg(mo):
    mo.Html(
        """
        <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:16px; margin:8px 0;">
          <div style="font-family:'Noto Serif JP', 'Noto Serif', serif; font-weight:700; font-size:15px; color:#1e293b; margin-bottom:10px;">
            図4：実務課題からテンソル設計・分解手法を選ぶマップ
          </div>
          <svg viewBox="0 0 860 315" width="100%" style="max-width:860px; display:block; margin:auto; font-family:'Noto Sans JP', 'Noto Sans', sans-serif;">

            <!-- Card 1: Recommendation -->
            <g transform="translate(10, 10)">
              <rect x="0" y="0" width="268" height="138" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.4"/>
              <text x="14" y="24" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="13" font-weight="700" fill="#1e40af">1. 推薦システム</text>
              <text x="14" y="45" font-size="11" fill="#334155">軸：ユーザー × アイテム × 状況</text>
              <text x="14" y="64" font-size="11" fill="#334155">手法：Tucker / CP分解（欠損あり）</text>
              <rect x="14" y="78" width="240" height="46" rx="5" fill="#ffffff" stroke="#bfdbfe"/>
              <text x="22" y="96" font-size="10.5" fill="#1e3a8a">「平日の朝」と「休日の夜」で変わる</text>
              <text x="22" y="113" font-size="10.5" fill="#1e3a8a">嗜好を3軸の相互作用として予測</text>
            </g>

            <!-- Card 2: Healthcare / EHR -->
            <g transform="translate(296, 10)">
              <rect x="0" y="0" width="268" height="138" rx="8" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.4"/>
              <text x="14" y="24" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="13" font-weight="700" fill="#065f46">2. 医療・電子カルテ (EHR)</text>
              <text x="14" y="45" font-size="11" fill="#334155">軸：患者 × 診断 × 処方薬</text>
              <text x="14" y="64" font-size="11" fill="#334155">手法：非負スパースCP分解</text>
              <rect x="14" y="78" width="240" height="46" rx="5" fill="#ffffff" stroke="#a7f3d0"/>
              <text x="22" y="96" font-size="10.5" fill="#064e3b">各ランク1成分が「1つの臨床的な疾患</text>
              <text x="22" y="113" font-size="10.5" fill="#064e3b">クラスタ（表現型）」として解釈可能</text>
            </g>

            <!-- Card 3: Spatiotemporal / Traffic -->
            <g transform="translate(582, 10)">
              <rect x="0" y="0" width="268" height="138" rx="8" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.4"/>
              <text x="14" y="24" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="13" font-weight="700" fill="#92400e">3. 交通・時空間データ</text>
              <text x="14" y="45" font-size="11" fill="#334155">軸：道路リンク × 日 × 時間帯</text>
              <text x="14" y="64" font-size="11" fill="#334155">手法：ベイズCP / テンソル補完</text>
              <rect x="14" y="78" width="240" height="46" rx="5" fill="#ffffff" stroke="#fde68a"/>
              <text x="22" y="96" font-size="10.5" fill="#78350f">「場所・日・時刻」の周期的構造を使い</text>
              <text x="22" y="113" font-size="10.5" fill="#78350f">欠損センサー値や渋滞を高精度に補完</text>
            </g>

            <!-- Card 4: Vision / Inpainting -->
            <g transform="translate(10, 166)">
              <rect x="0" y="0" width="268" height="138" rx="8" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.4"/>
              <text x="14" y="24" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="13" font-weight="700" fill="#991b1b">4. 画像・映像の補完と修復</text>
              <text x="14" y="45" font-size="11" fill="#334155">軸：高さ × 幅 × 色/フレーム</text>
              <text x="14" y="64" font-size="11" fill="#334155">手法：低ランクテンソル補完</text>
              <rect x="14" y="78" width="240" height="46" rx="5" fill="#ffffff" stroke="#fecaca"/>
              <text x="22" y="96" font-size="10.5" fill="#7f1d1d">空間・色チャネル間の相関を保ったまま</text>
              <text x="22" y="113" font-size="10.5" fill="#7f1d1d">欠損領域の復元やノイズ除去を実現</text>
            </g>

            <!-- Card 5: Deep Learning Compression -->
            <g transform="translate(296, 166)">
              <rect x="0" y="0" width="268" height="138" rx="8" fill="#faf5ff" stroke="#d8b4fe" stroke-width="1.4"/>
              <text x="14" y="24" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="13" font-weight="700" fill="#6b21a8">5. 深層学習モデルの圧縮</text>
              <text x="14" y="45" font-size="11" fill="#334155">軸：入力ch × 出力ch × 高 × 幅 (4階)</text>
              <text x="14" y="64" font-size="11" fill="#334155">手法：CP / Tucker-2 + 微調整</text>
              <rect x="14" y="78" width="240" height="46" rx="5" fill="#ffffff" stroke="#e9d5ff"/>
              <text x="22" y="96" font-size="10.5" fill="#581c87">重い畳み込み層を小さな連続層へ分解</text>
              <text x="22" y="113" font-size="10.5" fill="#581c87">精度低下を抑えつつ数倍の推論高速化</text>
            </g>

            <!-- Card 6: Signal Processing / EEG -->
            <g transform="translate(582, 166)">
              <rect x="0" y="0" width="268" height="138" rx="8" fill="#f0f9ff" stroke="#7dd3fc" stroke-width="1.4"/>
              <text x="14" y="24" font-family="'Noto Serif JP', 'Noto Serif', serif" font-size="13" font-weight="700" fill="#075985">6. 生体信号・脳波 (EEG)</text>
              <text x="14" y="45" font-size="11" fill="#334155">軸：電極 × 周波数 × 時間 (× 被験者)</text>
              <text x="14" y="64" font-size="11" fill="#334155">手法：CP / Tucker / NTF</text>
              <rect x="14" y="78" width="240" height="46" rx="5" fill="#ffffff" stroke="#bae6fd"/>
              <text x="22" y="96" font-size="10.5" fill="#0c4a6e">「どの部位で・どの帯域が・いつ活動</text>
              <text x="22" y="113" font-size="10.5" fill="#0c4a6e">したか」を回転の曖昧さなく分離</text>
            </g>
          </svg>
        </div>
        """
    )


@app.cell(hide_code=True)
def ch5_recsys_intro(mo):
    mo.md(r"""
    ---
    ## 5. 実践1：コンテキスト付き推薦システム（人工データ → 実データ）

    実務の推薦システムでは、すべての「ユーザー × アイテム × 時間帯」の組み合わせが観測されるわけではなく、**大部分が欠損（未視聴・未購入）**です。
    そこで、観測された要素の集合 $\Omega$ のみを使って誤差を最小化する**欠損値対応テンソル分解（テンソル補完）**を用います。ここでは次の2種類を比較します：

    1. **符号あり CP 補完（Masked CP-ALS）**：全体平均 $\mu$ からの正負の偏差を分解
    2. **非負 CP 補完（Masked NTF-MU）**：全因子に非負制約 $\mathbf{A}, \mathbf{B}, \mathbf{C} \ge 0$ を課し、正の評価値をパーツの足し算として直接分解

    $$\min_{\mathbf{A}, \mathbf{B}, \mathbf{C}} \sum_{(i, j, k) \in \Omega} \left( x_{ijk} - \hat{x}_{ijk}^{\text{raw}} \right)^2 + \lambda \left(\|\mathbf{A}\|_F^2 + \|\mathbf{B}\|_F^2 + \|\mathbf{C}\|_F^2\right)$$

    - 符号あり CP：$\hat{x}_{ijk}^{\text{raw}} = \mu + \sum_{r=1}^{R} a_{ir} b_{jr} c_{kr}$
    - 非負 NTF（$\mathbf{A}, \mathbf{B}, \mathbf{C} \ge 0$）：$\hat{x}_{ijk}^{\text{raw}} = \sum_{r=1}^{R} a_{ir} b_{jr} c_{kr}$

    ### 予測スコアの定義
    ユーザー $i$・アイテム $j$・時間帯 $k$ に対する**予測スコア $\hat{x}_{ijk}$** は、$\hat{x}_{ijk}^{\text{raw}}$ を評価値の定義域 $[r_{\min}, r_{\max}]$（5.1節は $[1.0, 5.0]$、5.2節の MovieLens は $[0.5, 5.0]$）にクリップした値です：

    $$\hat{x}_{ijk} = \operatorname{clip}\!\left(\hat{x}_{ijk}^{\text{raw}},\; r_{\min},\; r_{\max}\right)$$

    直感的には **「ユーザー $i$ が時間帯 $k$ にアイテム $j$ を評価するとしたら何点をつけそうか」** の推定値であり、未視聴アイテムの中から $\hat{x}_{ijk}$ が高い上位を推薦します。

    以下では、まず **①人工データ** で「2D行列分解 vs 3D CP vs 3D NTF」の違いを確認し、次に **②実データ（MovieLens）** で疎データにおける非負制約（NTF）の強さと推薦結果を確認します。
    """)


@app.cell(hide_code=True)
def ch5_recsys_algorithms(np):
    def cp_completion_als(
        shape: tuple[int, int, int],
        indices: tuple[np.ndarray, np.ndarray, np.ndarray],
        values: np.ndarray,
        rank: int,
        reg: float = 1.0,
        max_iter: int = 25,
        seed: int = 42,
    ):
        """欠損値あり3階テンソルに対する L2正則化付き CP-ALS（テンソル補完）"""
        rng = np.random.default_rng(seed)
        mu = float(np.mean(values))
        y = values - mu
        I, J, K = shape
        A = 0.2 * rng.standard_normal((I, rank))
        B = 0.2 * rng.standard_normal((J, rank))
        C = 0.2 * rng.standard_normal((K, rank))
        idx_i, idx_j, idx_k = indices
        eye = reg * np.eye(rank)

        by_i = [np.where(idx_i == i)[0] for i in range(I)]
        by_j = [np.where(idx_j == j)[0] for j in range(J)]
        by_k = [np.where(idx_k == k)[0] for k in range(K)]

        for _ in range(max_iter):
            for i, pos in enumerate(by_i):
                if len(pos) == 0:
                    continue
                M = B[idx_j[pos]] * C[idx_k[pos]]
                A[i] = np.linalg.solve(M.T @ M + eye, M.T @ y[pos])
            for j, pos in enumerate(by_j):
                if len(pos) == 0:
                    continue
                M = A[idx_i[pos]] * C[idx_k[pos]]
                B[j] = np.linalg.solve(M.T @ M + eye, M.T @ y[pos])
            for k, pos in enumerate(by_k):
                if len(pos) == 0:
                    continue
                M = A[idx_i[pos]] * B[idx_j[pos]]
                C[k] = np.linalg.solve(M.T @ M + eye, M.T @ y[pos])

        return mu, A, B, C


    def mf_completion_als(
        shape_2d: tuple[int, int],
        indices_2d: tuple[np.ndarray, np.ndarray],
        values: np.ndarray,
        rank: int,
        reg: float = 1.0,
        max_iter: int = 25,
        seed: int = 42,
    ):
        """比較用ベースライン：コンテキストを無視した 2D 行列分解（L2正則化付き ALS）"""
        rng = np.random.default_rng(seed)
        mu = float(np.mean(values))
        y = values - mu
        I, J = shape_2d
        U = 0.2 * rng.standard_normal((I, rank))
        V = 0.2 * rng.standard_normal((J, rank))
        idx_i, idx_j = indices_2d
        eye = reg * np.eye(rank)

        by_i = [np.where(idx_i == i)[0] for i in range(I)]
        by_j = [np.where(idx_j == j)[0] for j in range(J)]

        for _ in range(max_iter):
            for i, pos in enumerate(by_i):
                if len(pos) == 0:
                    continue
                M = V[idx_j[pos]]
                U[i] = np.linalg.solve(M.T @ M + eye, M.T @ y[pos])
            for j, pos in enumerate(by_j):
                if len(pos) == 0:
                    continue
                M = U[idx_i[pos]]
                V[j] = np.linalg.solve(M.T @ M + eye, M.T @ y[pos])

        return mu, U, V


    def ntf_completion_mu(
        shape: tuple[int, int, int],
        indices: tuple[np.ndarray, np.ndarray, np.ndarray],
        values: np.ndarray,
        rank: int,
        reg: float = 1.0,
        max_iter: int = 120,
        seed: int = 42,
    ):
        """欠損値あり非負3階テンソルに対する L2正則化付き NTF（Masked 乗法更新則）"""
        rng = np.random.default_rng(seed)
        I, J, K = shape
        vals = np.maximum(values, 0.0)
        scale = (float(np.mean(vals)) / max(rank, 1)) ** (1.0 / 3.0) + 1e-3
        A = scale * (0.2 + rng.random((I, rank)))
        B = scale * (0.2 + rng.random((J, rank)))
        C = scale * (0.2 + rng.random((K, rank)))
        ii, jj, kk = indices
        eps = 1e-10

        for _ in range(max_iter):
            bc = B[jj] * C[kk]
            pred = np.sum(A[ii] * bc, axis=1)
            num = np.zeros_like(A)
            den = np.zeros_like(A)
            np.add.at(num, ii, vals[:, None] * bc)
            np.add.at(den, ii, pred[:, None] * bc)
            A *= num / (den + reg * A + eps)

            ac = A[ii] * C[kk]
            pred = np.sum(B[jj] * ac, axis=1)
            num = np.zeros_like(B)
            den = np.zeros_like(B)
            np.add.at(num, jj, vals[:, None] * ac)
            np.add.at(den, jj, pred[:, None] * ac)
            B *= num / (den + reg * B + eps)

            ab = A[ii] * B[jj]
            pred = np.sum(C[kk] * ab, axis=1)
            num = np.zeros_like(C)
            den = np.zeros_like(C)
            np.add.at(num, kk, vals[:, None] * ab)
            np.add.at(den, kk, pred[:, None] * ab)
            C *= num / (den + reg * C + eps)

        # A, B の列ノルムを揃えて C にスケールを集約（解釈しやすくする）
        na = np.linalg.norm(A, axis=0) + eps
        nb = np.linalg.norm(B, axis=0) + eps
        A = A / na
        B = B / nb
        C = C * (na * nb)
        order = np.argsort(-np.linalg.norm(C, axis=0))
        return A[:, order], B[:, order], C[:, order]


    return cp_completion_als, mf_completion_als, ntf_completion_mu


@app.cell(hide_code=True)
def ch5_1_syn_recsys_intro(mo):
    mo.md(r"""
    ### 5.1 Step 1：人工データ（時間帯によって好みが変化する推薦）

    **24ユーザー × 24アイテム × 4時間帯（朝・昼・夕方・夜）** の人工評価テンソル（1〜5点）を生成します。
    3つの潜在嗜好パターンを埋め込んでいます：
    1. **朝に強い成分**：ビジネス層 × ニュース・学習コンテンツ
    2. **夜に強い成分**：エンタメ層 × 映画・音楽コンテンツ
    3. **昼・夕方に強い成分**：ファミリー層 × レシピ・ライフスタイルコンテンツ

    時間帯を無視する **2D行列分解** と、時間帯を第3軸として捉える **3Dテンソル分解（CP補完）** のテスト RMSE を比べてみてください。
    """)


@app.cell(hide_code=True)
def ch5_1_syn_recsys_controls(mo):
    syn_obs_ui = mo.ui.slider(0.20, 0.80, step=0.05, value=0.40, label="観測率（Train割合）")
    syn_rank_ui = mo.ui.slider(1, 6, step=1, value=3, label="ランク R")
    syn_reg_ui = mo.ui.slider(0.05, 2.0, step=0.05, value=0.20, label="正則化 λ")
    syn_ctx_ui = mo.ui.dropdown(
        options={"朝 (k=0)": 0, "昼 (k=1)": 1, "夕方 (k=2)": 2, "夜 (k=3)": 3},
        value="朝 (k=0)",
        label="表示する時間帯",
    )
    mo.vstack([syn_obs_ui, syn_rank_ui, syn_reg_ui, syn_ctx_ui], gap=0.5)
    return syn_ctx_ui, syn_obs_ui, syn_rank_ui, syn_reg_ui


@app.cell(hide_code=True)
def ch5_1_syn_recsys_plotly(
    PLOTLY_FONT,
    PLOTLY_PALETTE,
    cp_completion_als,
    go,
    make_subplots,
    mf_completion_als,
    mo,
    np,
    ntf_completion_mu,
    syn_ctx_ui,
    syn_obs_ui,
    syn_rank_ui,
    syn_reg_ui,
):
    _rng_s = np.random.default_rng(7)
    _I_s, _J_s, _K_s = 24, 24, 4
    _ctx_labels_s = ["朝", "昼", "夕方", "夜"]

    _A_s = np.zeros((_I_s, 3))
    _A_s[0:8, 0] = 1.2; _A_s[8:16, 0] = 0.2; _A_s[16:24, 0] = -0.3
    _A_s[0:8, 1] = -0.2; _A_s[8:16, 1] = 1.3; _A_s[16:24, 1] = 0.3
    _A_s[0:8, 2] = 0.1; _A_s[8:16, 2] = -0.2; _A_s[16:24, 2] = 1.2

    _B_s = np.zeros((_J_s, 3))
    _B_s[0:8, 0] = 1.2; _B_s[8:16, 0] = -0.3; _B_s[16:24, 0] = 0.1
    _B_s[0:8, 1] = -0.3; _B_s[8:16, 1] = 1.3; _B_s[16:24, 1] = 0.2
    _B_s[0:8, 2] = 0.1; _B_s[8:16, 2] = 0.1; _B_s[16:24, 2] = 1.2

    _C_s = np.array([
        [1.3, -0.6,  0.1],
        [0.2,  0.1,  1.1],
        [-0.2, 0.5,  1.0],
        [-0.6, 1.4, -0.2],
    ])

    _X_true_s = np.clip(3.0 + np.einsum("ir,jr,kr->ijk", _A_s, _B_s, _C_s), 1.0, 5.0)
    _X_noisy_s = np.clip(_X_true_s + 0.25 * _rng_s.standard_normal(_X_true_s.shape), 1.0, 5.0)

    _all_i, _all_j, _all_k = np.indices(_X_true_s.shape)
    _fi, _fj, _fk = _all_i.ravel(), _all_j.ravel(), _all_k.ravel()
    _fv = _X_noisy_s.ravel()
    _perm_s = _rng_s.permutation(len(_fv))
    _n_tr_s = int(syn_obs_ui.value * len(_fv))
    _tr_idx, _te_idx = _perm_s[:_n_tr_s], _perm_s[_n_tr_s:]

    _mu_cp_s, _A_hat_s, _B_hat_s, _C_hat_s = cp_completion_als(
        (_I_s, _J_s, _K_s), (_fi[_tr_idx], _fj[_tr_idx], _fk[_tr_idx]), _fv[_tr_idx],
        rank=syn_rank_ui.value, reg=syn_reg_ui.value,
    )
    _A_ntf_s, _B_ntf_s, _C_ntf_s = ntf_completion_mu(
        (_I_s, _J_s, _K_s), (_fi[_tr_idx], _fj[_tr_idx], _fk[_tr_idx]), _fv[_tr_idx],
        rank=syn_rank_ui.value, reg=syn_reg_ui.value,
    )
    _mu_mf_s, _U_hat_s, _V_hat_s = mf_completion_als(
        (_I_s, _J_s), (_fi[_tr_idx], _fj[_tr_idx]), _fv[_tr_idx],
        rank=syn_rank_ui.value, reg=syn_reg_ui.value,
    )

    _y_te_s = _fv[_te_idx]
    _pred_mean_s = np.full_like(_y_te_s, _mu_cp_s)
    _pred_mf_s = np.clip(_mu_mf_s + np.sum(_U_hat_s[_fi[_te_idx]] * _V_hat_s[_fj[_te_idx]], axis=1), 1.0, 5.0)
    _pred_cp_s = np.clip(_mu_cp_s + np.sum(_A_hat_s[_fi[_te_idx]] * _B_hat_s[_fj[_te_idx]] * _C_hat_s[_fk[_te_idx]], axis=1), 1.0, 5.0)
    _pred_ntf_s = np.clip(np.sum(_A_ntf_s[_fi[_te_idx]] * _B_ntf_s[_fj[_te_idx]] * _C_ntf_s[_fk[_te_idx]], axis=1), 1.0, 5.0)

    _rmse_mean_s = float(np.sqrt(np.mean((_y_te_s - _pred_mean_s) ** 2)))
    _rmse_mf_s = float(np.sqrt(np.mean((_y_te_s - _pred_mf_s) ** 2)))
    _rmse_cp_s = float(np.sqrt(np.mean((_y_te_s - _pred_cp_s) ** 2)))
    _rmse_ntf_s = float(np.sqrt(np.mean((_y_te_s - _pred_ntf_s) ** 2)))

    _k_sel = syn_ctx_ui.value
    _X_obs_mask_s = np.full((_I_s, _J_s, _K_s), np.nan)
    _X_obs_mask_s[_fi[_tr_idx], _fj[_tr_idx], _fk[_tr_idx]] = _fv[_tr_idx]
    _X_pred_ntf_full_s = np.clip(np.einsum("ir,jr,kr->ijk", _A_ntf_s, _B_ntf_s, _C_ntf_s), 1.0, 5.0)

    _fig_s_top = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            f"真の評価スコア（{_ctx_labels_s[_k_sel]}）",
            f"観測データ（観測率 {int(syn_obs_ui.value*100)}%, 空白=欠損）",
            f"3D NTF補完予測（R={syn_rank_ui.value}）",
        ),
        horizontal_spacing=0.06,
    )
    _fig_s_top.add_trace(go.Heatmap(z=_X_true_s[:, :, _k_sel], colorscale="YlGnBu", zmin=1, zmax=5, showscale=False), row=1, col=1)
    _fig_s_top.add_trace(go.Heatmap(z=_X_obs_mask_s[:, :, _k_sel], colorscale="YlGnBu", zmin=1, zmax=5, showscale=False), row=1, col=2)
    _fig_s_top.add_trace(go.Heatmap(z=_X_pred_ntf_full_s[:, :, _k_sel], colorscale="YlGnBu", zmin=1, zmax=5, colorbar=dict(title="評価")), row=1, col=3)
    _fig_s_top.update_yaxes(autorange="reversed")
    _fig_s_top.update_layout(template="plotly_white", font=PLOTLY_FONT, height=300, margin=dict(l=40, r=35, t=45, b=30))

    _fig_s_bot = make_subplots(
        rows=1, cols=2, column_widths=[0.42, 0.58],
        subplot_titles=("テスト誤差の比較（低いほど良い）", "学習された NTF 時間帯因子 C+（非負）"),
        horizontal_spacing=0.10,
    )
    _b_labels = ["全体平均", "2D行列", "3D CP", "3D NTF"]
    _b_vals = [_rmse_mean_s, _rmse_mf_s, _rmse_cp_s, _rmse_ntf_s]
    _fig_s_bot.add_trace(go.Bar(
        x=_b_labels, y=_b_vals, text=[f"{v:.3f}" for v in _b_vals], textposition="outside",
        marker_color=["#94a3b8", "#f59e0b", "#2563eb", "#10b981"], showlegend=False,
    ), row=1, col=1)
    for _r in range(syn_rank_ui.value):
        _fig_s_bot.add_trace(go.Bar(
            x=_ctx_labels_s, y=_C_ntf_s[:, _r], name=f"成分 r={_r+1}",
            marker_color=PLOTLY_PALETTE[_r % len(PLOTLY_PALETTE)],
        ), row=1, col=2)
    _fig_s_bot.update_yaxes(title_text="Test RMSE", range=[0, max(_b_vals) * 1.25], row=1, col=1)
    _fig_s_bot.update_yaxes(title_text="因子重み (≥ 0)", row=1, col=2)
    _fig_s_bot.update_layout(
        template="plotly_white", font=PLOTLY_FONT, barmode="group",
        height=330, margin=dict(l=50, r=25, t=90, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="right", x=1.0),
    )

    mo.vstack([mo.ui.plotly(_fig_s_top), mo.ui.plotly(_fig_s_bot)])


@app.cell(hide_code=True)
def ch5_2_movielens_intro(mo):
    mo.md(r"""
    ### 5.2 Step 2：実データ（MovieLens Latest-Small）でのコンテキスト付き推薦

    続いて、実際の映画評価ログデータセット **MovieLens Latest-Small**（約10万件の評価、`userId`, `movieId`, `rating`, `timestamp`）を使います。
    評価時刻 `timestamp` から **4つの時間帯（深夜 / 朝 / 昼 / 夜）** を抽出し、評価数の多い上位 **40ユーザー × 60映画 × 4時間帯** の3階テンソル（**欠損率 約80%**）を構築します。

    > **人工データとの違いに注目：**
    > 実データでは「時間帯による好みの差」は人工データほど極端ではなく、さらに観測が非常に疎（約80%欠損）なため、**ランク $R$ を上げすぎたり正則化 $\lambda$ が弱すぎるとすぐに過学習します**。スライダーで $R$ と $\lambda$ のトレードオフを体感してみてください。
    """)


@app.cell(hide_code=True)
def ch5_2_movielens_loader(mo, pathlib, sys):
    import urllib.request
    import pandas as pd

    _ml_dir = pathlib.Path("data/ml-latest-small")
    _ml_base = "https://raw.githubusercontent.com/smanihwr/ml-latest-small/master"

    if (_ml_dir / "ratings.csv").exists() and (_ml_dir / "movies.csv").exists():
        _ratings_raw = pd.read_csv(_ml_dir / "ratings.csv")
        _movies_raw = pd.read_csv(_ml_dir / "movies.csv")
    elif sys.platform == "emscripten":
        from pyodide.http import open_url
        _ratings_raw = pd.read_csv(open_url(f"{_ml_base}/ratings.csv"))
        _movies_raw = pd.read_csv(open_url(f"{_ml_base}/movies.csv"))
    else:
        _ml_dir.mkdir(parents=True, exist_ok=True)
        for _fname in ["ratings.csv", "movies.csv"]:
            urllib.request.urlretrieve(f"{_ml_base}/{_fname}", _ml_dir / _fname)
        _ratings_raw = pd.read_csv(_ml_dir / "ratings.csv")
        _movies_raw = pd.read_csv(_ml_dir / "movies.csv")

    _dt = pd.to_datetime(_ratings_raw["timestamp"], unit="s")
    _ratings_raw["period"] = pd.cut(_dt.dt.hour, bins=[-1, 5, 11, 17, 23], labels=[0, 1, 2, 3]).astype(int)

    _top_users = _ratings_raw["userId"].value_counts().head(40).index.tolist()
    _top_movies = _ratings_raw["movieId"].value_counts().head(60).index.tolist()

    _sub = _ratings_raw[_ratings_raw["userId"].isin(_top_users) & _ratings_raw["movieId"].isin(_top_movies)].copy()
    _sub["u"] = _sub["userId"].map({u: i for i, u in enumerate(_top_users)})
    _sub["m"] = _sub["movieId"].map({m: i for i, m in enumerate(_top_movies)})

    ml_agg = _sub.groupby(["u", "m", "period"], as_index=False)["rating"].mean()
    ml_movie_meta = _movies_raw.set_index("movieId").loc[_top_movies].reset_index()
    ml_top_users = _top_users

    mo.md(
        f"**MovieLens 読み込み完了：** 全 `{len(_ratings_raw):,}` 件から抽出した "
        f"`40 ユーザー × 60 映画 × 4 時間帯` の3階テンソル（観測セル `{len(ml_agg):,}` / 9,600、"
        f"密度 `{len(ml_agg)/9600*100:.1f}%`、欠損率 `{(1 - len(ml_agg)/9600)*100:.1f}%`）"
    )
    return ml_agg, ml_movie_meta, ml_top_users, open_url, pd


@app.cell(hide_code=True)
def ch5_2_movielens_controls(mo):
    ml_rank_ui = mo.ui.slider(1, 8, step=1, value=4, label="CP ランク R")
    ml_reg_ui = mo.ui.slider(0.2, 5.0, step=0.2, value=2.0, label="正則化 λ")
    ml_user_ui = mo.ui.slider(0, 39, step=1, value=0, label="推薦対象ユーザー index (0〜39)")
    ml_period_ui = mo.ui.dropdown(
        options={"深夜 (0-5時)": 0, "朝 (6-11時)": 1, "昼 (12-17時)": 2, "夜 (18-23時)": 3},
        value="夜 (18-23時)",
        label="推薦する時間帯",
    )
    mo.vstack([ml_rank_ui, ml_reg_ui, ml_user_ui, ml_period_ui], gap=0.5)
    return ml_period_ui, ml_rank_ui, ml_reg_ui, ml_user_ui


@app.cell(hide_code=True)
def ch5_2_movielens_plotly(
    PLOTLY_FONT,
    cp_completion_als,
    go,
    make_subplots,
    mf_completion_als,
    ml_agg,
    ml_movie_meta,
    ml_period_ui,
    ml_rank_ui,
    ml_reg_ui,
    ml_top_users,
    ml_user_ui,
    mo,
    np,
    ntf_completion_mu,
    pd,
):
    _rng_ml = np.random.default_rng(42)
    _perm_ml = _rng_ml.permutation(len(ml_agg))
    _n_tr_ml = int(0.8 * len(ml_agg))
    _tr_ml = ml_agg.iloc[_perm_ml[:_n_tr_ml]]
    _te_ml = ml_agg.iloc[_perm_ml[_n_tr_ml:]]

    _mu_cp_ml, _A_ml, _B_ml, _C_ml = cp_completion_als(
        (40, 60, 4), (_tr_ml["u"].values, _tr_ml["m"].values, _tr_ml["period"].values), _tr_ml["rating"].values,
        rank=ml_rank_ui.value, reg=ml_reg_ui.value,
    )
    _A_ntf_ml, _B_ntf_ml, _C_ntf_ml = ntf_completion_mu(
        (40, 60, 4), (_tr_ml["u"].values, _tr_ml["m"].values, _tr_ml["period"].values), _tr_ml["rating"].values,
        rank=ml_rank_ui.value, reg=ml_reg_ui.value,
    )
    _mu_mf_ml, _U_ml, _V_ml = mf_completion_als(
        (40, 60), (_tr_ml["u"].values, _tr_ml["m"].values), _tr_ml["rating"].values,
        rank=ml_rank_ui.value, reg=ml_reg_ui.value,
    )

    _y_te_ml = _te_ml["rating"].values
    _p_mean_ml = np.full_like(_y_te_ml, _mu_cp_ml)
    _p_mf_ml = np.clip(_mu_mf_ml + np.sum(_U_ml[_te_ml["u"].values] * _V_ml[_te_ml["m"].values], axis=1), 0.5, 5.0)
    _p_cp_ml = np.clip(_mu_cp_ml + np.sum(_A_ml[_te_ml["u"].values] * _B_ml[_te_ml["m"].values] * _C_ml[_te_ml["period"].values], axis=1), 0.5, 5.0)
    _p_ntf_ml = np.clip(np.sum(_A_ntf_ml[_te_ml["u"].values] * _B_ntf_ml[_te_ml["m"].values] * _C_ntf_ml[_te_ml["period"].values], axis=1), 0.5, 5.0)

    _rmse_mean_ml = float(np.sqrt(np.mean((_y_te_ml - _p_mean_ml) ** 2)))
    _rmse_mf_ml = float(np.sqrt(np.mean((_y_te_ml - _p_mf_ml) ** 2)))
    _rmse_cp_ml = float(np.sqrt(np.mean((_y_te_ml - _p_cp_ml) ** 2)))
    _rmse_ntf_ml = float(np.sqrt(np.mean((_y_te_ml - _p_ntf_ml) ** 2)))

    _period_names = ["深夜(0-5)", "朝(6-11)", "昼(12-17)", "夜(18-23)"]
    _ml_labels = ["全体平均", "2D行列分解", "3D CP(符号あり)", "3D NTF(非負)"]
    _ml_vals = [_rmse_mean_ml, _rmse_mf_ml, _rmse_cp_ml, _rmse_ntf_ml]

    _fig_ml = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"MovieLens テスト誤差比較 (R={ml_rank_ui.value}, λ={ml_reg_ui.value:.1f})",
            "学習された NTF 時間帯因子 C+ᵀ（非負・重み強さ）",
        ),
        horizontal_spacing=0.10,
    )
    _fig_ml.add_trace(go.Bar(
        x=_ml_labels, y=_ml_vals, text=[f"{v:.4f}" for v in _ml_vals], textposition="outside",
        marker_color=["#94a3b8", "#f59e0b", "#2563eb", "#10b981"], showlegend=False,
    ), row=1, col=1)
    _fig_ml.add_trace(go.Heatmap(
        z=_C_ntf_ml.T, x=_period_names, y=[f"成分 {r+1}" for r in range(ml_rank_ui.value)],
        colorscale="YlGn", colorbar=dict(title="重み"),
        hovertemplate="%{y} / %{x}<br>重み: %{z:.3f}<extra></extra>",
    ), row=1, col=2)
    _fig_ml.update_yaxes(title_text="Test RMSE（低いほど良い）", range=[0, max(_ml_vals) * 1.24], row=1, col=1)
    _fig_ml.update_yaxes(autorange="reversed", row=1, col=2)
    _fig_ml.update_layout(template="plotly_white", font=PLOTLY_FONT, height=340, margin=dict(l=55, r=30, t=50, b=45))

    _u_sel = ml_user_ui.value
    _p_sel = ml_period_ui.value
    _seen_m = set(ml_agg.loc[ml_agg["u"] == _u_sel, "m"].tolist())
    _scores_ntf = np.clip((_A_ntf_ml[_u_sel] * _C_ntf_ml[_p_sel]) @ _B_ntf_ml.T, 0.5, 5.0)
    _scores_cp = np.clip(_mu_cp_ml + (_A_ml[_u_sel] * _C_ml[_p_sel]) @ _B_ml.T, 0.5, 5.0)

    _recs = []
    for _m_idx in np.argsort(-_scores_ntf):
        if _m_idx in _seen_m:
            continue
        _row = ml_movie_meta.iloc[_m_idx]
        _recs.append({
            "順位": len(_recs) + 1,
            "映画タイトル": _row["title"],
            "ジャンル": _row["genres"],
            "NTF予測スコア": round(float(_scores_ntf[_m_idx]), 3),
            "CP予測スコア": round(float(_scores_cp[_m_idx]), 3),
        })
        if len(_recs) >= 5:
            break

    _liked = ml_agg[ml_agg["u"] == _u_sel].sort_values("rating", ascending=False).head(3)
    _liked_titles = [
        f"{ml_movie_meta.iloc[int(r['m'])]['title']} (★{r['rating']:.1f})"
        for _, r in _liked.iterrows()
    ]

    mo.vstack([
        mo.ui.plotly(_fig_ml),
        mo.md(
            f"#### ユーザー `userId={ml_top_users[_u_sel]}` × `{_period_names[_p_sel]}` の未視聴映画 Top-5 推薦（NTF 予測スコア順）\n"
            f"- **このユーザーの高評価済み映画（参考）：** " + " / ".join(_liked_titles)
        ),
        mo.ui.table(pd.DataFrame(_recs), selection=None),
    ])


@app.cell(hide_code=True)
def ch6_tucker_kg_intro(mo):
    mo.md(r"""
    ---
    ## 6. 実践2：知識グラフのリンク予測（Tucker分解 / TuckER）

    第5章では CP / NTF を使った推薦システムを扱いました。ここでは **Tucker 分解ならではの本領** が発揮される代表応用として、**知識グラフ補完（Knowledge Graph Completion / リンク予測）** を実装します。

    ### 知識グラフの3階テンソル表現と TuckER モデル
    知識グラフは `(主語 h, 関係 r, 目的語 t)` の3つ組の集合であり、エンティティ数 $E$・関係タイプ数 $K$ の **3階2値テンソル** $\mathcal{X} \in \{0, 1\}^{E \times E \times K}$ として表現できます。

    **TuckER**（Balazevic et al., EMNLP 2019）は、主語と目的語で**共通のエンティティ埋め込み行列** $\mathbf{E} \in \mathbb{R}^{E \times d_e}$ を共有しつつ、関係埋め込み行列 $\mathbf{R} \in \mathbb{R}^{K \times d_r}$ と **コアテンソル** $\mathcal{W} \in \mathbb{R}^{d_e \times d_e \times d_r}$ のモード積でリンクの存在スコアを定義します：

    $$\phi(h, r, t) = \mathcal{W} \times_1 \mathbf{e}_h \times_2 \mathbf{e}_t \times_3 \mathbf{w}_r = \mathbf{e}_h^\top \mathbf{M}_r \mathbf{e}_t, \qquad \mathbf{M}_r = \mathcal{W} \times_3 \mathbf{w}_r \in \mathbb{R}^{d_e \times d_e}$$

    リンクの存在確率はシグモイド関数 $\sigma(\phi(h, r, t))$ で表します。

    ### なぜ CP ではなく Tucker 分解なのか？
    - **対称な CP 分解（DistMult など）** は $\phi(h, r, t) = \sum_d e_{hd} e_{td} w_{rd}$ となり、$h$ と $t$ を入れ替えてもスコアが常に同じ（$\phi(h, r, t) = \phi(t, r, h)$）になってしまいます。そのため **「親である」「子である」「祖父母である」といった非対称関係の向きを原理的に区別できません**。
    - 一方、**Tucker 分解（TuckER）** は、コアテンソル $\mathcal{W}$ から関係ごとに生成される実効相互作用行列 $\mathbf{M}_r \in \mathbb{R}^{d_e \times d_e}$ が**非対称になれる**ため、対称関係・非対称関係・逆関係・合成関係（親の親＝祖父母）をすべて統一的に表現できます。

    > **参考文献：** Balazevic, I., Allen, C., & Hospedales, T. M. (2019). *TuckER: Tensor Factorization for Knowledge Graph Completion.* EMNLP-IJCNLP 2019. → [DOI: 10.18653/v1/D19-1522](https://doi.org/10.18653/v1/D19-1522) / [arXiv:1901.09590](https://arxiv.org/abs/1901.09590)

    ---

    ### 実験データの前提（3世代・3家族の家系図知識グラフ）
    対称性・非対称性・逆関係・合成関係の違いを直感的に検証するため、以下の人工知識グラフ（サイズ $24 \times 24 \times 4 = 2{,}304$ 要素の疎な 2値テンソル）を構築します：

    - **エンティティ（24人）：** 独立した 3 家族（`A家`, `B家`, `C家`）× 各 8 人
      - 第1世代：`祖父`, `祖母`
      - 第2世代：`父`, `叔父`（祖父母の子）、`母`（父の配偶者）
      - 第3世代：`子1`, `子2`（父と母の子）、`いとこ`（叔父の子）
    - **関係タイプ（4種類）：**
      1. **親である（非対称関係）**：$h$ が $t$ の親である（逆向きは偽）
      2. **子である（逆関係）**：`親である` の逆向き（$(h, \text{親}, t) \iff (t, \text{子}, h)$）
      3. **兄弟姉妹（対称関係）**：同じ親を持つ異なる2人（$(h, \text{兄弟姉妹}, t) \iff (t, \text{兄弟姉妹}, h)$）
      4. **祖父母である（合成関係）**：`親である` を2回たどる関係（$\text{親} \circ \text{親}$）
    - **評価タスク（リンク予測）：** 真のリンク（全84件）のうち一部（スライダー指定、初期値 20%）を**意図的に $0$ に隠して**学習し、次を **対称 CP（DistMult）** と比較します：
      - **Test ROC-AUC：** 隠していた真のリンクを未接続ペアより高い確率で予測できるか
      - **非対称関係の向き識別率：** 非対称関係（親・子・祖父母）で正しい向き $(h, t)$ の確率が逆向き $(t, h)$ を上回る割合
    """)


@app.cell(hide_code=True)
def ch6_tucker_kg_algorithms(np):
    def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
        """純 NumPy による ROC-AUC 計算（WASM でも追加パッケージ不要で高速）"""
        y_true = np.asarray(y_true, dtype=float)
        y_score = np.asarray(y_score, dtype=float)
        n_pos = int(np.sum(y_true == 1))
        n_neg = int(np.sum(y_true == 0))
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        order = np.argsort(y_score)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(y_score) + 1)
        # 同順位は平均ランクを割り当て
        sorted_s = y_score[order]
        i = 0
        while i < len(sorted_s):
            j = i + 1
            while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
                j += 1
            if j - i > 1:
                ranks[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
        sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
        return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


    def sigmoid_np(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


    def fit_tucker_kg(X_tr: np.ndarray, de: int = 6, dr: int = 4, lr: float = 0.06, reg: float = 3e-3, steps: int = 360, seed: int = 0):
        """知識グラフ向け TuckER 分解（共有エンティティ埋め込み E + 関係埋め込み R + コアテンソル W）"""
        rng = np.random.default_rng(seed)
        E_sz, _, K_sz = X_tr.shape
        E = 0.25 * rng.standard_normal((E_sz, de))
        R = 0.25 * rng.standard_normal((K_sz, dr))
        W = 0.25 * rng.standard_normal((de, de, dr))
        params = [E, R, W]
        m_st = [np.zeros_like(p) for p in params]
        v_st = [np.zeros_like(p) for p in params]
        pos_w = np.where(X_tr > 0.5, 6.0, 1.0)

        for step in range(1, steps + 1):
            M = np.einsum("pqs,ks->pqk", W, R)
            probs = sigmoid_np(np.einsum("ip,jq,pqk->ijk", E, E, M))
            dL = pos_w * (probs - X_tr) / X_tr.size
            gE = np.einsum("ijk,jq,pqk->ip", dL, E, M) + np.einsum("ijk,ip,pqk->jq", dL, E, M) + reg * E
            gM = np.einsum("ijk,ip,jq->pqk", dL, E, E)
            gW = np.einsum("pqk,ks->pqs", gM, R) + reg * W
            gR = np.einsum("pqk,pqs->ks", gM, W) + reg * R
            for idx, (p, g) in enumerate(zip(params, [gE, gR, gW])):
                m_st[idx] = 0.9 * m_st[idx] + 0.1 * g
                v_st[idx] = 0.999 * v_st[idx] + 0.001 * (g * g)
                p -= lr * (m_st[idx] / (1.0 - 0.9 ** step)) / (np.sqrt(v_st[idx] / (1.0 - 0.999 ** step)) + 1e-8)

        M = np.einsum("pqs,ks->pqk", W, R)
        scores = sigmoid_np(np.einsum("ip,jq,pqk->ijk", E, E, M))
        return E, R, W, M, scores


    def fit_distmult_kg(X_tr: np.ndarray, de: int = 6, lr: float = 0.06, reg: float = 3e-3, steps: int = 360, seed: int = 0):
        """比較用ベースライン：対称 CP 分解（DistMult）"""
        rng = np.random.default_rng(seed)
        E_sz, _, K_sz = X_tr.shape
        E = 0.25 * rng.standard_normal((E_sz, de))
        R = 0.25 * rng.standard_normal((K_sz, de))
        params = [E, R]
        m_st = [np.zeros_like(p) for p in params]
        v_st = [np.zeros_like(p) for p in params]
        pos_w = np.where(X_tr > 0.5, 6.0, 1.0)

        for step in range(1, steps + 1):
            probs = sigmoid_np(np.einsum("ip,jp,kp->ijk", E, E, R))
            dL = pos_w * (probs - X_tr) / X_tr.size
            gE = np.einsum("ijk,jp,kp->ip", dL, E, R) + np.einsum("ijk,ip,kp->jp", dL, E, R) + reg * E
            gR = np.einsum("ijk,ip,jp->kp", dL, E, E) + reg * R
            for idx, (p, g) in enumerate(zip(params, [gE, gR])):
                m_st[idx] = 0.9 * m_st[idx] + 0.1 * g
                v_st[idx] = 0.999 * v_st[idx] + 0.001 * (g * g)
                p -= lr * (m_st[idx] / (1.0 - 0.9 ** step)) / (np.sqrt(v_st[idx] / (1.0 - 0.999 ** step)) + 1e-8)

        scores = sigmoid_np(np.einsum("ip,jp,kp->ijk", E, E, R))
        return E, R, scores

    return fit_distmult_kg, fit_tucker_kg, roc_auc_np


@app.cell(hide_code=True)
def ch6_tucker_kg_controls(mo):
    # 3家族 × 8人 = 24人の3世代家系図エンティティ名
    kg_entity_names = []
    for _fam in ["A家", "B家", "C家"]:
        kg_entity_names.extend([
            f"{_fam}-祖父", f"{_fam}-祖母",
            f"{_fam}-父", f"{_fam}-叔父", f"{_fam}-母",
            f"{_fam}-子1", f"{_fam}-子2", f"{_fam}-いとこ",
        ])

    kg_rel_names = ["親である（非対称）", "子である（逆関係）", "兄弟姉妹（対称）", "祖父母である（合成）"]

    kg_de_ui = mo.ui.slider(2, 8, step=1, value=6, label="エンティティ埋め込み次元 d_e")
    kg_dr_ui = mo.ui.slider(1, 4, step=1, value=4, label="関係埋め込み次元 d_r")
    kg_hide_ui = mo.ui.slider(0.10, 0.40, step=0.05, value=0.20, label="テスト用に隠す既知リンク割合")
    kg_query_h_ui = mo.ui.dropdown(
        options={name: idx for idx, name in enumerate(kg_entity_names)},
        value="A家-祖父",
        label="クエリ主語 h",
    )
    kg_query_r_ui = mo.ui.dropdown(
        options={name: idx for idx, name in enumerate(kg_rel_names)},
        value="祖父母である（合成）",
        label="クエリ関係 r",
    )
    mo.vstack([kg_de_ui, kg_dr_ui, kg_hide_ui, kg_query_h_ui, kg_query_r_ui], gap=0.5)
    return (
        kg_de_ui,
        kg_dr_ui,
        kg_entity_names,
        kg_hide_ui,
        kg_query_h_ui,
        kg_query_r_ui,
        kg_rel_names,
    )


@app.cell(hide_code=True)
def ch6_tucker_kg_plotly(
    PLOTLY_FONT,
    fit_distmult_kg,
    fit_tucker_kg,
    go,
    kg_de_ui,
    kg_dr_ui,
    kg_entity_names,
    kg_hide_ui,
    kg_query_h_ui,
    kg_query_r_ui,
    kg_rel_names,
    make_subplots,
    mo,
    np,
    pd,
    roc_auc_np,
):
    _E_n, _R_n = 24, 4
    _X_kg = np.zeros((_E_n, _E_n, _R_n), dtype=float)
    for _f in range(3):
        _o = _f * 8
        for _p, _c in [
            (_o + 0, _o + 2), (_o + 0, _o + 3), (_o + 1, _o + 2), (_o + 1, _o + 3),
            (_o + 2, _o + 5), (_o + 2, _o + 6), (_o + 4, _o + 5), (_o + 4, _o + 6),
            (_o + 3, _o + 7),
        ]:
            _X_kg[_p, _c, 0] = 1.0
            _X_kg[_c, _p, 1] = 1.0

    for _a in range(_E_n):
        for _b in range(_E_n):
            if _a != _b and np.any((_X_kg[:, _a, 0] == 1) & (_X_kg[:, _b, 0] == 1)):
                _X_kg[_a, _b, 2] = 1.0

    _X_kg[:, :, 3] = (_X_kg[:, :, 0] @ _X_kg[:, :, 0] > 0).astype(float)

    _pos_all = np.argwhere(_X_kg == 1.0)
    _rng_kg = np.random.default_rng(42)
    _perm_kg = _rng_kg.permutation(len(_pos_all))
    _n_hide_kg = max(1, int(kg_hide_ui.value * len(_pos_all)))
    _hidden_set = {tuple(x) for x in _pos_all[_perm_kg[:_n_hide_kg]]}

    _X_kg_tr = _X_kg.copy()
    for _h, _t, _r in _hidden_set:
        _X_kg_tr[_h, _t, _r] = 0.0

    _, _, _, _M_tk, _sc_tk = fit_tucker_kg(_X_kg_tr, de=kg_de_ui.value, dr=kg_dr_ui.value)
    _, _, _sc_dm = fit_distmult_kg(_X_kg_tr, de=kg_de_ui.value)

    _unobs_kg = (_X_kg_tr == 0.0)
    _auc_tk = roc_auc_np(_X_kg[_unobs_kg], _sc_tk[_unobs_kg])
    _auc_dm = roc_auc_np(_X_kg[_unobs_kg], _sc_dm[_unobs_kg])

    _asym_rels = [0, 1, 3]
    _asym_pos = np.argwhere(_X_kg[:, :, _asym_rels] == 1.0)
    _dir_tk = float(np.mean([_sc_tk[h, t, _asym_rels[ri]] > _sc_tk[t, h, _asym_rels[ri]] for h, t, ri in _asym_pos]))
    _dir_dm = float(np.mean([_sc_dm[h, t, _asym_rels[ri]] > _sc_dm[t, h, _asym_rels[ri]] for h, t, ri in _asym_pos]))

    _r_sel = kg_query_r_ui.value
    _Mr = _M_tk[:, :, _r_sel]
    _asym_index = float(np.linalg.norm(_Mr - _Mr.T) / (np.linalg.norm(_Mr) + 1e-12))
    _vmax_m = float(np.max(np.abs(_Mr))) + 1e-6

    _fig_kg = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"対称 CP vs TuckER (d_e={kg_de_ui.value}, d_r={kg_dr_ui.value})",
            f"実効コア行列 M_r：{kg_rel_names[_r_sel]}（非対称度={_asym_index:.2f}）",
        ),
        horizontal_spacing=0.10,
    )
    _m_x = ["Test ROC-AUC", "非対称の向き識別率"]
    _fig_kg.add_trace(go.Bar(
        x=_m_x, y=[_auc_dm, _dir_dm], text=[f"{_auc_dm:.3f}", f"{_dir_dm:.3f}"], textposition="outside",
        name="対称 CP (DistMult)", marker_color="#f59e0b",
    ), row=1, col=1)
    _fig_kg.add_trace(go.Bar(
        x=_m_x, y=[_auc_tk, _dir_tk], text=[f"{_auc_tk:.3f}", f"{_dir_tk:.3f}"], textposition="outside",
        name="Tucker分解 (TuckER)", marker_color="#7e22ce",
    ), row=1, col=1)
    _fig_kg.add_trace(go.Heatmap(
        z=_Mr, colorscale="RdBu_r", zmin=-_vmax_m, zmax=_vmax_m,
        colorbar=dict(title="M_r"),
        hovertemplate="主語次元 %{y}, 目的語次元 %{x}<br>値: %{z:.3f}<extra></extra>",
    ), row=1, col=2)
    _fig_kg.update_yaxes(title_text="スコア（高いほど良い）", range=[0, 1.18], row=1, col=1)
    _fig_kg.update_yaxes(autorange="reversed", title_text="主語側次元", row=1, col=2)
    _fig_kg.update_xaxes(title_text="目的語側次元", row=1, col=2)
    _fig_kg.update_layout(
        template="plotly_white", font=PLOTLY_FONT, barmode="group",
        height=370, margin=dict(l=55, r=30, t=95, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="left", x=0.0),
    )

    _h_sel = kg_query_h_ui.value
    _scores_q_tk = _sc_tk[_h_sel, :, _r_sel]
    _scores_q_dm = _sc_dm[_h_sel, :, _r_sel]

    _rows_kg = []
    for _t_idx in np.argsort(-_scores_q_tk):
        if _t_idx == _h_sel:
            continue
        if _X_kg_tr[_h_sel, _t_idx, _r_sel] == 1.0:
            _status = "学習済み（既知）"
        elif (_h_sel, _t_idx, _r_sel) in _hidden_set:
            _status = "★ テスト正解（隠していたリンク！）"
        else:
            _status = "未接続"
        _rows_kg.append({
            "順位": len(_rows_kg) + 1,
            "目的語 t": kg_entity_names[_t_idx],
            "TuckER 確率": round(float(_scores_q_tk[_t_idx]), 3),
            "対称CP 確率": round(float(_scores_q_dm[_t_idx]), 3),
            "正解ラベル": _status,
        })
        if len(_rows_kg) >= 5:
            break

    mo.vstack([
        mo.ui.plotly(_fig_kg),
        mo.md(
            f"#### クエリ `({kg_entity_names[_h_sel]}, {kg_rel_names[_r_sel]}, ?)` の予測 Top-5\n"
            f"※ 全 `{len(_pos_all)}` リンク中 `{len(_hidden_set)}` 件を隠して学習した結果です。"
        ),
        mo.ui.table(pd.DataFrame(_rows_kg), selection=None),
    ])


@app.cell(hide_code=True)
def ch7_cmtf_intro(mo):
    mo.md(r"""
    ---
    ## 7. 実践3：結合テンソル分解（CMTF）によるコールドスタート解決

    これまでの章では 1 つのテンソルだけを単独で分解してきました。しかし実務では、**メインのテンソルに加えて「補助情報（サイド情報）の行列」が手元にある**ケースが頻繁にあります（例：「ユーザー × 映画 × 時間帯」の評価テンソル ＋「映画 × ジャンル」の属性行列）。

    これらを**共通の因子行列（ここではアイテム因子 $\mathbf{B}$）を共有して同時に分解する手法**を **結合行列・テンソル分解（CMTF：Coupled Matrix and Tensor Factorization）** と呼びます：

    $$\min_{\mathbf{A}, \mathbf{B}, \mathbf{C}, \mathbf{D}} \; \sum_{(i, j, k) \in \Omega} \left( x_{ijk} - \mu_i - \sum_{r=1}^{R} a_{ir} b_{jr} c_{kr} \right)^2 + \alpha \left\| \mathbf{Y} - \mathbf{B} \mathbf{D}^\top \right\|_F^2 + \lambda \left( \|\mathbf{A}\|_F^2 + \|\mathbf{B}\|_F^2 + \|\mathbf{C}\|_F^2 + \|\mathbf{D}\|_F^2 \right)$$

    - $\mathcal{X} \in \mathbb{R}^{I \times J \times K}$：評価テンソル（$\mu_i$ はユーザー $i$ のベースライン平均評価点）
    - $\mathbf{Y} \in \mathbb{R}^{J \times G}$：アイテム属性行列（例：アイテム × ジャンル／特徴）
    - $\mathbf{B} \in \mathbb{R}^{J \times R}$：**テンソルと属性行列で共有されるアイテム因子行列**
    - $\alpha \ge 0$：結合重み（$\alpha = 0$ で通常の単独 CP 分解、$\alpha > 0$ で属性情報を結合）

    ### なぜコールドスタート問題が解けるのか？
    学習データに評価が 1 件もない**新着アイテム（コールドスタート商品）** $j$ では、通常の CP 分解（$\alpha = 0$）だと $\mathbf{b}_j = \mathbf{0}$ になり個別予測が一切できません。
    一方 CMTF（$\alpha > 0$）では、属性行列 $\mathbf{Y}$ の行 $\mathbf{y}_j$ とジャンル因子 $\mathbf{D}$ を通じて $\mathbf{b}_j$ が推定されるため、**評価 0 件の新着アイテムでもユーザーの嗜好と時間帯に合わせた推薦が可能**になります。

    > **参考文献：** Acar, E., Kolda, T. G., & Dunlavy, D. M. (2011). *All-at-once Optimization for Coupled Matrix and Tensor Factorizations.* → [arXiv:1105.3422](https://arxiv.org/abs/1105.3422)
    """)


@app.cell(hide_code=True)
def ch7_cmtf_algorithm(np):
    def cmtf_als(
        shape: tuple[int, int, int],
        indices: tuple[np.ndarray, np.ndarray, np.ndarray],
        values: np.ndarray,
        u_base: np.ndarray,
        Y_mat: np.ndarray,
        rank: int = 3,
        alpha: float = 1.0,
        reg: float = 2.0,
        max_iter: int = 30,
        seed: int = 42,
    ):
        """ユーザーベースライン付き 結合行列・テンソル分解（CMTF-ALS、アイテム因子 B を共有）"""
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
                if len(pos) == 0:
                    continue
                M = B[jj[pos]] * C[kk[pos]]
                A[i] = np.linalg.solve(M.T @ M + eye, M.T @ y[pos])

            DtD = D.T @ D
            YD = Y_mat @ D
            for j, pos in enumerate(by_j):
                if len(pos) > 0:
                    M = A[ii[pos]] * C[kk[pos]]
                    lhs = M.T @ M + alpha * DtD + eye
                    rhs = M.T @ y[pos] + alpha * YD[j]
                else:
                    lhs = alpha * DtD + eye
                    rhs = alpha * YD[j]
                B[j] = np.linalg.solve(lhs, rhs)

            for k, pos in enumerate(by_k):
                if len(pos) == 0:
                    continue
                M = A[ii[pos]] * B[jj[pos]]
                C[k] = np.linalg.solve(M.T @ M + eye, M.T @ y[pos])

            if alpha > 0:
                D = np.linalg.solve(alpha * (B.T @ B) + eye, alpha * (B.T @ Y_mat)).T

        return A, B, C, D

    return (cmtf_als,)


@app.cell(hide_code=True)
def ch7_cmtf_syn_controls(mo):
    cmtf_syn_alpha_ui = mo.ui.slider(0.0, 5.0, step=0.25, value=1.5, label="7.1 人工データ：結合重み α（0＝通常CP）")
    cmtf_syn_rank_ui = mo.ui.slider(1, 5, step=1, value=3, label="7.1 人工データ：共有ランク R")
    mo.vstack([
        mo.md("### 7.1 Step 1：人工データ（評価 0 件の新着 6 商品を属性行列で予測）"),
        cmtf_syn_alpha_ui,
        cmtf_syn_rank_ui,
    ], gap=0.5)
    return cmtf_syn_alpha_ui, cmtf_syn_rank_ui


@app.cell(hide_code=True)
def ch7_cmtf_syn_visualization(
    PLOTLY_FONT,
    cmtf_als,
    cmtf_syn_alpha_ui,
    cmtf_syn_rank_ui,
    go,
    make_subplots,
    mo,
    np,
):
    _rng7 = np.random.default_rng(10)
    _I7, _J7, _K7, _G7 = 24, 24, 4, 6

    _A7_true = np.zeros((_I7, 3))
    _A7_true[0:8, 0] = 1.2; _A7_true[8:16, 1] = 1.2; _A7_true[16:24, 2] = 1.2
    _B7_true = np.zeros((_J7, 3))
    _B7_true[0:8, 0] = 1.2; _B7_true[8:16, 1] = 1.2; _B7_true[16:24, 2] = 1.2
    _C7_true = np.array([
        [1.2, -0.4, 0.1],
        [0.2, 0.3, 1.1],
        [-0.2, 0.6, 0.9],
        [-0.5, 1.3, -0.2],
    ])
    _D7_true = np.array([
        [1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0],
        [0.0, 1.0, 0.0],
        [0.1, 0.9, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.1, 0.9],
    ])

    _u7_base_true = 3.0 + 0.3 * _rng7.standard_normal(_I7)
    _X7_true = np.clip(_u7_base_true[:, None, None] + np.einsum("ir,jr,kr->ijk", _A7_true, _B7_true, _C7_true), 1.0, 5.0)
    _X7_obs = np.clip(_X7_true + 0.20 * _rng7.standard_normal(_X7_true.shape), 1.0, 5.0)
    _Y7_obs = _B7_true @ _D7_true.T + 0.10 * _rng7.standard_normal((_J7, _G7))

    _cold_items7 = {6, 7, 14, 15, 22, 23}
    _ai, _aj, _ak = np.indices((_I7, _J7, _K7))
    _fi, _fj, _fk, _fv = _ai.ravel(), _aj.ravel(), _ak.ravel(), _X7_obs.ravel()

    _is_cold = np.isin(_fj, list(_cold_items7))
    _warm_idx = np.where(~_is_cold)[0]
    _tr_sel = _rng7.choice(_warm_idx, size=int(0.5 * len(_warm_idx)), replace=False)
    _te_sel = np.where(_is_cold)[0]

    _u7_mean = np.array([float(np.mean(_fv[_tr_sel][_fi[_tr_sel] == i])) for i in range(_I7)])

    _A_cp7, _B_cp7, _C_cp7, _ = cmtf_als(
        (_I7, _J7, _K7), (_fi[_tr_sel], _fj[_tr_sel], _fk[_tr_sel]), _fv[_tr_sel], _u7_mean, _Y7_obs,
        rank=cmtf_syn_rank_ui.value, alpha=0.0, reg=0.6,
    )
    _A_cm7, _B_cm7, _C_cm7, _ = cmtf_als(
        (_I7, _J7, _K7), (_fi[_tr_sel], _fj[_tr_sel], _fk[_tr_sel]), _fv[_tr_sel], _u7_mean, _Y7_obs,
        rank=cmtf_syn_rank_ui.value, alpha=cmtf_syn_alpha_ui.value, reg=0.6,
    )

    _y7_te = _fv[_te_sel]
    _p7_cp = np.clip(_u7_mean[_fi[_te_sel]] + np.sum(_A_cp7[_fi[_te_sel]] * _B_cp7[_fj[_te_sel]] * _C_cp7[_fk[_te_sel]], axis=1), 1.0, 5.0)
    _p7_cm = np.clip(_u7_mean[_fi[_te_sel]] + np.sum(_A_cm7[_fi[_te_sel]] * _B_cm7[_fj[_te_sel]] * _C_cm7[_fk[_te_sel]], axis=1), 1.0, 5.0)
    _rmse7_cp = float(np.sqrt(np.mean((_y7_te - _p7_cp) ** 2)))
    _rmse7_cm = float(np.sqrt(np.mean((_y7_te - _p7_cm) ** 2)))

    _alphas7 = [0.0, 0.25, 0.75, 1.5, 3.0, 5.0]
    _sweep_rmse7 = []
    for _al in _alphas7:
        _At, _Bt, _Ct, _ = cmtf_als(
            (_I7, _J7, _K7), (_fi[_tr_sel], _fj[_tr_sel], _fk[_tr_sel]), _fv[_tr_sel], _u7_mean, _Y7_obs,
            rank=cmtf_syn_rank_ui.value, alpha=_al, reg=0.6,
        )
        _pt = np.clip(_u7_mean[_fi[_te_sel]] + np.sum(_At[_fi[_te_sel]] * _Bt[_fj[_te_sel]] * _Ct[_fk[_te_sel]], axis=1), 1.0, 5.0)
        _sweep_rmse7.append(float(np.sqrt(np.mean((_y7_te - _pt) ** 2))))

    _fig7s = make_subplots(
        rows=1, cols=3,
        subplot_titles=("評価0件の新着商品での誤差比較", "結合重み α と予測精度の関係", "新着6商品の真値 vs 予測値"),
        horizontal_spacing=0.08,
    )
    _fig7s.add_trace(go.Bar(
        x=["通常 CP (α=0)", f"結合 CMTF (α={cmtf_syn_alpha_ui.value:.2f})"],
        y=[_rmse7_cp, _rmse7_cm], text=[f"{_rmse7_cp:.3f}", f"{_rmse7_cm:.3f}"], textposition="outside",
        marker_color=["#94a3b8", "#2563eb"], showlegend=False,
    ), row=1, col=1)
    _fig7s.add_trace(go.Scatter(
        x=_alphas7, y=_sweep_rmse7, mode="lines+markers", line=dict(color="#059669", width=2.2),
        marker=dict(size=6), name="αスイープ", showlegend=False,
    ), row=1, col=2)
    _fig7s.add_trace(go.Scatter(
        x=[cmtf_syn_alpha_ui.value], y=[_rmse7_cm], mode="markers",
        marker=dict(color="#dc2626", size=10), name="現在値", showlegend=False,
    ), row=1, col=2)
    _fig7s.add_trace(go.Scatter(
        x=_y7_te, y=_p7_cp, mode="markers", name="通常 CP (α=0)",
        marker=dict(color="#94a3b8", size=5, opacity=0.35),
    ), row=1, col=3)
    _fig7s.add_trace(go.Scatter(
        x=_y7_te, y=_p7_cm, mode="markers", name="結合 CMTF",
        marker=dict(color="#2563eb", size=5, opacity=0.55),
    ), row=1, col=3)
    _fig7s.add_trace(go.Scatter(
        x=[1, 5], y=[1, 5], mode="lines", line=dict(color="#334155", dash="dash", width=1.1),
        showlegend=False, hoverinfo="skip",
    ), row=1, col=3)

    _fig7s.update_yaxes(title_text="RMSE", range=[0, max(_rmse7_cp, _rmse7_cm) * 1.25], row=1, col=1)
    _fig7s.update_xaxes(title_text="結合重み α", row=1, col=2)
    _fig7s.update_yaxes(title_text="RMSE", row=1, col=2)
    _fig7s.update_xaxes(title_text="真の評価値", row=1, col=3)
    _fig7s.update_yaxes(title_text="予測評価値", row=1, col=3)
    _fig7s.update_layout(
        template="plotly_white", font=PLOTLY_FONT,
        height=360, margin=dict(l=50, r=20, t=90, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="right", x=1.0),
    )
    mo.ui.plotly(_fig7s)


@app.cell(hide_code=True)
def ch7_cmtf_real_controls(mo):
    cmtf_ml_alpha_ui = mo.ui.slider(0.0, 10.0, step=0.5, value=3.0, label="7.2 MovieLens：ジャンル結合重み α（0＝通常CP）")
    cmtf_ml_rank_ui = mo.ui.slider(2, 6, step=1, value=3, label="7.2 MovieLens：共有ランク R")
    cmtf_ml_user_ui = mo.ui.slider(0, 49, step=1, value=0, label="推薦対象ユーザー index (0〜49)")
    mo.vstack([
        mo.md(
            r"""
            ### 7.2 Step 2：公開実データ（MovieLens `評価テンソル` × `映画ジャンル行列`）

            MovieLens Latest-Small から **50 ユーザー × 120 映画 × 4 時間帯** の評価テンソルと、**120 映画 × ジャンル（one-hot L2正規化）** の補助行列を構築し、**24 本の映画を完全に評価 0 件の「新着（コールドスタート）映画」** として隠します。
            結合重み $\alpha$ を動かして、ジャンル情報の結合による精度改善と $\alpha$ を上げすぎたときのトレードオフ（U字カーブ）を確認してみてください。
            """
        ),
        cmtf_ml_alpha_ui,
        cmtf_ml_rank_ui,
        cmtf_ml_user_ui,
    ], gap=0.5)
    return cmtf_ml_alpha_ui, cmtf_ml_rank_ui, cmtf_ml_user_ui


@app.cell(hide_code=True)
def ch7_cmtf_real_visualization(
    PLOTLY_FONT,
    cmtf_als,
    cmtf_ml_alpha_ui,
    cmtf_ml_rank_ui,
    cmtf_ml_user_ui,
    go,
    make_subplots,
    mo,
    np,
    open_url,
    pathlib,
    pd,
    sys,
):
    _ml_dir7 = pathlib.Path("data/ml-latest-small")
    _ml_base7 = "https://raw.githubusercontent.com/smanihwr/ml-latest-small/master"
    if (_ml_dir7 / "ratings.csv").exists() and (_ml_dir7 / "movies.csv").exists():
        _r7_raw = pd.read_csv(_ml_dir7 / "ratings.csv")
        _m7_raw = pd.read_csv(_ml_dir7 / "movies.csv")
    elif sys.platform == "emscripten":
        _r7_raw = pd.read_csv(open_url(f"{_ml_base7}/ratings.csv"))
        _m7_raw = pd.read_csv(open_url(f"{_ml_base7}/movies.csv"))
    else:
        _r7_raw = pd.read_csv(f"{_ml_base7}/ratings.csv")
        _m7_raw = pd.read_csv(f"{_ml_base7}/movies.csv")

    _dt7 = pd.to_datetime(_r7_raw["timestamp"], unit="s")
    _r7_raw["period"] = pd.cut(_dt7.dt.hour, bins=[-1, 5, 11, 17, 23], labels=[0, 1, 2, 3]).astype(int)
    _top_u7 = _r7_raw["userId"].value_counts().head(50).index.tolist()
    _top_m7 = _r7_raw["movieId"].value_counts().head(120).index.tolist()
    _sub7 = _r7_raw[_r7_raw["userId"].isin(_top_u7) & _r7_raw["movieId"].isin(_top_m7)].copy()
    _sub7["u"] = _sub7["userId"].map({u: i for i, u in enumerate(_top_u7)})
    _sub7["m"] = _sub7["movieId"].map({mi: i for i, mi in enumerate(_top_m7)})
    _agg7 = _sub7.groupby(["u", "m", "period"], as_index=False)["rating"].mean()

    _meta7 = _m7_raw.set_index("movieId").loc[_top_m7].reset_index()
    _genres7 = sorted({g for gs in _meta7["genres"] for g in gs.split("|") if g != "(no genres listed)"})
    _Y7_ml = np.zeros((120, len(_genres7)), dtype=float)
    for _j, _gs in enumerate(_meta7["genres"]):
        for _g in _gs.split("|"):
            if _g in _genres7:
                _Y7_ml[_j, _genres7.index(_g)] = 1.0
    _Y7_ml_n = _Y7_ml / (np.linalg.norm(_Y7_ml, axis=1, keepdims=True) + 1e-12)

    _rng7m = np.random.default_rng(7)
    _cold_m7 = sorted(_rng7m.choice(120, size=24, replace=False).tolist())
    _tr7 = _agg7[~_agg7["m"].isin(_cold_m7)]
    _te7 = _agg7[_agg7["m"].isin(_cold_m7)]

    _mu_g7 = float(_tr7["rating"].mean())
    _u_base7 = _tr7.groupby("u")["rating"].mean().reindex(range(50)).fillna(_mu_g7).values

    _A_ml7, _B_ml7, _C_ml7, _D_ml7 = cmtf_als(
        (50, 120, 4), (_tr7["u"].values, _tr7["m"].values, _tr7["period"].values),
        _tr7["rating"].values, _u_base7, _Y7_ml_n,
        rank=cmtf_ml_rank_ui.value, alpha=cmtf_ml_alpha_ui.value, reg=4.0,
    )

    _res_true7 = _te7["rating"].values - _u_base7[_te7["u"].values]
    _res_pred7 = np.sum(_A_ml7[_te7["u"].values] * _B_ml7[_te7["m"].values] * _C_ml7[_te7["period"].values], axis=1)
    _p_cmtf7 = np.clip(_u_base7[_te7["u"].values] + _res_pred7, 0.5, 5.0)
    _rmse_cmtf7 = float(np.sqrt(np.mean((_te7["rating"].values - _p_cmtf7) ** 2)))
    _corr_cmtf7 = float(np.corrcoef(_res_true7, _res_pred7)[0, 1]) if np.std(_res_pred7) > 1e-9 else 0.0

    _ml_alphas = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0]
    _ml_rmses = []
    for _al in _ml_alphas:
        _At, _Bt, _Ct, _ = cmtf_als(
            (50, 120, 4), (_tr7["u"].values, _tr7["m"].values, _tr7["period"].values),
            _tr7["rating"].values, _u_base7, _Y7_ml_n,
            rank=cmtf_ml_rank_ui.value, alpha=_al, reg=4.0,
        )
        _pt = np.clip(_u_base7[_te7["u"].values] + np.sum(_At[_te7["u"].values] * _Bt[_te7["m"].values] * _Ct[_te7["period"].values], axis=1), 0.5, 5.0)
        _ml_rmses.append(float(np.sqrt(np.mean((_te7["rating"].values - _pt) ** 2))))

    _top_g_idx = np.argsort(-_Y7_ml.sum(axis=0))[:10]
    _D_sub = _D_ml7[_top_g_idx, :]
    _vm_d = float(np.max(np.abs(_D_sub))) + 1e-6

    _fig7m = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"MovieLens コールドスタート精度（残差相関 r={_corr_cmtf7:.3f}）",
            "学習されたジャンル因子行列 D（上位10ジャンル）",
        ),
        horizontal_spacing=0.12,
    )
    _fig7m.add_trace(go.Scatter(
        x=_ml_alphas, y=_ml_rmses, mode="lines+markers", name="CMTF (新着24映画)",
        line=dict(color="#2563eb", width=2.3), marker=dict(size=7),
    ), row=1, col=1)
    _fig7m.add_trace(go.Scatter(
        x=[cmtf_ml_alpha_ui.value], y=[_rmse_cmtf7], mode="markers", name=f"現在 α={cmtf_ml_alpha_ui.value:.1f}",
        marker=dict(color="#dc2626", size=11),
    ), row=1, col=1)
    _fig7m.add_hline(y=_ml_rmses[0], line_dash="dash", line_color="#94a3b8", row=1, col=1)
    _fig7m.add_trace(go.Heatmap(
        z=_D_sub, x=[f"因子 {r+1}" for r in range(cmtf_ml_rank_ui.value)],
        y=[_genres7[i] for i in _top_g_idx],
        colorscale="RdBu_r", zmin=-_vm_d, zmax=_vm_d, colorbar=dict(title="重み"),
        hovertemplate="%{y} / %{x}<br>重み: %{z:.3f}<extra></extra>",
    ), row=1, col=2)
    _fig7m.update_xaxes(title_text="ジャンル結合重み α", row=1, col=1)
    _fig7m.update_yaxes(title_text="コールドスタート RMSE", row=1, col=1)
    _fig7m.update_yaxes(autorange="reversed", row=1, col=2)
    _fig7m.update_layout(
        template="plotly_white", font=PLOTLY_FONT,
        height=370, margin=dict(l=55, r=30, t=95, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="left", x=0.0),
    )

    _u7_sel = cmtf_ml_user_ui.value
    _cold_arr = np.array(_cold_m7)
    _sc_cold = np.clip(_u_base7[_u7_sel] + (_A_ml7[_u7_sel] * _C_ml7[3]) @ _B_ml7[_cold_arr].T, 0.5, 5.0)
    _cold_rows = []
    for _idx_pos in np.argsort(-_sc_cold)[:5]:
        _m_id = int(_cold_arr[_idx_pos])
        _mrow = _meta7.iloc[_m_id]
        _cold_rows.append({
            "順位": len(_cold_rows) + 1,
            "新着（評価0件）映画": _mrow["title"],
            "ジャンル": _mrow["genres"],
            "CMTF 予測スコア": round(float(_sc_cold[_idx_pos]), 3),
            "通常 CP (α=0)": round(float(_u_base7[_u7_sel]), 3),
        })

    mo.vstack([
        mo.ui.plotly(_fig7m),
        mo.md(
            f"#### ユーザー `userId={_top_u7[_u7_sel]}` への「評価 0 件の新着映画（24本）」Top-5 推薦（夜時間帯）\n"
            f"- 通常 CP（`α=0`）は全映画に一律 `{_u_base7[_u7_sel]:.3f}` しか出せませんが、CMTF はジャンル結合により個別ランキングを生成できます。"
        ),
        mo.ui.table(pd.DataFrame(_cold_rows), selection=None),
    ])


if __name__ == "__main__":
    app.run()
