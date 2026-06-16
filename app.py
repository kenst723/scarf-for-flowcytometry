import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import fcsparser
import io
import tempfile

from src.convert import convert_sraw_to_csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import copy

st.set_page_config(page_title="Flow Cytometry Gating App", layout="wide")

st.title("Flow Cytometry ゲーティングアプリケーション")

# --- 1. データ読み込み ---
st.sidebar.header("1. データ読み込み")

tab1, tab2 = st.sidebar.tabs(["FCS & SRAW 統合", "CSV 直接アップロード"])

with tab1:
    st.write("FCSとSRAWを両方アップロードし、内部で統合します。")
    uploaded_fcs = st.file_uploader("FCSファイル (.fcs)", type=["fcs"])
    uploaded_sraw = st.file_uploader("SRAWファイル (.sraw)", type=["sraw"])

with tab2:
    st.write("統合済みのCSVを直接アップロードします。")
    uploaded_csv = st.file_uploader("CSVファイル (.csv)", type=["csv"])

@st.cache_data
def load_and_merge_data(fcs_file, sraw_file):
    with tempfile.TemporaryDirectory() as tmpdir:
        base_name = "upload_data"
        sraw_path = os.path.join(tmpdir, f"{base_name}.sraw")
        fcs_path = os.path.join(tmpdir, f"{base_name}.fcs")
        
        # 一時ファイルに書き出し
        with open(sraw_path, "wb") as f:
            f.write(sraw_file.getvalue())
        with open(fcs_path, "wb") as f:
            f.write(fcs_file.getvalue())
            
        # src.convert を使って統合CSVを作成
        _, _, df_ch, df_wl = convert_sraw_to_csv(sraw_path, output_dir=tmpdir)
        
        # convert_sraw_to_csv では FSC/SSC しか保持されないため、
        # ここで元のFCSから全カラム (calcein等) を再結合します
        import fcsparser
        meta, df_fcs = fcsparser.parse(fcs_path, reformat_meta=True)
        
        if len(df_fcs) == len(df_wl):
            # df_wl に含まれるFCS由来の列(FSC/SSC)を一度削除し、FCSの全列と結合
            cols_to_drop = [c for c in df_wl.columns if c in df_fcs.columns]
            df_wl_clean = df_wl.drop(columns=cols_to_drop)
            df_final = pd.concat([df_fcs, df_wl_clean], axis=1)
            return df_final
        else:
            # イベント数が合わない場合はフォールバック
            return df_wl

@st.cache_data
def load_csv(csv_file):
    return pd.read_csv(csv_file)

@st.cache_data
def get_density(x, y, bins=500):
    H, xedges, yedges = np.histogram2d(x, y, bins=bins)
    x_idx = np.clip(np.digitize(x, xedges) - 1, 0, bins - 1)
    y_idx = np.clip(np.digitize(y, yedges) - 1, 0, bins - 1)
    return H[x_idx, y_idx]

df = None
if uploaded_fcs and uploaded_sraw:
    try:
        df = load_and_merge_data(uploaded_fcs, uploaded_sraw)
    except Exception as e:
        st.sidebar.error(f"統合エラー: {e}")
elif uploaded_csv:
    df = load_csv(uploaded_csv)

if df is not None:
        st.sidebar.success(f"データ読み込み完了: {df.shape[0]} 細胞, {df.shape[1]} マーカー")
        
        columns = [c for c in df.columns.tolist() if c != 'event_id']
        
        # --- ゲート履歴の初期化 ---
        if "gate_history" not in st.session_state:
            st.session_state.gate_history = []
        if "gate_key" not in st.session_state:
            st.session_state.gate_key = 0

        # --- ゲート操作ボタン ---
        col_title, col_undo, col_reset = st.columns([4, 1, 1])
        with col_title:
            st.markdown("### メインプロット (密度プロット・ゲーティング)")
        with col_undo:
            if st.button("↩ Undo", use_container_width=True, disabled=len(st.session_state.gate_history) == 0):
                st.session_state.gate_history.pop()
                st.rerun()
        with col_reset:
            if st.button("全ゲート削除", use_container_width=True, disabled=len(st.session_state.gate_history) == 0):
                st.session_state.gate_history = []
                st.session_state.gate_key += 1
                st.rerun()

        # 散布図の軸選択をグラフ直上に配置
        col_x, col_y = st.columns(2)
        with col_x:
            x_axis = st.selectbox("X軸のマーカー", columns, index=0)
        with col_y:
            y_axis = st.selectbox("Y軸のマーカー", columns, index=1 if len(columns) > 1 else 0)

        st.write("Lasso / Box Select で細胞を囲んだ後、下の **「ゲートを追加」** ボタンで確定してください。")

        # 密度計算
        density_vals = get_density(df[x_axis].values, df[y_axis].values)
        df['density'] = density_vals

        # --- 論文用フォント設定 ---
        FONT_FAMILY = 'Arial, Helvetica, sans-serif'
        AXIS_TITLE_SIZE = 14
        TICK_SIZE = 12
        LEGEND_SIZE = 11
        TITLE_SIZE = 14

        fig_scatter = px.scatter(
            df, x=x_axis, y=y_axis, color='density',
            color_continuous_scale='jet',
            opacity=0.7,
        )
        fig_scatter.update_traces(marker=dict(size=2.5))
        fig_scatter.update_layout(
            dragmode='lasso',
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family=FONT_FAMILY, color='black'),
            margin=dict(t=40, b=60, l=70, r=20),
            xaxis=dict(
                title=dict(text=x_axis, font=dict(size=AXIS_TITLE_SIZE, color='black')),
                showline=True, linewidth=1.5, linecolor='black', mirror=True,
                ticks='outside', ticklen=5, tickwidth=1, tickcolor='black',
                tickfont=dict(size=TICK_SIZE, color='black'),
                showgrid=False,
                range=[0, 1000000],
            ),
            yaxis=dict(
                title=dict(text=y_axis, font=dict(size=AXIS_TITLE_SIZE, color='black')),
                showline=True, linewidth=1.5, linecolor='black', mirror=True,
                ticks='outside', ticklen=5, tickwidth=1, tickcolor='black',
                tickfont=dict(size=TICK_SIZE, color='black'),
                showgrid=False,
                range=[0, 1000000],
            ),
            coloraxis_colorbar=dict(
                title=dict(text='Density', font=dict(size=12, color='black')),
                tickfont=dict(size=TICK_SIZE, color='black'),
                thickness=12,
                len=0.75,
            ),
        )
        
        # Streamlit の機能で選択範囲を取得
        selection = st.plotly_chart(
            fig_scatter, 
            key=f"scatter_{st.session_state.gate_key}", 
            on_select="rerun", 
            selection_mode=("box", "lasso"), 
            use_container_width=True,
            config={'modeBarButtonsToAdd': ['drawclosedpath', 'drawcircle', 'eraseshape']}
        )
        
        # 現在のプロット上の選択を取得
        current_selection = []
        if selection and "selection" in selection and "points" in selection["selection"]:
            current_selection = [p["point_index"] for p in selection["selection"]["points"]]
        
        # ゲート追加ボタン
        if current_selection:
            st.info(f"🔵 {len(current_selection):,} 個の細胞が選択中です。")
            if st.button(f"✅ ゲートを追加 ({len(current_selection):,} events)", type="primary", use_container_width=True):
                gate_name = f"Gate {len(st.session_state.gate_history) + 1} ({x_axis} vs {y_axis}, n={len(current_selection):,})"
                st.session_state.gate_history.append({"name": gate_name, "indices": set(current_selection)})
                st.session_state.gate_key += 1  # チャートをリセットして次のゲートに備える
                st.rerun()

        # --- ゲート履歴の表示と個別削除 ---
        if st.session_state.gate_history:
            with st.expander(f"📋 ゲート一覧 ({len(st.session_state.gate_history)} 個)", expanded=True):
                for i, gate in enumerate(st.session_state.gate_history):
                    col_name, col_del = st.columns([5, 1])
                    with col_name:
                        st.write(f"**{gate['name']}**")
                    with col_del:
                        if st.button("🗑", key=f"del_gate_{i}", help=f"{gate['name']} を削除"):
                            st.session_state.gate_history.pop(i)
                            st.session_state.gate_key += 1
                            st.rerun()

        # ゲーティングされたデータの作成（全ゲートの積集合）
        if st.session_state.gate_history:
            combined_indices = st.session_state.gate_history[0]["indices"]
            for gate in st.session_state.gate_history[1:]:
                combined_indices = combined_indices & gate["indices"]
            selected_indices = sorted(combined_indices)
            st.success(f"✅ {len(selected_indices):,} 個の細胞が確定済み (全体: {df.shape[0]:,}, ゲート数: {len(st.session_state.gate_history)})")
            gated_df = df.iloc[selected_indices].copy()
        else:
            selected_indices = []
            gated_df = df.copy()

        # --- 3. その他のグラフ (連動表示) ---
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### ヒストグラム")
            hist_axis = st.selectbox("ヒストグラムのマーカー", columns, index=2 if len(columns) > 2 else 0)
            
            # 蛍光強度の上限を1Mに設定（フローサイトメーター準拠）
            HIST_MAX = 1000000
            
            # ゲーティングされたデータのみを表示（1M超をカット、負値は保持）
            hist_data = gated_df[gated_df[hist_axis] <= HIST_MAX].copy()
            
            # デバッグ用: データが空の場合に警告を表示
            if hist_data.empty:
                st.warning(f"選択されたマーカー '{hist_axis}' のデータが空です。")
            

            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=hist_data[hist_axis],
                name=f'Gated (n={len(hist_data):,})' if selected_indices else f'All events (n={len(hist_data):,})',
                opacity=0.85, 
                marker_color='#D32F2F' if selected_indices else '#888888', 
                nbinsx=200,
                marker_line_width=0,
            ))
            fig_hist.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(family=FONT_FAMILY, color='black'),
                margin=dict(t=30, b=60, l=70, r=20),
                showlegend=True,
                legend=dict(
                    font=dict(size=LEGEND_SIZE, color='black'),
                    bgcolor='rgba(255,255,255,0.8)',
                    bordercolor='black', borderwidth=0.5,
                    x=0.98, y=0.98, xanchor='right', yanchor='top',
                ),
                xaxis=dict(
                    title=dict(text=hist_axis, font=dict(size=AXIS_TITLE_SIZE, color='black')),
                    showline=True, linewidth=1.5, linecolor='black', mirror=True,
                    ticks='outside', ticklen=5, tickwidth=1, tickcolor='black',
                    tickfont=dict(size=TICK_SIZE, color='black'),
                    showgrid=False,
                    range=[
                        hist_data[hist_axis].min() if not hist_data.empty else 0,
                        min(hist_data[hist_axis].max(), HIST_MAX) if not hist_data.empty else HIST_MAX,
                    ],
                ),
                yaxis=dict(
                    title=dict(text='Count', font=dict(size=AXIS_TITLE_SIZE, color='black')),
                    showline=True, linewidth=1.5, linecolor='black', mirror=True,
                    ticks='outside', ticklen=5, tickwidth=1, tickcolor='black',
                    tickfont=dict(size=TICK_SIZE, color='black'),
                    showgrid=False,
                ),
            )
            st.plotly_chart(fig_hist, use_container_width=True)
            
        with col2:
            st.markdown("### スペクトル密度プロット")
            if not gated_df.empty:
                area_wl_cols = [c for c in gated_df.columns if c.startswith('Area_') and c.endswith('nm')]
                if len(area_wl_cols) > 0:
                    num_channels = len(area_wl_cols)
                    data_wl = gated_df[area_wl_cols].values
                    wl_values = [float(c.replace('Area_', '').replace('nm', '')) for c in area_wl_cols]

                    # --- Matplotlib 論文用スタイル ---
                    plt.rcParams.update({
                        'font.family': 'Arial',
                        'font.size': 11,
                        'text.color': 'black',
                        'axes.labelcolor': 'black',
                        'xtick.color': 'black',
                        'ytick.color': 'black',
                        'axes.linewidth': 1.2,
                        'xtick.major.width': 1.0,
                        'ytick.major.width': 1.0,
                        'xtick.major.size': 5,
                        'ytick.major.size': 5,
                        'xtick.direction': 'out',
                        'ytick.direction': 'out',
                    })

                    fig, ax = plt.subplots(1, 1, figsize=(6, 4.5))
                    cmap = copy.copy(plt.get_cmap('jet'))
                    cmap.set_bad(color='white')

                    intensity_min = max(data_wl[data_wl > 0].min(), 1e-1) if data_wl.max() > 0 else 1e-1
                    intensity_max = max(data_wl.max() * 1.5, 1.0)
                    num_intensity_bins = 128
                    intensity_bins = np.logspace(np.log10(intensity_min), np.log10(intensity_max), num_intensity_bins + 1)

                    density = np.zeros((num_intensity_bins, num_channels))
                    for i in range(num_channels):
                        counts, _ = np.histogram(data_wl[:, i], bins=intensity_bins)
                        density[:, i] = counts

                    density[density == 0] = np.nan
                    x_grid = np.arange(400, 801, 1)
                    density_grid = np.full((num_intensity_bins, len(x_grid)-1), np.nan)

                    for i in range(num_channels):
                        center = wl_values[i]
                        w = 10 if i < 2 else (wl_values[i] - wl_values[i-1])
                        start_idx = int(center - w/2 - 400)
                        end_idx = int(center + w/2 - 400)
                        start_idx = max(0, min(start_idx, len(x_grid)-2))
                        end_idx = max(0, min(end_idx, len(x_grid)-1))
                        for j in range(start_idx, end_idx):
                            density_grid[:, j] = density[:, i]

                    vmax_val = np.nanmax(density) if not np.isnan(density).all() else 10
                    im = ax.pcolormesh(
                        x_grid, intensity_bins, density_grid,
                        cmap=cmap, norm=LogNorm(vmin=1, vmax=vmax_val), rasterized=True
                    )
                    ax.set_xlabel('Wavelength (nm)', fontsize=13, labelpad=6)
                    ax.set_xlim(420, 800)
                    ax.set_xticks([450, 500, 550, 600, 650, 700, 750])
                    ax.tick_params(axis='both', which='major', labelsize=11)
                    ax.set_yscale('log')
                    ax.set_ylabel('Fluorescence intensity (a.u.)', fontsize=13, labelpad=6)
                    ax.set_facecolor('white')

                    cbar = fig.colorbar(im, ax=ax, pad=0.03, shrink=0.85, aspect=25)
                    cbar.set_label('Event count', fontsize=12, labelpad=8)
                    cbar.ax.tick_params(labelsize=10)

                    n_events = len(gated_df)
                    label_text = f'n = {n_events:,}'
                    if selected_indices:
                        label_text += ' (gated)'
                    ax.text(0.97, 0.97, label_text,
                            transform=ax.transAxes, fontsize=10,
                            verticalalignment='top', horizontalalignment='right',
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.8))

                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.write("Wavelength データ (Area_...nm) が見つかりません。")
            else:
                st.write("データがありません")

        # --- 4. CSV保存機能 ---
        st.markdown("---")
        st.markdown("### データの保存")
        if selected_indices:
            csv_data = gated_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="選択されたデータ(Gate内)をCSVとしてダウンロード",
                data=csv_data,
                file_name="gated_data.csv",
                mime="text/csv"
            )
        else:
            st.warning("散布図上でデータを選択すると、ダウンロードボタンが表示されます。")
            
else:
    st.info("左側のサイドバーからデータをアップロードしてください。")
