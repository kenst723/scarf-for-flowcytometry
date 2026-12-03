"""
Sony Spectral Flow Cytometer .sraw file parser and analyzer.

            ASCiiでデコードできるタイプのファイルじゃなかったら
    
    ここから、srawファイルの構造について説明します。
    Imhexでsrawファイルを開くと、  初めにintensity-Area Height Widthの
    3項目が何バイトもあると思います。これが1つのセットで、その下に
    intensity-Area Height Widthの3項目のデータの詳細情報が入ります。
    具体的には、アドレス[0x00006910]から34個のfloat型の数値が4バイトおきに格納されています。
    これは Area, Height, Widthでそれぞれ同じです。[00 00 D2 43]をはじめとし、34個ずつArea Height widthで
    格納されています。

    はじめ: ヘッダー情報(Intensity - Area, Height, Width)

    次: アドレス[0x00006910]から、Area, Height, Widthの順に、34個の波長(検出器)データが入っています．
    それぞれの項目で420から始まり、781.8までの34個のデータが格納されています。

    その次に，アドレス[0x00006AB0]から4バイトおきに、20, 19, 3.4 ...みたいにまた34個の
    データがArea, Height, Widthの順に格納されています。この数値何かっていうと，何も測定対象を
    流していないときの検出器のノイズの強さです．それならArea Height Widthで違うと思うんだけど，
    なにも流してないからArea Height Widthとか測れないんですね．
    でも項目は3つあるから便宜上埋めてると考えてます．

    その次に来るのは、V1 V2だけで計算されたArea Height Widthのベースラインです．それ以外の値
    全部8ですよね．なんかの除去のために測定しているんでしょうね．計算には用いません
    

        """

import struct
import numpy as np


def parse_sraw(filepath):
    """
    Parse a Sony .sraw spectral flow cytometry file.
    
    Returns:
        dict with keys:
            - 'wavelengths': np.array of wavelengths (nm)
            - 'num_events': int
            - 'num_channels': int
            - 'type_names': list of str
            - 'channel_names': list of str
            - 'reference': dict of {type_name: np.array (2, num_channels)}
            - 'data': dict of {type_name: np.array (num_events, num_channels)}
    """
    # ファイルパスにあるファイルをバイナリ形式(read binary)で読み込む
    with open(filepath, 'rb') as f:
        raw = f.read()
    
    # ヘッダー部分の読み込み
    # struct.unpack_from('<I', raw, offset) は、rawのoffsetバイト目から4バイト読み込み、それを符号なし整数のリストとして返す。
    # <I はリトルエンディアンの符号なし整数を意味する。
    # Version: 4バイトの符号なし整数
    version = struct.unpack_from('<I', raw, 0)[0]
    # 測定した生細胞の数
    num_events = struct.unpack_from('<I', raw, 4)[0]
    # 測定したデータのタイプ（Area, Height, Width）
    num_types = struct.unpack_from('<I', raw, 8)[0]
    
    # データのタイプごとの名前（Area, Height, Width）
    type_names = []
    for i in range(num_types):
        # 12バイト目から256バイトごとに1つのタイプの名前を読み込む
        offset = 12 + i * 256
        # split(b'\x00')[0]でNULL文字を区切り、先頭の文字列を取得する
        # decode('ascii', errors='replace')でバイト列を文字列に変換する
        name = raw[offset:offset+256].split(b'\x00')[0].decode('ascii', errors='replace')
        # 列名を格納するリストに追加
        type_names.append(name)
    
    # 測定したデータのタイプごとのチャンネル数を格納するリスト。
    ch_count_offset = 12 + num_types * 256
    ch_counts = []
    for i in range(num_types):
        # 4バイトずつ読み込む
        val = struct.unpack_from('<I', raw, ch_count_offset + i * 4)[0]
        # チャンネル数をリストに追加
        ch_counts.append(val)
    # チャンネル数を設定(Area,Height,Widthで同じ)
    num_channels = ch_counts[0]
    
    # Channel names (num_types sets of num_channels x 256-byte strings)
    ch_names_offset = ch_count_offset + num_types * 4
    channel_names = []
    for i in range(num_channels):
        # 256バイトごとに1つのチャンネル名を読み込む
        offset = ch_names_offset + i * 256
        # split(b'\x00')[0]でNULL文字を区切り、先頭の文字列を取得する
        # decode('ascii', errors='replace')でバイト列を文字列に変換する
        name = raw[offset:offset+256].split(b'\x00')[0].decode('ascii', errors='replace')
        # チャンネル名を格納するリストに追加
        channel_names.append(name)
    
    # あとはwavelengthにも同じことをする．ほぼ同じなので省略
    # Wavelength tables (num_types x num_channels x float32, all identical)
    wl_offset = ch_names_offset + num_types * num_channels * 256
    wavelengths = np.frombuffer(raw[wl_offset:wl_offset + num_channels * 4], dtype='<f4').copy()
    
    # Event data (interleaved: Row0[A,H,W], Row1[A,H,W], ...)
    data_offset = wl_offset + num_types * num_channels * 4
    
    total_rows = num_events + 2  # 2 reference rows + num_events
    expected_bytes = total_rows * num_types * num_channels * 4
    all_floats = np.frombuffer(raw[data_offset:data_offset + expected_bytes], dtype='<f4')
    
    data_reshaped = all_floats.reshape((total_rows, num_types, num_channels))
    
    reference = {}
    data = {}
    for t in range(num_types):
        reference[type_names[t]] = data_reshaped[:2, t, :].copy()
        data[type_names[t]] = data_reshaped[2:, t, :].copy()
    
    return {
        'wavelengths': wavelengths,
        'num_events': num_events,
        'num_channels': num_channels,
        'type_names': type_names,
        'channel_names': channel_names,
        'reference': reference,
        'data': data,
    }


def parse_sraw_interleaved(filepath):
    """
    Parse a Sony .sraw file and return data in interleaved format.

    This is the original algorithm from sraw_to_csv.py.
    Uses hardcoded offsets validated against the SA3800 .sraw binary format.

    Returns:
        dict with keys:
            - 'num_events': int
            - 'num_channels': int
            - 'channel_names': list of str
            - 'wavelengths': np.array
            - 'data': np.array of shape (num_events, 3, num_channels)
    """
    with open(filepath, 'rb') as f:
        raw = f.read()

    num_events = struct.unpack_from('<I', raw, 4)[0]
    num_types = struct.unpack_from('<I', raw, 8)[0]  # 3 (Area, Height, Width)

    # Extract channel names (assume they start around offset 792 for the first type)
    channel_names = []
    # 780: 3 uint32 channel counts, normally 34
    num_channels = struct.unpack_from('<I', raw, 780)[0]

    ch_names_start = 792
    for i in range(num_channels):
        offset = ch_names_start + i * 256
        name = raw[offset:offset+256].split(b'\x00')[0].decode('ascii', errors='replace')
        channel_names.append(name)

    # Extract wavelengths
    wl_offset = 26904  # Known from previous analysis
    wavelengths = np.frombuffer(raw[wl_offset:wl_offset + num_channels * 4], dtype='<f4')

    # Event data starts at 27312
    event_data_start = 27312
    
    total_rows = num_events + 2  # Assume 2 reference rows
    expected_bytes = total_rows * num_types * num_channels * 4
    all_floats = np.frombuffer(raw[event_data_start:event_data_start + expected_bytes], dtype='<f4')

    # Reshape as interleaved: (TotalEvents, 3 types, 34 channels)
    data_reshaped = all_floats.reshape((total_rows, num_types, num_channels))

    # The first 2 events might be reference/baseline, and the remaining 10000 are actual events
    actual_data = data_reshaped[-num_events:]

    return {
        'num_events': num_events,
        'num_channels': num_channels,
        'channel_names': channel_names,
        'wavelengths': wavelengths,
        'data': actual_data,  # Shape: (num_events, 3, num_channels)
    }


def print_summary(result):
    """Print a summary of parsed .sraw data."""
    print(f"Events: {result['num_events']}")
    print(f"Spectral Channels: {result['num_channels']}")
    print(f"Measurement Types: {result['type_names']}")
    print(f"Channel Names: {result['channel_names']}")
    print(f"Wavelength Range: {result['wavelengths'][0]:.1f} - {result['wavelengths'][-1]:.1f} nm")
    print(f"Wavelengths: {[f'{w:.1f}' for w in result['wavelengths']]}")
    
    for name in result['type_names']:
        d = result['data'][name]
        ref = result['reference'][name]
        print(f"\n{name}:")
        print(f"  Data shape: {d.shape}")
        print(f"  Range: [{d.min():.2f}, {d.max():.2f}]")
        print(f"  Mean: {d.mean():.2f}, Std: {d.std():.2f}")
        print(f"  Reference row 0: [{', '.join(f'{v:.1f}' for v in ref[0, :5])}] ...")
        print(f"  Reference row 1: [{', '.join(f'{v:.1f}' for v in ref[1, :5])}] ...")


if __name__ == '__main__':
    import os
    import sys

    # プロジェクトルートを path に追加
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import DATA_DIR, apply_publication_style

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sraw_dir = os.path.join(
        DATA_DIR,
        "Experiment 2026!05!19 9!16",
        "24 Tube Rack (5mL) - 1",
        "negative",
    )

    files = [
        ('A02 Well - A02.sraw', 'A02'),
        ('A03 Well - A03.sraw', 'A03'),
    ]

    for filename, label in files:
        filepath = os.path.join(sraw_dir, filename)
        print(f"\n{'='*60}")
        print(f"Parsing: {filename}")
        print(f"{'='*60}")
        result = parse_sraw(filepath)
        print_summary(result)

    # --- Visualization ---
    # Use first file (A02) for detailed plots
    filepath = os.path.join(sraw_dir, files[0][0])
    result = parse_sraw(filepath)

    wavelengths = result['wavelengths']
    area_data = result['data']['Intensity - Area']

    apply_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Sony Spectral Flow Cytometry - .sraw Analysis (A02, Negative Control)',
                 fontsize=14, fontweight='bold')

    # 1. Overlay of individual spectra (first 200 events, semi-transparent)
    ax = axes[0, 0]
    for i in range(min(200, area_data.shape[0])):
        ax.plot(wavelengths, area_data[i], alpha=0.05, color='steelblue', linewidth=0.5)
    # Mean spectrum
    mean_spectrum = area_data.mean(axis=0)
    ax.plot(wavelengths, mean_spectrum, color='darkred', linewidth=2, label='Mean')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Intensity (a.u., Area)')
    ax.set_title('Individual Spectra (first 200 events)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Mean spectrum with std shading for all 3 types
    ax = axes[0, 1]
    colors = ['#2196F3', '#FF5722', '#4CAF50']
    for t_idx, t_name in enumerate(result['type_names']):
        d = result['data'][t_name]
        mean = d.mean(axis=0)
        std = d.std(axis=0)
        ax.plot(wavelengths, mean, color=colors[t_idx], linewidth=2, label=t_name)
        ax.fill_between(wavelengths, mean - std, mean + std, color=colors[t_idx], alpha=0.15)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Intensity (a.u.)')
    ax.set_title('Mean ± Std for Each Measurement Type')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 3. Heatmap of spectral data (Area)
    ax = axes[1, 0]
    # Sample every 10th event for visibility
    sample_step = max(1, area_data.shape[0] // 500)
    sampled = area_data[::sample_step]
    im = ax.imshow(sampled, aspect='auto', cmap='inferno',
                   extent=[wavelengths[0], wavelengths[-1], sampled.shape[0]*sample_step, 0])
    fig.colorbar(im, ax=ax, label='Intensity (a.u., Area)')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Event Index')
    ax.set_title('Spectral Heatmap (Area)')

    # 4. Reference spectrum comparison
    ax = axes[1, 1]
    ref = result['reference']['Intensity - Area']
    ax.plot(wavelengths, ref[0], 'b-', linewidth=2, marker='o', markersize=3, label='Reference Row 0')
    ax.plot(wavelengths, ref[1], 'r--', linewidth=2, marker='s', markersize=3, label='Reference Row 1')
    ax.plot(wavelengths, mean_spectrum, 'g-', linewidth=1.5, alpha=0.7, label='Mean Event Spectrum')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Intensity (a.u., Area)')
    ax.set_title('Reference vs Mean Event Spectrum')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    from config import RESULTS_DIR
    output_path = os.path.join(RESULTS_DIR, 'sraw_analysis.png')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")
