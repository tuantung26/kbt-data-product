"""KBT V2 Recommendation & Forecasting Engine:
  1. Gộp 320 mã đăng trùng tên về 983 mẫu thiết kế gốc (Title-Cluster Deduplication) -> xóa 39 cụm mâu thuẫn nhãn & chống leak clone.
  2. Loại bỏ hoàn toàn biến thiên lệch chọn mẫu `has_shop` khỏi bài toán Cold-Start (100% chỉ dùng tên + giá bán trước khi bán).
  3. Đổi mục tiêu học sang `Net Winner` (đơn >= 3, đơn ròng >= 2, hoàn làm mượt < 28%) để tránh 'bẫy hoàn cao' (bán nhiều nhưng lỗ).
  4. Kiến trúc Phễu 2 Chốt (Asymmetric 2-Stage Cascade):
       - Chốt 1 (Veto Gate): Khai phá luật loại trừ độ tin cậy cao từ tập Train để chặn sớm ~25-35% mẫu xấu/sai khung giá.
       - Chốt 2 (Two-Head Net-Value Ranker): CatBoost (native categorical + text) + HistGBDT + Multi-granular Semantic Ridge/KNN
         kết hợp dự đoán sức bán ròng (Head A) và rủi ro hoàn (Head B).
  5. Giữ đầy đủ các module: Công thức sản phẩm (Tab 1), Dự báo thời gian & Bảng hành động (Tab 2), Cold-Start Phễu 2 Chốt (Tab 3),
     và Xu thế theo thời gian (Tab 5).
"""
import sys, io, os, re, json, math, glob, warnings
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, mean_absolute_error

warnings.filterwarnings('ignore')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT = r'C:\dataproduct'
DATA_DIR = os.path.join(ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
OUT = os.path.join(ROOT, 'prototype_results')
os.makedirs(OUT, exist_ok=True)

src_main = sorted(glob.glob(os.path.join(RAW_DATA_DIR, 'KBT_Bao_cao_*.xlsx')))[-1]
src_pt = sorted(glob.glob(os.path.join(RAW_DATA_DIR, 'KBT_Phan_tich_*.xlsx')))[-1]
print('Nguồn chính:', os.path.basename(src_main))
print('Nguồn phân tích/backtest:', os.path.basename(src_pt))

xl = pd.read_excel(src_main, sheet_name=None)
bt_df = pd.read_excel(src_pt, sheet_name='Dữ liệu backtest')

# ---------------------------------------------------------------- 1. Từ điển thuộc tính & gom cụm đồng nghĩa thời trang
CATEGORY = [
    ('Trang trí / quà', r'ornament|figurine|nativity|decoration|\bdecor\b|hanging sign|wreath|pendant|tabletop|mantel'),
    ('Hóa trang', r'costume|cosplay|role ?play|roleplay'),
    ('Đồ bơi', r'swimsuit|bikini|swimwear|one-piece swim|tankini'),
    ('Jumpsuit / romper', r'jumpsuit|romper|overall|catsuit|playsuit'),
    ('Định hình (shapewear)', r'shapewear|waist trainer|cincher|faja|tummy control|butt lift|body shaping'),
    ('Bodysuit', r'bodysuit'),
    ('Nội y / đồ ngủ', r'lingerie|\bbra\b|bralette|nightgown|sleepwear|babydoll|panties|thong|nightdress|pajama|robe|underwire|briefs'),
    ('Bộ đồ (set)', r'\bset\b|two[- ]piece|2[- ]?piece|\d ?pcs|co-ord'),
    ('Váy liền', r'dress|gown'),
    ('Chân váy', r'skirt|skort'),
    ('Quần', r'pants|shorts|leggings|jeans|trousers'),
    ('Áo', r'\btop\b|blouse|shirt|\btee\b|\bcami\b|tank|crop|cardigan|sweater|jacket|coat|hoodie|bustier|corset|vest'),
    ('Phụ kiện', r'gloves|\bhat\b|socks|stocking|earring|necklace|\bbag\b|wig|headband|mask|accessor|scarf|tights|phone case|boots|shoes|\bbelt\b'),
]
MULTI = {
    'Dịp sử dụng': {
        'Halloween': r'halloween|spider|skeleton|witch|vampire|gothic',
        'Giáng sinh / lễ': r'christmas|xmas|holiday|santa|festive|grinch|new year',
        'Tiệc / đi chơi đêm': r'party|club|going out|nightclub|night out|cocktail|clubwear|rave',
        'Trang trọng / cưới': r'formal|wedding|evening|prom|bridesmaid|gown|banquet|dinner',
        'Biển / mùa hè': r'beach|summer|vacation|resort|holiday style|cover-up|bohemian',
        'Hằng ngày': r'casual|everyday|daily|basic|streetwear|office',
        'Hẹn hò': r'date night|\bdate\b|valentine|romantic',
        'Hóa trang / role play': r'costume|cosplay|role ?play|roleplay|police|nurse|maid',
    },
    'Chất liệu': {
        'Satin': r'satin|silk',
        'Ren (lace)': r'\blace\b(?![- ]up)',
        'Kim sa / sequin': r'sequin|glitter|sparkl|rhinestone|beaded|pearl|metallic|shimmer',
        'Nhung': r'velvet',
        'Lưới / xuyên thấu': r'mesh|sheer|see-through|semi-sheer|fishnet',
        'Da / PU': r'leather|\bpu\b|latex|vinyl|crocodile',
        'Len / dệt kim': r'knit|ribbed|sweater',
        'Lông / plush': r'plush|furry|fur\b|faux fur|fleece',
        'Voan / chiffon': r'chiffon|tulle|organza',
        'Denim': r'denim|jean',
    },
    'Phong cách': {
        'Sexy': r'sexy|seductive|hot\b',
        'Thanh lịch': r'elegant|classy|chic',
        'Gothic / dark': r'gothic|goth|dark|punk',
        'Y2K': r'y2k',
        'Boho': r'boho|bohemian',
        'Vintage': r'vintage|retro',
        'Tối giản': r'minimalist|solid|plain|basic',
        'Thời trang đường phố': r'streetwear|street',
        'Cổ tích / nữ tính': r'fairy|princess|romantic|cute|sweet',
    },
    'Dáng / chi tiết': {
        'Ôm (bodycon / fitted)': r'bodycon|fitted|tight|body-hugging|slim',
        'Chữ A / xòe': r'a-line|flowy|umbrella|flared|swing|ruffle',
        'Đuôi cá': r'mermaid|fishtail',
        'Xẻ tà': r'slit|split',
        'Hở lưng': r'backless|open back',
        'Nhún / ruched': r'ruched|pleated|draped',
        'Khoét / cut-out': r'cut-?out|hollow-?out',
        'Dây đan / lace-up': r'lace-up|criss-cross|tie',
        'Khóa kéo': r'zipper|zip',
        'Thắt eo / belt': r'belt|waist-cinched|cinched',
    },
    'Độ dài': {
        'Mini / ngắn': r'\bmini\b|short dress|short skirt',
        'Midi': r'\bmidi\b',
        'Maxi / dài': r'maxi|long (formal )?dress|floor[- ]length|long gown',
    },
    'Tay / cổ áo': {
        'Tay dài': r'long sleeve',
        'Tay lửng / ngắn': r'half sleeve|short sleeve|puff sleeve|cap sleeve',
        'Không tay': r'sleeveless',
        'Quây / cúp ngực': r'strapless|tube|bandeau',
        'Yếm (halter)': r'halter',
        'Hai dây': r'spaghetti|\bcami\b|camisole|\bstraps?\b',
        'Trễ vai': r'off[- ]shoulder|cold shoulder|one shoulder|asymmetric',
        'Cổ V': r'v-neck|v neck|deep v',
        'Cổ cao': r'high neck|mock neck|turtleneck',
        'Cổ vuông': r'square neck',
    },
}
SYNONYM_GROUPS = [
    ('sem_sparkle', r'sequin|glitter|sparkl|rhinestone|beaded|pearl|metallic|shimmer'),
    ('sem_party', r'party|club|clubwear|nightclub|clubbing|going out|night out|cocktail|rave'),
    ('sem_bodycon', r'bodycon|body-hugging|tight|fitted|slim'),
    ('sem_costume', r'costume|cosplay|role ?play|roleplay|police|nurse|maid|halloween'),
    ('sem_sheer', r'mesh|sheer|see-through|semi-sheer|fishnet|hollow'),
    ('sem_intimate', r'lingerie|babydoll|bralette|underwire|bustier|corset|garter|bodysuit'),
    ('sem_formal', r'formal|wedding|bridesmaid|prom|evening|gown|banquet'),
    ('sem_knit', r'knit|knitted|ribbed|sweater|cardigan|pullover'),
    ('sem_basic', r'minimalist|basic|plain|solid color|everyday|daily|office'),
]
COLORS = ['black', 'white', 'red', 'green', 'pink', 'brown', 'blue', 'grey', 'gray', 'burgundy',
          'purple', 'yellow', 'beige', 'apricot', 'navy', 'khaki', 'silver', 'gold', 'orange', 'champagne']
NOT_BRAND = {'WOMEN', 'WOMENS', 'SEXY', 'NEW', 'PLUS', 'SIZE', 'THE', 'AND', 'FOR', 'WITH', 'LED'}


def brand_of(title):
    for tok in str(title).split()[:2]:
        tok = tok.strip('"\',.')
        if re.fullmatch(r'[A-Z]{3,}', tok) and tok not in NOT_BRAND:
            return tok
    return '(không có)'


def price_band(p):
    for lo, hi, lab in [(0, 15, '< 15'), (15, 25, '15–25'), (25, 35, '25–35'), (35, 45, '35–45'),
                        (45, 60, '45–60'), (60, 80, '60–80'), (80, 1e9, '≥ 80')]:
        if lo <= p < hi:
            return lab
    return '≥ 80'


def enrich_semantic_text(title):
    t = re.sub(r'[^a-z0-9\s-]', ' ', str(title).lower())
    toks = t.split()
    # Bỏ token brand viết hoa ở đầu nếu có để text tập trung vào kiểu dáng
    b = brand_of(title).lower()
    if toks and toks[0] == b:
        toks = toks[1:]
    base = ' '.join(toks)
    extras = [tag for tag, pat in SYNONYM_GROUPS if re.search(pat, base)]
    return (base + ' ' + ' '.join(extras)).strip()


def spearman_corr(a, b):
    a = pd.Series(a).rank().values
    b = pd.Series(b).rank().values
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- 2. Đọc bảng gốc `raw_m` (1.169 SKU) & Gộp trùng tên thành `m` (983 mẫu thiết kế gốc)
raw_m = xl['5c. Theo mã + tick'].copy()
for c in ['don', 'hoan', 'huy', 'gia_ban_tb', 'don_du_han', 'hoan_du_han', 'giao_p50', 'giao_p90']:
    raw_m[c] = pd.to_numeric(raw_m[c], errors='coerce').fillna(0)
raw_m = raw_m[(raw_m.gia_ban_tb > 0) & raw_m.ten.notna()].drop_duplicates('ma_shein').reset_index(drop=True)
raw_m['id'] = raw_m['ma_shein'].astype(str).str.replace(r'\.0$', '', regex=True)
raw_m['norm_name'] = raw_m['ten'].astype(str).str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
raw_m['rev'] = raw_m['don'] * raw_m['gia_ban_tb']
raw_m['size_ret'] = pd.to_numeric(raw_m.get('Size nhỏ', 0), errors='coerce').fillna(0) + pd.to_numeric(raw_m.get('Size to', 0), errors='coerce').fillna(0)
qual_cols = ['Chất liệu / không như mô tả', 'Lỗi / hỏng', 'Sai / thiếu hàng', 'Giao chậm', 'Hết hàng']
raw_m['qual_ret'] = sum(pd.to_numeric(raw_m.get(c, 0), errors='coerce').fillna(0) for c in qual_cols)

# Đếm số cụm bị mâu thuẫn nhãn trước khi gộp để báo cáo minh bạch
dup_vc = raw_m['norm_name'].value_counts()
dup_names = dup_vc[dup_vc > 1].index
n_dup_skus = int(raw_m['norm_name'].isin(dup_names).sum())
n_conflict_clusters = 0
for _, grp in raw_m[raw_m['norm_name'].isin(dup_names)].groupby('norm_name'):
    if (grp['don'] >= 3).any() and (grp['don'] <= 2).any():
        n_conflict_clusters += 1

# Gộp về mẫu thiết kế gốc (sắp xếp theo don giảm dần để lấy SKU chính đại diện)
raw_sorted = raw_m.sort_values('don', ascending=False)
m = raw_sorted.groupby('norm_name', as_index=False).agg(
    id=('id', 'first'),
    ten=('ten', 'first'),
    sku_count=('id', 'count'),
    don=('don', 'sum'),
    hoan=('hoan', 'sum'),
    huy=('huy', 'sum'),
    don_du_han=('don_du_han', 'sum'),
    hoan_du_han=('hoan_du_han', 'sum'),
    rev=('rev', 'sum'),
    size_ret=('size_ret', 'sum'),
    qual_ret=('qual_ret', 'sum'),
).reset_index(drop=True)
m['kbt_selling_price_usd'] = m['rev'] / np.maximum(1.0, m['don'])
# Chuẩn hóa 1 hệ quy chiếu giá duy nhất = giá SHEIN US (v3.2 — chống lệch Train-Serve)
import sys as _sys_sh
from pathlib import Path as _Path_sh
if str(_Path_sh(__file__).resolve().parent / 'Agent') not in _sys_sh.path:
    _sys_sh.path.insert(0, str(_Path_sh(__file__).resolve().parent / 'Agent'))
from shein_feature_enrichment import resolve_shein_reference_prices as _resolve_shein_prices
_shein_prices_arr, _n_shein_p_rep = _resolve_shein_prices(m['id'].tolist(), m['kbt_selling_price_usd'].tolist())
m['gia_ban_tb'] = _shein_prices_arr
print(f'[PriceRef v3.2] Đã thay giá đầu vào ML bằng giá SHEIN US cho {_n_shein_p_rep}/{len(m)} mẫu (38 mẫu thiếu fallback tạm giá cũ).')
m['don_rong'] = np.maximum(0.0, m['don'] - m['hoan'] - m['huy'])

# Trích xuất đặc trưng tiền bán hàng 100% có ở mọi mẫu thiết kế (chỉ từ `ten` + `gia_ban_tb`)
low = m['ten'].astype(str).str.lower()
m['danh_muc'] = 'Khác'
for lab, pat in reversed(CATEGORY):
    m.loc[low.str.contains(pat, regex=True, na=False), 'danh_muc'] = lab

flag_cols = []
for grp, d in MULTI.items():
    for lab, pat in d.items():
        col = f'{grp}::{lab}'
        m[col] = low.str.contains(pat, regex=True, na=False).astype(float)
        flag_cols.append(col)

m['thuong_hieu'] = m['ten'].map(brand_of)
m['khoang_gia'] = m['gia_ban_tb'].map(price_band)
m['mau_trong_ten'] = low.map(lambda t: next((c for c in COLORS if re.search(rf'\b{c}\b', t)), '(không ghi)'))
m['plus_size'] = low.str.contains(r'plus size|curvy|\bplus\b', regex=True, na=False).astype(float)
m['so_tu_ten'] = m['ten'].astype(str).str.split().str.len().astype(float)
m['so_mon'] = low.str.extract(r'(\d+)[- ]?(?:piece|pcs|pc\b)')[0].astype(float).fillna(1.0)
m['log_price'] = np.log1p(m['gia_ban_tb'])
m['n_flags'] = m[flag_cols].sum(axis=1)
m['clean_text'] = m['ten'].map(enrich_semantic_text)

# Thuộc tính chính (primary material & occasion) để tạo biến tương tác 2 chiều cho CatBoost
mat_cols = [c for c in flag_cols if c.startswith('Chất liệu::')]
dip_cols = [c for c in flag_cols if c.startswith('Dịp sử dụng::')]
m['main_mat'] = [next((c.split('::')[1] for c in mat_cols if m.loc[i, c] > 0), 'none') for i in range(len(m))]
m['main_dip'] = [next((c.split('::')[1] for c in dip_cols if m.loc[i, c] > 0), 'none') for i in range(len(m))]
m['dm_x_kg'] = m['danh_muc'] + ' | ' + m['khoang_gia']
m['dm_x_mat'] = m['danh_muc'] + ' | ' + m['main_mat']
m['dm_x_dip'] = m['danh_muc'] + ' | ' + m['main_dip']

# ---------------------------------------------------------------- 3. Định nghĩa nhãn thực tế mới: `Net Winner` vs `Bẫy hoàn cao` vs `Không nên bán`
glob_ret_all = float(m['hoan_du_han'].sum() / max(1.0, m['don_du_han'].sum()))
m['ret_eb_all'] = (m['hoan_du_han'] + 5.0 * glob_ret_all) / (m['don_du_han'] + 5.0)
m['actual_return_rate'] = np.where(m['don_du_han'] > 0, m['hoan_du_han'] / m['don_du_han'], np.nan)

# Net Winner: bán từ 3 đơn trở lên, đơn ròng giữ lại >= 2, và tỷ lệ hoàn làm mượt < 28%
m['y_hit3'] = (m['don'] >= 3).astype(int)
m['y_net_winner'] = ((m['don'] >= 3) & (m['don_rong'] >= 2) & (m['ret_eb_all'] < 0.28)).astype(int)
m['y_return_trap'] = ((m['don'] >= 3) & (m['y_net_winner'] == 0)).astype(int)

# Lợi nhuận ròng kỳ vọng thực tế (proxy: biên gộp 35% trên đơn ròng trừ phí xử lý/mất hàng 25% trên đơn hoàn)
m['net_profit_proxy'] = np.maximum(0.0, m['don_rong'] * m['kbt_selling_price_usd'] * 0.35 - m['hoan'] * m['kbt_selling_price_usd'] * 0.15)
m['class_3way'] = np.where(
    m['y_net_winner'] == 1, 'Net Winner (Bán tốt · Hoàn ổn)',
    np.where(m['y_return_trap'] == 1, 'Bẫy hoàn cao (Đơn ≥3 · Hoàn cao)', 'Không nên bán (1–2 đơn)')
)

# ---------------------------------------------------------------- 4. Chia 50 mẫu thiết kế Test (seed=2026, stratified theo 3 lớp, giữ bắt buộc #522987402), 933 mẫu Train (0% trùng tên!)
rng = np.random.default_rng(2026)
N = len(m)
N_TEST = 50
PINNED_TEST_IDS = {'522987402'}
strata = np.where(m['y_net_winner'] == 1, 2, np.where(m['y_return_trap'] == 1, 1, 0))
pinned_idx = np.where(m['id'].astype(str).isin(PINNED_TEST_IDS))[0]
test_parts = [pinned_idx] if len(pinned_idx) else []
rem = N_TEST
for sv in [2, 1, 0]:
    idx_s = np.where(strata == sv)[0]
    ks = rem if sv == 0 else int(round(N_TEST * len(idx_s) / N))
    rem -= ks
    pinned_in_s = np.intersect1d(idx_s, pinned_idx)
    need_s = max(0, ks - len(pinned_in_s))
    avail_s = np.setdiff1d(idx_s, pinned_idx)
    if need_s > 0:
        test_parts.append(rng.choice(avail_s, size=need_s, replace=False))
test_idx = np.sort(np.unique(np.concatenate(test_parts)))
is_test = np.zeros(N, dtype=bool)
is_test[test_idx] = True
train_idx = np.where(~is_test)[0]
m['is_test'] = is_test

tr = m.iloc[train_idx]
te = m.iloc[test_idx]
global_don_per_ma = float(tr['don'].mean())
global_net_per_ma = float(tr['don_rong'].mean())
global_nw_rate = float(tr['y_net_winner'].mean())
global_ret = float(tr['hoan_du_han'].sum() / max(1.0, tr['don_du_han'].sum()))
# Tính lại ret_eb trên Train hoàn toàn không nhìn Test
tr_ret_eb = (tr['hoan_du_han'].values + 5.0 * global_ret) / (tr['don_du_han'].values + 5.0)

print(f'Đã gộp {len(raw_m)} SKU ({n_dup_skus} SKU trùng, {n_conflict_clusters} cụm mâu thuẫn nhãn) -> {N} mẫu thiết kế gốc.')
print(f'Train: {len(tr)} (Net Winner: {int(tr.y_net_winner.sum())}, Bẫy hoàn: {int(tr.y_return_trap.sum())}) | '
      f'Test: {len(te)} (Net Winner: {int(te.y_net_winner.sum())}, Bẫy hoàn: {int(te.y_return_trap.sum())}, Tổng đơn ròng Test: {int(te.don_rong.sum())})')


# ================================================================
# MODULE 2 (TAB 1): CÔNG THỨC SẢN PHẨM ( TÍNH THEO ĐƠN RÒNG & NET WINNER )
# ================================================================
def build_formula_table(df_train):
    formulas = []
    base_net = float(df_train['don_rong'].mean())
    base_dpm = float(df_train['don'].mean())
    base_ret = float(df_train['hoan_du_han'].sum() / max(1.0, df_train['don_du_han'].sum()))

    def add_group(ftype, fname, sub_df):
        n = len(sub_df)
        if n < 7:
            return
        don_sum = int(sub_df['don'].sum())
        net_sum = float(sub_df['don_rong'].sum())
        dpm = don_sum / n
        net_pm = net_sum / n
        net_eb = (net_sum + 8.0 * base_net) / (n + 8.0)
        lift_net = net_eb / max(1e-9, base_net)
        nw_pct = float(sub_df['y_net_winner'].mean() * 100.0)
        ddh = float(sub_df['don_du_han'].sum())
        hdh = float(sub_df['hoan_du_han'].sum())
        ret_eb = (hdh + 12.0 * base_ret) / (ddh + 12.0)
        gia_tb = float((sub_df['don'] * sub_df['gia_ban_tb']).sum() / max(1, don_sum))
        raw_score = lift_net * max(0.2, 1.0 - 1.1 * ret_eb) * (0.85 + 0.15 * min(1.0, n / 20.0))
        formulas.append({
            'type': ftype,
            'name': fname,
            'n_train': int(n),
            'don_train': don_sum,
            'don_per_ma': round(dpm, 2),
            'net_per_ma': round(net_pm, 2),
            'lift': round(lift_net, 2),
            'hit5_pct': round(nw_pct, 1),  # % đạt Net Winner
            'ret_eb_pct': round(ret_eb * 100.0, 1),
            'gia_tb': round(gia_tb, 1),
            'raw_score': raw_score,
        })

    for (dm, kg), g in df_train.groupby(['danh_muc', 'khoang_gia']):
        add_group('Danh mục × Giá', f'{dm} · giá {kg}', g)
    for dm, g_dm in df_train.groupby('danh_muc'):
        if len(g_dm) < 10:
            continue
        for c in flag_cols:
            sub = g_dm[g_dm[c] > 0]
            if len(sub) >= 8:
                add_group('Danh mục × Thuộc tính', f"{dm} · {c.split('::')[1]}", sub)
    for th, g in df_train.groupby('thuong_hieu'):
        if th != '(không có)':
            add_group('Thương hiệu listing', f'Brand {th}', g)

    fdf = pd.DataFrame(formulas)
    s_min, s_max = float(fdf['raw_score'].quantile(0.02)), float(fdf['raw_score'].quantile(0.98))
    fdf['score'] = np.clip((fdf['raw_score'] - s_min) / max(1e-9, s_max - s_min) * 100.0, 0.0, 100.0).round(1)
    fdf['verdict'] = np.where(
        (fdf['lift'] >= 1.25) & (fdf['ret_eb_pct'] <= 26.5), 'Nên săn / Nên bán',
        np.where((fdf['lift'] <= 0.78) | (fdf['ret_eb_pct'] >= 31.0), 'Nên tránh', 'Trung tính')
    )
    return fdf.sort_values('score', ascending=False).reset_index(drop=True)


fdf = build_formula_table(tr)


def match_test_formulas(df_eval, fdf_train):
    good_set = set(fdf_train[fdf_train['verdict'] == 'Nên săn / Nên bán']['name'])
    bad_set = set(fdf_train[fdf_train['verdict'] == 'Nên tránh']['name'])
    score_map = dict(zip(fdf_train['name'], fdf_train['score']))
    buckets = []
    for _, r in df_eval.iterrows():
        cands = [f"{r['danh_muc']} · giá {r['khoang_gia']}"]
        if r['thuong_hieu'] != '(không có)':
            cands.append(f"Brand {r['thuong_hieu']}")
        for c in flag_cols:
            if r[c] > 0:
                cands.append(f"{r['danh_muc']} · {c.split('::')[1]}")
        scored = [(score_map[k], k) for k in cands if k in score_map]
        if not scored:
            buckets.append('Chưa khớp cụm')
        elif any(k in good_set for _, k in scored):
            buckets.append('Khớp công thức Nên bán')
        elif all(k in bad_set for _, k in scored):
            buckets.append('Chỉ khớp công thức Nên tránh')
        else:
            buckets.append('Trung tính')
    return buckets


te_val = te.copy()
te_val['formula_bucket'] = match_test_formulas(te, fdf)
formula_oos = []
for bname in ['Khớp công thức Nên bán', 'Trung tính', 'Chỉ khớp công thức Nên tránh', 'Chưa khớp cụm']:
    sub = te_val[te_val['formula_bucket'] == bname]
    if len(sub):
        formula_oos.append({
            'bucket': bname,
            'n_test': int(len(sub)),
            'don_test': int(sub['don'].sum()),
            'don_per_ma': round(float(sub['don_rong'].mean()), 2),
            'hit3_pct': round(float(sub['y_hit3'].mean() * 100.0), 1),
            'hit5_pct': round(float(sub['y_net_winner'].mean() * 100.0), 1),
        })

# ================================================================
# MODULE 1 (TAB 3): PHỄU 2 CHỐT (VETO GATE -> TWO-HEAD CATBOOST + GBDT + SEMANTIC RANKER)
# ================================================================
# --- CHỐT 1: HIGH-PRECISION VETO GATE (học hoàn toàn trên 883 mẫu Train) ---
veto_feats = {}
for kg in ['< 15', '15–25', '25–35', '35–45', '45–60', '60–80', '≥ 80']:
    if (tr['khoang_gia'] == kg).sum() >= 10:
        veto_feats[f'Giá {kg}'] = (m['khoang_gia'] == kg).values
veto_feats['Giá trung ($25–$45)'] = ((m['gia_ban_tb'] >= 25.0) & (m['gia_ban_tb'] < 45.0)).values
for dm, cnt in tr['danh_muc'].value_counts().items():
    if cnt >= 10:
        veto_feats[f'Danh mục {dm}'] = (m['danh_muc'] == dm).values
for th, cnt in tr['thuong_hieu'].value_counts().items():
    if th != '(không có)' and cnt >= 12:
        veto_feats[f'Brand {th}'] = (m['thuong_hieu'] == th).values
for c in flag_cols:
    if tr[c].sum() >= 12:
        veto_feats[c.split('::')[1]] = (m[c] > 0).values
veto_feats['Plus size'] = (m['plus_size'] > 0).values

vf_df = pd.DataFrame(veto_feats)
vf_names = list(vf_df.columns)
vf_tr = vf_df.iloc[train_idx].values
y_nw_tr = tr['y_net_winner'].values

veto_rules = []
# Luật 1 điều kiện siêu chắc chắn: >= 19 mẫu trên Train và 0 Net Winner
for j, fn in enumerate(vf_names):
    mk = vf_tr[:, j]
    n_c = int(mk.sum())
    if n_c >= 19:
        nw_c = int(y_nw_tr[mk].sum())
        if nw_c == 0:
            eb_r = (nw_c + 3.0 * global_nw_rate) / (n_c + 3.0)
            veto_rules.append((fn, vf_df.iloc[:, j].to_numpy(dtype=bool), n_c, nw_c, round(eb_r * 100, 1)))

# Luật 2 điều kiện siêu chắc chắn: >= 19 mẫu trên Train và 0 Net Winner (hoặc >= 45 mẫu mà <= 1 Net Winner)
freq_v = [j for j in range(len(vf_names)) if vf_tr[:, j].sum() >= 19]
for a_i in range(len(freq_v)):
    j1 = freq_v[a_i]
    for b_i in range(a_i + 1, len(freq_v)):
        j2 = freq_v[b_i]
        n1, n2 = vf_names[j1], vf_names[j2]
        if (n1.startswith('Danh mục') and n2.startswith('Danh mục')) or (n1.startswith('Giá') and n2.startswith('Giá')) or (n1.startswith('Brand') and n2.startswith('Brand')):
            continue
        mk_all = vf_df.iloc[:, j1].to_numpy(dtype=bool) & vf_df.iloc[:, j2].to_numpy(dtype=bool)
        mk_tr = mk_all[train_idx]
        n_c = int(mk_tr.sum())
        if n_c >= 19:
            nw_c = int(y_nw_tr[mk_tr].sum())
            if nw_c == 0 or (n_c >= 45 and nw_c <= 1):
                eb_r = (nw_c + 3.0 * global_nw_rate) / (n_c + 3.0)
                veto_rules.append((f'{n1} + {n2}', mk_all, n_c, nw_c, round(eb_r * 100, 1)))

veto_mask_all = np.zeros(N, dtype=bool)
veto_reasons = ['' for _ in range(N)]
for rname, rmask, n_c, nw_c, _ in sorted(veto_rules, key=lambda x: (x[3] / x[2], -x[2])):
    for idx_i in np.where(rmask)[0]:
        veto_mask_all[idx_i] = True
        if not veto_reasons[idx_i]:
            veto_reasons[idx_i] = f'Chặn: {rname} (Train {nw_c}/{n_c} Net Winner)'

te_vetoed = veto_mask_all[test_idx]
print(f'\n=== CHỐT 1 (VETO GATE): Tìm được {len(veto_rules)} luật chặn ===')
print(f'  Trên 100 mẫu Test: chặn {int(te_vetoed.sum())} mẫu -> trong đó đúng {int((te.y_net_winner.values[te_vetoed] == 0).sum())}/{int(te_vetoed.sum())} KHÔNG phải Net Winner '
      f'(độ chính xác loại trừ {(te.y_net_winner.values[te_vetoed] == 0).mean()*100:.1f}%)!')

# --- CHỐT 2: MULTI-GRANULAR SEMANTIC (WORD + CHAR N-GRAM) + CATBOOST + HIST-GBDT ---
# Word (1-2 gram) + Char_wb (3-5 gram) trên `clean_text` (đã gom cụm đồng nghĩa thời trang)
tf_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=1400, stop_words='english', sublinear_tf=True)
tf_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_features=1800, sublinear_tf=True)

Xw_tr = tf_word.fit_transform(m.iloc[train_idx]['clean_text'])
Xw_all = tf_word.transform(m['clean_text'])
Xc_tr = tf_char.fit_transform(m.iloc[train_idx]['clean_text'])
Xc_all = tf_char.transform(m['clean_text'])

from scipy.sparse import hstack as sp_hstack
X_text_tr = sp_hstack([Xw_tr, Xc_tr]).tocsr()
X_text_all = sp_hstack([Xw_all, Xc_all]).tocsr()

svd = TruncatedSVD(n_components=24, random_state=42)
svd.fit(X_text_tr)
X_svd_all = svd.transform(X_text_all)

# Cosine similarity KNN (K=15) kết hợp độ gần giá trong cùng phân khúc
S_all_tr = (Xw_all @ Xw_tr.T).toarray() * 0.65 + (Xc_all @ Xc_tr.T).toarray() * 0.35
lp = m['log_price'].values
price_sim = np.exp(-0.35 * np.abs(lp[:, None] - lp[train_idx][None, :]))
dm_arr_all = m['danh_muc'].to_numpy(dtype=object)
dm_arr_tr = m.iloc[train_idx]['danh_muc'].to_numpy(dtype=object)
same_dm = (dm_arr_all[:, None] == dm_arr_tr[None, :]).astype(float)
S_comb = S_all_tr * (0.70 + 0.20 * price_sim + 0.10 * same_dm)

K_NN = 15
# Mục tiêu đơn ròng có phạt bẫy hoàn cao
y_tr_prof_log = np.log1p(tr['don_rong'].values * np.where(tr_ret_eb < 0.30, 1.0, 0.25))
y_tr_nw = tr['y_net_winner'].values.astype(float)
y_tr_ddh = tr['don_du_han'].values.astype(float)
y_tr_hdh = tr['hoan_du_han'].values.astype(float)
tr_ids = tr['id'].values
tr_net_dons = tr['don_rong'].values.astype(int)
train_pos = {int(orig_i): pos for pos, orig_i in enumerate(train_idx)}

knn_net_logdon = np.zeros(N)
knn_nw_prob = np.zeros(N)
knn_ret_eb = np.zeros(N)
knn_sim = np.zeros(N)
knn_top2 = []

for i in range(N):
    sims = S_comb[i].copy()
    if i in train_pos:
        sims[train_pos[i]] = -1.0
    tk = np.argpartition(-sims, K_NN)[:K_NN]
    tk = tk[np.argsort(-sims[tk])]
    w = np.maximum(sims[tk], 0.0)
    ws = float(w.sum())
    if ws > 1e-9:
        knn_net_logdon[i] = float((w * y_tr_prof_log[tk]).sum() / ws)
        knn_nw_prob[i] = float((w * y_tr_nw[tk]).sum() / ws)
        knn_ret_eb[i] = float(((w * y_tr_hdh[tk]).sum() + 4.0 * global_ret) / ((w * y_tr_ddh[tk]).sum() + 4.0))
        knn_sim[i] = float(w[0])
    else:
        knn_net_logdon[i] = float(y_tr_prof_log.mean())
        knn_nw_prob[i] = global_nw_rate
        knn_ret_eb[i] = global_ret
    knn_top2.append([{'id': str(tr_ids[p]), 'don': int(tr_net_dons[p]), 'sim': round(float(sims[p]), 2)} for p in tk[:2] if sims[p] > 0.08])

# Giá tương đối & Z-score giá trong từng Danh mục (fit chỉ trên Train)
cat_med_p = tr.groupby('danh_muc')['gia_ban_tb'].median().to_dict()
cat_mean_p = tr.groupby('danh_muc')['log_price'].mean().to_dict()
cat_std_p = tr.groupby('danh_muc')['log_price'].std().fillna(0.4).replace(0, 0.4).to_dict()
glob_med_p = float(tr['gia_ban_tb'].median())
glob_mean_lp = float(tr['log_price'].mean())

price_rel_cat = np.array([p / max(1.0, cat_med_p.get(dm, glob_med_p)) for p, dm in zip(m['gia_ban_tb'], m['danh_muc'])])
price_z_cat = np.array([(lp_i - cat_mean_p.get(dm, glob_mean_lp)) / max(0.15, cat_std_p.get(dm, 0.4)) for lp_i, dm in zip(m['log_price'], m['danh_muc'])])

# 5-fold Cross-Validation trên Train: vừa tạo OOF Semantic Ridge scores, vừa huấn luyện CatBoost + HistGBDT
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
ridge_net_oof = np.zeros(N)
ridge_ret_oof = np.zeros(N)
brand_oof_net = np.full(N, global_net_per_ma, dtype=float)
dmkg_oof_nw = np.full(N, global_nw_rate, dtype=float)

ridge_net_te = np.zeros(len(test_idx))
ridge_ret_te = np.zeros(len(test_idx))

for f_tr, f_va in skf.split(train_idx, tr['y_net_winner']):
    tr_i = train_idx[f_tr]
    va_i = train_idx[f_va]

    # Supervised Semantic Ridge trên Word+Char TF-IDF
    rg_n = Ridge(alpha=6.0, random_state=42)
    rg_n.fit(X_text_all[tr_i], y_tr_prof_log[f_tr])
    ridge_net_oof[va_i] = rg_n.predict(X_text_all[va_i])
    ridge_net_te += rg_n.predict(X_text_all[test_idx]) / 5.0

    rg_r = Ridge(alpha=10.0, random_state=42)
    rg_r.fit(X_text_all[tr_i], tr_ret_eb[f_tr])
    ridge_ret_oof[va_i] = rg_r.predict(X_text_all[va_i])
    ridge_ret_te += rg_r.predict(X_text_all[test_idx]) / 5.0

    # OOF Empirical Bayes cho Brand & Danh mục × Khoảng giá
    sub_tr = m.iloc[tr_i]
    b_mean = float(sub_tr['don_rong'].mean())
    bmap = {th: (g['don_rong'].sum() + 8.0 * b_mean) / (len(g) + 8.0) for th, g in sub_tr.groupby('thuong_hieu')}
    brand_oof_net[va_i] = [bmap.get(th, b_mean) for th in m.iloc[va_i]['thuong_hieu']]

    nw_mean = float(sub_tr['y_net_winner'].mean())
    dkmap = {dk: (g['y_net_winner'].sum() + 8.0 * nw_mean) / (len(g) + 8.0) for dk, g in sub_tr.groupby('dm_x_kg')}
    dmkg_oof_nw[va_i] = [dkmap.get(dk, nw_mean) for dk in m.iloc[va_i]['dm_x_kg']]

ridge_net_oof[test_idx] = ridge_net_te
ridge_ret_oof[test_idx] = ridge_ret_te
bmap_full = {th: (g['don_rong'].sum() + 8.0 * global_net_per_ma) / (len(g) + 8.0) for th, g in tr.groupby('thuong_hieu')}
brand_oof_net[test_idx] = [bmap_full.get(th, global_net_per_ma) for th in te['thuong_hieu']]
dkmap_full = {dk: (g['y_net_winner'].sum() + 8.0 * global_nw_rate) / (len(g) + 8.0) for dk, g in tr.groupby('dm_x_kg')}
dmkg_oof_nw[test_idx] = [dkmap_full.get(dk, global_nw_rate) for dk in te['dm_x_kg']]

# Bảng đặc trưng 100% TIỀN BÁN HÀNG (KHÔNG has_shop, KHÔNG sku_count, KHÔNG lượt bán!)
X_tab = pd.DataFrame({
    'danh_muc': m['danh_muc'].astype(str),
    'khoang_gia': m['khoang_gia'].astype(str),
    'thuong_hieu': m['thuong_hieu'].astype(str),
    'mau_trong_ten': m['mau_trong_ten'].astype(str),
    'dm_x_kg': m['dm_x_kg'].astype(str),
    'dm_x_mat': m['dm_x_mat'].astype(str),
    'dm_x_dip': m['dm_x_dip'].astype(str),
    'clean_text': m['clean_text'].astype(str),
    'gia_ban_tb': m['gia_ban_tb'].values,
    'log_price': m['log_price'].values,
    'price_rel_cat': price_rel_cat,
    'price_z_cat': price_z_cat,
    'so_tu_ten': m['so_tu_ten'].values,
    'plus_size': m['plus_size'].values,
    'so_mon': m['so_mon'].values,
    'n_flags': m['n_flags'].values,
    'veto_flag': veto_mask_all.astype(float),
    'brand_eb_net': brand_oof_net,
    'dmkg_eb_nw': dmkg_oof_nw,
    'ridge_net_text': ridge_net_oof,
    'ridge_ret_text': ridge_ret_oof,
    'knn_net_logdon': knn_net_logdon,
    'knn_nw_prob': knn_nw_prob,
    'knn_ret_eb': knn_ret_eb,
    'knn_sim': knn_sim,
})
for c in flag_cols:
    X_tab[c] = m[c].values
for j in range(X_svd_all.shape[1]):
    X_tab[f'svd_{j}'] = X_svd_all[:, j]

# Visual ML (14 cols) + Pre-Sale SHEIN Catalog Metadata (5 cols) — v3.1 (0% leakage, Missingness-Safe NaN)
from pathlib import Path as _Path
_agent_dir_str = str(_Path(__file__).resolve().parent / 'Agent')
if _agent_dir_str not in sys.path:
    sys.path.insert(0, _agent_dir_str)
try:
    from shein_feature_enrichment import SHEIN_PRESALE_COLS, build_shein_presale_feature_frame
    _shein_df = build_shein_presale_feature_frame(m['id'].astype(str).tolist(), m['gia_ban_tb'].to_numpy(dtype=float))
    for _sc in SHEIN_PRESALE_COLS:
        X_tab[_sc] = _shein_df[_sc].to_numpy(dtype=float)
except Exception:
    pass

try:
    from visual_feature_extractor import (
        ALL_VISUAL_FEATURE_COLS,
        build_visual_feature_table,
        compute_train_only_visual_similarity,
        should_enable_visual_ml,
    )
    _vis_df, _vis_embs = build_visual_feature_table(m['id'].astype(str).tolist(), use_clip=False, persist_cache=False)
    _train_mask_vis = np.zeros(len(m), dtype=bool)
    _train_mask_vis[train_idx] = True
    _train_img_cnt = int((_vis_df['has_image'].to_numpy(dtype=int) * _train_mask_vis).sum())
    if should_enable_visual_ml(_train_img_cnt):
        _sim_df = compute_train_only_visual_similarity(
            ma_shein_series=m['id'].astype(str).tolist(),
            embeddings=_vis_embs,
            train_mask=_train_mask_vis,
            y_train_binary=m['y_net_winner'].to_numpy(dtype=float),
        )
        for _vc in ALL_VISUAL_FEATURE_COLS:
            if _vc in _sim_df.columns:
                X_tab[_vc] = _sim_df[_vc].to_numpy(dtype=float)
            elif _vc in _vis_df.columns:
                X_tab[_vc] = _vis_df[_vc].to_numpy(dtype=float)
        print(f"  [VisualML] Enabled! train_images={_train_img_cnt}/{int(_train_mask_vis.sum())} | added {len(ALL_VISUAL_FEATURE_COLS)} visual cols")
except Exception as _ve:
    print(f"  [VisualML] Skipped: {_ve}")

cb_cat_cols = ['danh_muc', 'khoang_gia', 'thuong_hieu', 'mau_trong_ten', 'dm_x_kg', 'dm_x_mat', 'dm_x_dip']
cb_text_cols = ['clean_text']

# Bản dành cho HistGBDT (bỏ cột text, đổi cat sang dtype category)
X_hgb = X_tab.drop(columns=['clean_text', 'dm_x_mat', 'dm_x_dip']).copy()
for cc in ['danh_muc', 'khoang_gia', 'thuong_hieu', 'mau_trong_ten', 'dm_x_kg']:
    X_hgb[cc] = X_hgb[cc].astype('category')

# Tạo ma trận luật kết hợp 1-2 điều kiện (học trên Train) để chạy RuleFit Linear Ranker song song với CatBoost
rf_masks = [vf_df.to_numpy(dtype=float)]
for a_i in range(len(freq_v)):
    j1 = freq_v[a_i]
    for b_i in range(a_i + 1, len(freq_v)):
        j2 = freq_v[b_i]
        mk_all = vf_df.iloc[:, j1].to_numpy(dtype=bool) & vf_df.iloc[:, j2].to_numpy(dtype=bool)
        n_c = int(mk_all[train_idx].sum())
        if n_c >= 10:
            eb_r = (y_nw_tr[mk_all[train_idx]].sum() + 8.0 * global_nw_rate) / (n_c + 8.0)
            if eb_r / global_nw_rate >= 1.25 or eb_r / global_nw_rate <= 0.78:
                rf_masks.append(mk_all[:, None].astype(float))
X_rf_mat = np.hstack(rf_masks)

oof_cb_cls = np.zeros(len(train_idx))
oof_cb_reg = np.zeros(len(train_idx))
oof_cb_ret = np.zeros(len(train_idx))
oof_rf_cls = np.zeros(len(train_idx))

te_cb_cls = np.zeros(len(test_idx))
te_cb_reg = np.zeros(len(test_idx))
te_cb_ret = np.zeros(len(test_idx))
te_rf_cls = np.zeros(len(test_idx))

# Mốc so sánh: Mô hình GBDT 1 tầng CŨ (không Veto, không CatBoost, không lọc bẫy hoàn — chỉ học y_hit3 thô)
oof_old_1stage = np.zeros(len(train_idx))
te_old_1stage = np.zeros(len(test_idx))
old_drop_cols = ['veto_flag', 'ridge_net_text', 'ridge_ret_text', 'dmkg_eb_nw', 'price_z_cat']
X_hgb_old = X_hgb.drop(columns=old_drop_cols)

for fold, (f_tr, f_va) in enumerate(skf.split(train_idx, tr['y_net_winner'])):
    tr_i = train_idx[f_tr]
    va_i = train_idx[f_va]

    # Chỉ học bộ Ranker trên các mẫu KHÔNG bị Chốt 1 Veto (giúp Ranker tập trung phân biệt vùng tiềm năng!)
    non_veto = ~veto_mask_all[tr_i]
    tr_nv = tr_i[non_veto]
    y_nv = m.iloc[tr_nv]['y_net_winner'].values
    y_reg_nv = np.log1p(m.iloc[tr_nv]['don_rong'].values * np.where(m.iloc[tr_nv]['ret_eb_all'].values < 0.30, 1.0, 0.20))

    # 1) CatBoost Classifier (Net Winner, native cat + native text)
    cb_c = CatBoostClassifier(
        iterations=320, learning_rate=0.035, depth=5, l2_leaf_reg=8.0,
        auto_class_weights='SqrtBalanced', cat_features=cb_cat_cols, text_features=cb_text_cols,
        random_seed=42 + fold, verbose=0
    )
    cb_c.fit(X_tab.iloc[tr_nv], y_nv)
    oof_cb_cls[f_va] = cb_c.predict_proba(X_tab.iloc[va_i])[:, 1]
    te_cb_cls += cb_c.predict_proba(X_tab.iloc[test_idx])[:, 1] / 5.0

    # 2) CatBoost Regressor (Expected Net Profitable Log-Orders)
    cb_r = CatBoostRegressor(
        iterations=320, learning_rate=0.035, depth=5, l2_leaf_reg=8.0,
        cat_features=cb_cat_cols, text_features=cb_text_cols,
        random_seed=142 + fold, verbose=0
    )
    cb_r.fit(X_tab.iloc[tr_nv], y_reg_nv)
    oof_cb_reg[f_va] = cb_r.predict(X_tab.iloc[va_i])
    te_cb_reg += cb_r.predict(X_tab.iloc[test_idx]) / 5.0

    # 3) Head B: CatBoost Return-Risk Predictor (dự đoán tỷ lệ hoàn làm mượt trên toàn bộ f_tr)
    cb_ret = CatBoostRegressor(
        iterations=240, learning_rate=0.035, depth=4, l2_leaf_reg=10.0,
        cat_features=cb_cat_cols, text_features=cb_text_cols,
        random_seed=242 + fold, verbose=0
    )
    cb_ret.fit(X_tab.iloc[tr_i], tr_ret_eb[f_tr])
    oof_cb_ret[f_va] = np.clip(cb_ret.predict(X_tab.iloc[va_i]), 0.05, 0.70)
    te_cb_ret += np.clip(cb_ret.predict(X_tab.iloc[test_idx]), 0.05, 0.70) / 5.0

    # 4) RuleFit L2-Logistic Classifier trên ma trận tổ hợp luật 1-2 điều kiện
    rf_c = LogisticRegression(C=0.12, class_weight='balanced', max_iter=500, random_state=42 + fold)
    rf_c.fit(X_rf_mat[tr_i], m.iloc[tr_i]['y_net_winner'].values)
    oof_rf_cls[f_va] = rf_c.predict_proba(X_rf_mat[va_i])[:, 1]
    te_rf_cls += rf_c.predict_proba(X_rf_mat[test_idx])[:, 1] / 5.0

    # --- Mốc đối chiếu: Single-stage GBDT kiểu cũ (học y_hit3 thô, không Veto, không lọc hoàn) ---
    old_g = HistGradientBoostingClassifier(
        learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=18, l2_regularization=5.0,
        max_iter=160, categorical_features=['danh_muc', 'khoang_gia', 'thuong_hieu', 'mau_trong_ten', 'dm_x_kg'],
        random_state=42 + fold
    )
    y_old = m.iloc[tr_i]['y_hit3'].values
    old_g.fit(X_hgb_old.iloc[tr_i], y_old)
    oof_old_1stage[f_va] = old_g.predict_proba(X_hgb_old.iloc[va_i])[:, 1]
    te_old_1stage += old_g.predict_proba(X_hgb_old.iloc[test_idx])[:, 1] / 5.0


def norm01(v, ref):
    lo, hi = float(np.quantile(ref, 0.02)), float(np.quantile(ref, 0.98))
    return np.clip((v - lo) / max(1e-9, hi - lo), 0.0, 1.0)


# Kết hợp Head A (CatBoost + RuleFit) × Head B (An toàn hoàn) × Chốt 1 (Veto Penalty)
oof_head_a = 0.35 * norm01(oof_cb_cls, oof_cb_cls) + 0.25 * norm01(oof_cb_reg, oof_cb_reg) + 0.40 * norm01(oof_rf_cls, oof_rf_cls)
te_head_a = 0.35 * norm01(te_cb_cls, oof_cb_cls) + 0.25 * norm01(te_cb_reg, oof_cb_reg) + 0.40 * norm01(te_rf_cls, oof_rf_cls)

oof_ret_est = 0.70 * oof_cb_ret + 0.30 * np.clip(ridge_ret_oof[train_idx], 0.05, 0.70)
te_ret_est = 0.70 * te_cb_ret + 0.30 * np.clip(ridge_ret_oof[test_idx], 0.05, 0.70)

oof_cascade_raw = oof_head_a * np.clip(1.0 - 0.75 * oof_ret_est, 0.30, 1.0) * np.where(veto_mask_all[train_idx], 0.18, 1.0)
te_cascade_raw = te_head_a * np.clip(1.0 - 0.75 * te_ret_est, 0.30, 1.0) * np.where(veto_mask_all[test_idx], 0.18, 1.0)

v2_raw_unclipped = np.zeros(N)
v2_raw_unclipped[train_idx] = oof_cascade_raw
v2_raw_unclipped[test_idx] = te_cascade_raw

v2_score_100 = np.zeros(N)
v2_score_100[train_idx] = norm01(oof_cascade_raw, oof_cascade_raw) * 100.0
v2_score_100[test_idx] = norm01(te_cascade_raw, oof_cascade_raw) * 100.0

pred_ret_pct_all = np.zeros(N)
pred_ret_pct_all[train_idx] = np.round(oof_ret_est * 100.0, 1)
pred_ret_pct_all[test_idx] = np.round(te_ret_est * 100.0, 1)

# Dự báo tỷ trọng hoàn do lệch size vs lỗi chất lượng/shop (chỉ học trên các mẫu Train có đơn hoàn > 0)
glob_size_share = float(tr['size_ret'].sum() / max(1.0, tr['size_ret'].sum() + tr['qual_ret'].sum()))
tr_has_reason = (tr['size_ret'] + tr['qual_ret']) > 0
tr_reason_idx = train_idx[tr_has_reason.to_numpy(dtype=bool)]
y_size_share_tr = (m.iloc[tr_reason_idx]['size_ret'] + 1.5 * glob_size_share) / (m.iloc[tr_reason_idx]['size_ret'] + m.iloc[tr_reason_idx]['qual_ret'] + 1.5)
rg_size = Ridge(alpha=12.0, random_state=42)
rg_size.fit(X_text_all[tr_reason_idx], y_size_share_tr.values)
pred_size_share_all = np.clip(rg_size.predict(X_text_all), 0.05, 0.90) * 100.0

# Baseline category × price (đơn ròng EB trên Train)
base_ck = tr.groupby(['danh_muc', 'khoang_gia'])['don_rong'].apply(lambda s: (s.sum() + 8.0 * global_net_per_ma) / (len(s) + 8.0)).to_dict()
base_score = np.array([base_ck.get((dm, kg), global_net_per_ma) for dm, kg in zip(m['danh_muc'], m['khoang_gia'])])

old_1stage_all = np.zeros(N)
old_1stage_all[train_idx] = norm01(oof_old_1stage, oof_old_1stage) * 100.0
old_1stage_all[test_idx] = norm01(te_old_1stage, oof_old_1stage) * 100.0


def eval_coldstart_v2(df_te, scores):
    order = np.argsort(-scores)
    tot_net = float(df_te['don_rong'].sum())
    tot_gross = int(df_te['don'].sum())
    tot_prof = float(df_te['net_profit_proxy'].sum())
    nets = df_te['don_rong'].values
    dons = df_te['don'].values
    profs = df_te['net_profit_proxy'].values
    y_nw = df_te['y_net_winner'].values
    y_trap = df_te['y_return_trap'].values
    y_h3 = df_te['y_hit3'].values

    def topk(k):
        idx = order[:k]
        net_k = int(round(nets[idx].sum()))
        gross_k = int(dons[idx].sum())
        prof_k = float(profs[idx].sum())
        nw_k = int(y_nw[idx].sum())
        trap_k = int(y_trap[idx].sum())
        h3_k = int(y_h3[idx].sum())
        return {
            'k': k,
            'net_orders_captured': net_k,
            'net_orders_share_pct': round(net_k / max(1.0, tot_net) * 100.0, 1),
            'net_orders_lift': round((net_k / k) / (tot_net / len(df_te)), 2),
            'profit_share_pct': round(prof_k / max(1.0, tot_prof) * 100.0, 1),
            'profit_lift': round((prof_k / k) / (tot_prof / len(df_te)), 2),
            'orders_captured': gross_k,
            'orders_share_pct': round(gross_k / max(1, tot_gross) * 100.0, 1),
            'orders_lift': round((gross_k / k) / (tot_gross / len(df_te)), 2),
            'nw_count': nw_k,
            'nw_pct': round(nw_k / k * 100.0, 1),
            'nw_lift': round((nw_k / k) / max(1e-9, y_nw.mean()), 2),
            'trap_count': trap_k,
            'hit3_count': h3_k,
            'hit3_pct': round(h3_k / k * 100.0, 1),
            'hit5_count': nw_k,  # tương thích key cũ trên UI
            'hit5_pct': round(nw_k / k * 100.0, 1),
        }

    return {
        'roc_auc_net_winner': round(float(roc_auc_score(y_nw, scores)), 3),
        'roc_auc_hit3': round(float(roc_auc_score(y_h3, scores)), 3),
        'roc_auc_hit5': round(float(roc_auc_score(y_nw, scores)), 3),
        'spearman_net_orders': round(spearman_corr(nets, scores), 3),
        'spearman_orders': round(spearman_corr(nets, scores), 3),
        'top10': topk(10),
        'top15': topk(15),
        'top20': topk(20),
    }


cs_base = eval_coldstart_v2(te, base_score[test_idx])
cs_old1 = eval_coldstart_v2(te, old_1stage_all[test_idx])
cs_v2 = eval_coldstart_v2(te, v2_score_100[test_idx])

print('\n=== SO SÁNH TRÊN 100 MẪU THIẾT KẾ TEST (100% KHÔNG LEAK HAS_SHOP, 0% TRÙNG TÊN) ===')
print('1. Baseline (Danh mục × Giá):', cs_base)
print('2. GBDT 1 tầng kiểu cũ (không Veto, học don>=3 thô):', cs_old1)
print('3. V2 Phễu 2 Chốt (Veto + CatBoost/GBDT Net Winner):', cs_v2)

# Feature importance từ CatBoost full non-veto Train
cb_fi_model = CatBoostClassifier(
    iterations=300, learning_rate=0.035, depth=5, l2_leaf_reg=8.0,
    auto_class_weights='SqrtBalanced', cat_features=cb_cat_cols, text_features=cb_text_cols,
    random_seed=42, verbose=0
)
tr_nv_all = train_idx[~veto_mask_all[train_idx]]
cb_fi_model.fit(X_tab.iloc[tr_nv_all], m.iloc[tr_nv_all]['y_net_winner'].values)
fi_pairs = sorted(zip(X_tab.columns, cb_fi_model.get_feature_importance()), key=lambda x: -x[1])[:12]
top_features = [{'feature': k.replace('::', ': '), 'importance': round(float(v), 1)} for k, v in fi_pairs]

# ================================================================
# MODULE 3 (TAB 2): TIME-SPLIT BACKTEST & BẢNG HÀNH ĐỘNG MÃ ĐANG BÁN
# ================================================================
bt = bt_df.copy()
bt['id'] = bt['ma'].astype(str).str.replace(r'\.0$', '', regex=True)
bt['moc_dt'] = pd.to_datetime(bt['moc'])
bt['month'] = bt['moc_dt'].dt.month.astype(float)
bt['hoan_rate_prev'] = bt['hoan'] / np.maximum(1.0, bt['don'])
bt['huy_rate_prev'] = bt['huy'] / np.maximum(1.0, bt['don'])
bt['log_don_prev'] = np.log1p(bt['don'])

# Ghép từ raw_m cho các mã đang bán
raw_low = raw_m['ten'].astype(str).str.lower()
raw_m['danh_muc'] = 'Khác'
for lab, pat in reversed(CATEGORY):
    raw_m.loc[raw_low.str.contains(pat, regex=True, na=False), 'danh_muc'] = lab

meta_5c = raw_m[['id', 'ten', 'danh_muc', 'gia_ban_tb']].drop_duplicates('id')
bt = bt.merge(meta_5c, on='id', how='left')
bt['danh_muc'] = bt['danh_muc'].fillna('Khác').astype('category')
bt['gia_ban_tb'] = pd.to_numeric(bt['gia_ban_tb'], errors='coerce').fillna(bt['gia_ban_tb'].median())

bt_tr_mask = bt['moc_dt'] <= pd.Timestamp('2026-09-21')
bt_te_mask = ~bt_tr_mask

# Forward-Looking Time Analysis (Tầng A — as_of-strict, t_target = moc + 16d)
try:
    from time_features import compute_target_window_features, compute_holiday_lead_features
    _tw_rows = [compute_target_window_features(d_s, lead_time_days=16) for d_s in bt['moc_dt'].dt.strftime('%Y-%m-%d')]
    _hl_rows = [
        compute_holiday_lead_features(str(t_s or ''), str(c_s or ''), as_of=d_s, lead_time_days=16)
        for t_s, c_s, d_s in zip(bt['ten'].fillna(''), bt['danh_muc'].astype(str), bt['moc_dt'].dt.strftime('%Y-%m-%d'))
    ]
    bt['target_week_sin'] = [r['target_week_sin'] for r in _tw_rows]
    bt['target_week_cos'] = [r['target_week_cos'] for r in _tw_rows]
    bt['days_to_next_major_holiday'] = [float(r['days_to_next_major_holiday']) for r in _hl_rows]
    bt['sell_window_remaining_days'] = [float(r['sell_window_remaining_days']) for r in _hl_rows]
    bt['lead_time_decay_factor'] = [float(r['lead_time_decay_factor']) for r in _hl_rows]
    _bt_time_extra = [
        'target_week_sin', 'target_week_cos',
        'days_to_next_major_holiday', 'sell_window_remaining_days', 'lead_time_decay_factor',
    ]
except Exception:
    _bt_time_extra = []

bt_feats = ['don', 'log_don_prev', 'hoan', 'huy', 'hoan_rate_prev', 'huy_rate_prev',
            'prior', 'month', 'gia_ban_tb', 'danh_muc', 'reviewNum', 'diem_shein_bayes', 'log_mallSold', 'shop_tuoi_nam'] + _bt_time_extra
X_bt = bt[bt_feats].copy()
for c in ['reviewNum', 'diem_shein_bayes', 'log_mallSold', 'shop_tuoi_nam']:
    X_bt[c] = pd.to_numeric(X_bt[c], errors='coerce').fillna(-1.0)

lgb_bt_don = HistGradientBoostingRegressor(
    learning_rate=0.04, max_leaf_nodes=7, min_samples_leaf=8,
    l2_regularization=5.0, max_iter=120, categorical_features=['danh_muc'], random_state=42
)
lgb_bt_don.fit(X_bt[bt_tr_mask], np.log1p(bt.loc[bt_tr_mask, 'don_sau'].values))
bt_pred_don = np.expm1(lgb_bt_don.predict(X_bt[bt_te_mask]))
bt_act_don = bt.loc[bt_te_mask, 'don_sau'].values
bt_naive_don = bt.loc[bt_te_mask, 'don'].values

lgb_bt_ret = HistGradientBoostingRegressor(
    learning_rate=0.04, max_leaf_nodes=7, min_samples_leaf=8,
    l2_regularization=5.0, max_iter=120, categorical_features=['danh_muc'], random_state=42
)
lgb_bt_ret.fit(X_bt[bt_tr_mask], bt.loc[bt_tr_mask, 'thuc_te_sau'].values)
bt_pred_ret = np.clip(lgb_bt_ret.predict(X_bt[bt_te_mask]), 0.0, 1.0)
bt_act_ret = bt.loc[bt_te_mask, 'thuc_te_sau'].values
bt_naive_ret = bt.loc[bt_te_mask, 'hoan_rate_prev'].values

k_bt = max(1, int(round(0.20 * len(bt_act_don))))
top_lgb_don = float(bt_act_don[np.argsort(-bt_pred_don)[:k_bt]].mean())
top_naive_don = float(bt_act_don[np.argsort(-bt_naive_don)[:k_bt]].mean())
avg_bt_don = float(bt_act_don.mean())
y_bt_hi_ret = (bt_act_ret >= 0.20).astype(int)
bt_ret_auc_lgb = round(float(roc_auc_score(y_bt_hi_ret, bt_pred_ret)), 3) if y_bt_hi_ret.sum() > 0 else None
bt_ret_auc_naive = round(float(roc_auc_score(y_bt_hi_ret, bt_naive_ret)), 3) if y_bt_hi_ret.sum() > 0 else None

time_split_metrics = {
    'train_rows': int(bt_tr_mask.sum()),
    'test_rows': int(bt_te_mask.sum()),
    'train_period': f"{bt.loc[bt_tr_mask, 'moc'].min()} → {bt.loc[bt_tr_mask, 'moc'].max()}",
    'test_period': f"{bt.loc[bt_te_mask, 'moc'].min()} → {bt.loc[bt_te_mask, 'moc'].max()}",
    'demand_lgb_mae': round(float(mean_absolute_error(bt_act_don, bt_pred_don)), 2),
    'demand_naive_mae': round(float(mean_absolute_error(bt_act_don, bt_naive_don)), 2),
    'demand_lgb_spearman': round(spearman_corr(bt_act_don, bt_pred_don), 3),
    'demand_naive_spearman': round(spearman_corr(bt_act_don, bt_naive_don), 3),
    'demand_top20_lgb': round(top_lgb_don, 1),
    'demand_top20_naive': round(top_naive_don, 1),
    'demand_avg_test': round(avg_bt_don, 1),
    'return_lgb_mae_pp': round(float(mean_absolute_error(bt_act_ret, bt_pred_ret) * 100.0), 1),
    'return_naive_mae_pp': round(float(mean_absolute_error(bt_act_ret, bt_naive_ret) * 100.0), 1),
    'return_lgb_auc20': bt_ret_auc_lgb,
    'return_naive_auc20': bt_ret_auc_naive,
}

bt_test_rows = []
for idx_r, p_don, p_ret in zip(bt[bt_te_mask].index, bt_pred_don, bt_pred_ret):
    r = bt.loc[idx_r]
    bt_test_rows.append({
        'id': str(r['id']),
        'ten': str(r['ten']) if pd.notna(r['ten']) else f"Mã {r['id']}",
        'moc': str(r['moc'])[:10],
        'don_prev': int(r['don']),
        'hoan_prev_pct': round(float(r['hoan_rate_prev'] * 100.0), 1),
        'pred_don_sau': round(float(p_don), 1),
        'actual_don_sau': int(r['don_sau']),
        'pred_ret_sau_pct': round(float(p_ret * 100.0), 1),
        'actual_ret_sau_pct': round(float(r['thuc_te_sau'] * 100.0), 1),
    })

# Bảng hành động cho các mã ĐANG BÁN (ở đây được phép dùng hợp lệ shop, cảnh báo sớm, lịch sử hoàn!)
mall = {}
for s in ('Sổ đối chiếu', '3. Lệch SHEIN vs khách', 'Độ tin review SHEIN', 'Shop thay thế', '2. Cảnh báo sớm'):
    df_s = xl.get(s)
    if df_s is not None and 'mall_id' in df_s.columns and 'ma_shein' in df_s.columns:
        for a, b in zip(df_s['ma_shein'], df_s['mall_id']):
            if pd.notna(b):
                mall.setdefault(str(a).replace('.0', ''), str(int(b)))
act_df = raw_m.copy()
act_df['mall_id'] = act_df['id'].map(mall)
shop_s = xl['Điểm shop SHEIN'][['mall_id', 'diem', 'hang']].copy()
shop_s['mall_id'] = shop_s['mall_id'].astype(str).str.replace(r'\.0$', '', regex=True)
act_df = act_df.merge(shop_s.rename(columns={'hang': 'hang_shop'}), on='mall_id', how='left')
lech_s = xl['3. Lệch SHEIN vs khách'][['ma_shein', 'nhom']].drop_duplicates('ma_shein').copy()
lech_s['id'] = lech_s['ma_shein'].astype(str).str.replace(r'\.0$', '', regex=True)
act_df = act_df.merge(lech_s[['id', 'nhom']], on='id', how='left')
canh_s = xl['2. Cảnh báo sớm'][['ma_shein', 'muc']].drop_duplicates('ma_shein').copy()
canh_s['id'] = canh_s['ma_shein'].astype(str).str.replace(r'\.0$', '', regex=True)
act_df = act_df.merge(canh_s[['id', 'muc']], on='id', how='left')
act_df['size_return_share'] = np.where(act_df['hoan'] > 0, act_df['size_ret'] / act_df['hoan'], 0.0)

shop_alt = xl['Shop thay thế'].copy()
shop_alt['ma_goc'] = shop_alt['ma_goc'].astype(str).str.replace(r'\.0$', '', regex=True)
shop_alt_best = {}
for mg, g in shop_alt[shop_alt['vai_tro'] == 'Thay thế'].groupby('ma_goc'):
    g_s = g.sort_values('chenh_so_hien_tai', ascending=False).iloc[0]
    if pd.notna(g_s['chenh_so_hien_tai']) and float(g_s['chenh_so_hien_tai']) > 0:
        shop_alt_best[mg] = {
            'alt_id': str(g_s['ma_shein']).replace('.0', ''),
            'alt_mall': str(g_s['mall_id']).replace('.0', ''),
            'extra_profit': round(float(g_s['chenh_so_hien_tai']), 2),
        }

action_rows = []
raw_glob_ret = float(raw_m['hoan_du_han'].sum() / max(1.0, raw_m['don_du_han'].sum()))
for _, r in act_df[(act_df['don'] >= 3) | act_df['muc'].notna() | act_df['id'].isin(shop_alt_best)].iterrows():
    ddh, hdh = float(r['don_du_han']), float(r['hoan_du_han'])
    ret_eb = (hdh + 6.0 * raw_glob_ret) / (ddh + 6.0)
    ret_raw = None if ddh == 0 else round(hdh / ddh * 100.0, 1)
    muc = str(r['muc']) if pd.notna(r['muc']) else ''
    hang = str(r['hang_shop']) if pd.notna(r['hang_shop']) else ''
    nhom_lech = str(r['nhom']) if pd.notna(r['nhom']) else ''
    alt = shop_alt_best.get(r['id'])

    if alt:
        action = 'Đổi shop thay thế'
        reason = f"Đổi sang mã {alt['alt_id']} (shop {alt['alt_mall']}) ước lãi thêm +${alt['extra_profit']}/đơn"
        priority = 80 + min(20, alt['extra_profit'])
    elif muc.startswith('Đỏ') or (ret_eb >= 0.33 and r['size_return_share'] < 0.40) or (hang.startswith('D') and ret_eb >= 0.25):
        action = 'Cắt bỏ / Không nên bán'
        parts = []
        if muc.startswith('Đỏ'):
            parts.append('Cảnh báo Đỏ')
        if hang.startswith('D'):
            parts.append('Shop hạng D')
        if ret_eb >= 0.33:
            parts.append(f'Hoàn làm mượt {ret_eb*100:.0f}%')
        reason = ' · '.join(parts)
        priority = 90 + ret_eb * 10
    elif (r['don'] >= 5 and ret_eb >= 0.22 and r['size_return_share'] >= 0.35) or ('LISTING' in nhom_lech):
        action = 'Sửa listing / bảng size'
        reason = f"Đơn tốt ({int(r['don'])}đ) nhưng hoàn {ret_eb*100:.0f}% (lệch size {r['size_return_share']*100:.0f}%)"
        priority = 70 + min(25, r['don'] * 0.5)
    elif r['don'] >= 5 and ret_eb < 0.22 and not hang.startswith('D'):
        action = 'Nên đẩy mạnh (Scale)'
        reason = f"{int(r['don'])} đơn · hoàn làm mượt thấp ({ret_eb*100:.1f}%) · giá ${r['gia_ban_tb']:.1f}"
        priority = 60 + min(35, r['don'] * 0.8) + (0.22 - ret_eb) * 50
    else:
        action = 'Theo dõi thêm'
        reason = f"{int(r['don'])} đơn · hoàn làm mượt {ret_eb*100:.1f}%"
        priority = 30 + r['don'] * 0.5

    action_rows.append({
        'id': r['id'], 'name': str(r['ten']), 'category': str(r['danh_muc']),
        'gia_ban_tb': round(float(r['gia_ban_tb']), 2), 'don': int(r['don']), 'hoan': int(r['hoan']),
        'ret_raw_pct': ret_raw, 'ret_eb_pct': round(ret_eb * 100.0, 1),
        'hang_shop': hang or '–', 'action': action, 'reason': reason, 'priority': round(float(priority), 1),
    })
action_rows.sort(key=lambda x: -x['priority'])
action_counts = pd.Series([x['action'] for x in action_rows]).value_counts().to_dict()

# ================================================================
# MODULE 4 (TAB 5): XU THẾ THAY ĐỔI THEO THỜI GIAN
# ================================================================
so_df = xl['Sổ đối chiếu'].copy()
so_df['id'] = so_df['ma_shein'].astype(str).str.replace(r'\.0$', '', regex=True)
so_df['dt'] = pd.to_datetime(so_df['ngay_dat'], errors='coerce')
so_df = so_df[so_df['dt'].notna()].copy()
so_df['tuan'] = so_df['dt'].dt.to_period('W-SUN').dt.start_time.dt.strftime('%Y-%m-%d')
id2dm_raw = dict(zip(raw_m['id'], raw_m['danh_muc']))
so_df['dm'] = so_df['id'].map(id2dm_raw).fillna('Khác')

id2dips = {}
for _, r in raw_m.iterrows():
    tl = str(r['ten']).lower()
    id2dips[r['id']] = [lab for lab, pat in MULTI['Dịp sử dụng'].items() if re.search(pat, tl)]

weeks_sorted = sorted(so_df['tuan'].unique())
top_cats_trend = [c for c in so_df['dm'].value_counts().head(7).index if c != 'Khác'][:6]

cat_weekly = []
for w in weeks_sorted:
    sub = so_df[so_df['tuan'] == w]
    tot = max(1, len(sub))
    row = {'tuan': w, 'total': int(len(sub))}
    for c in top_cats_trend:
        cnt = int((sub['dm'] == c).sum())
        row[c] = cnt
        row[c + '_pct'] = round(cnt / tot * 100.0, 1)
    cat_weekly.append(row)

mid_w = len(weeks_sorted) // 2
sub_early = so_df[so_df['tuan'].isin(set(weeks_sorted[:mid_w]))]
sub_late = so_df[so_df['tuan'].isin(set(weeks_sorted[mid_w:]))]
cat_shift = []
for c in so_df['dm'].value_counts().index:
    n_tot = int((so_df['dm'] == c).sum())
    if n_tot < 8:
        continue
    n_e, n_l = int((sub_early['dm'] == c).sum()), int((sub_late['dm'] == c).sum())
    pct_e, pct_l = n_e / max(1, len(sub_early)) * 100.0, n_l / max(1, len(sub_late)) * 100.0
    diff_pp = pct_l - pct_e
    status = 'Đang lên ↑' if diff_pp >= 1.5 else ('Đang giảm ↓' if diff_pp <= -1.5 else 'Ổn định →')
    cat_shift.append({
        'category': c, 'total_events': n_tot, 'early_events': n_e, 'late_events': n_l,
        'early_share_pct': round(pct_e, 1), 'late_share_pct': round(pct_l, 1),
        'diff_pp': round(diff_pp, 1), 'status': status,
    })
cat_shift.sort(key=lambda x: -x['diff_pp'])

dip_names = ['Tiệc / đi chơi đêm', 'Trang trọng / cưới', 'Halloween', 'Giáng sinh / lễ', 'Hằng ngày', 'Biển / mùa hè']
dip_weekly = []
for w in weeks_sorted:
    sub = so_df[so_df['tuan'] == w]
    tot = max(1, len(sub))
    row = {'tuan': w, 'total': int(len(sub))}
    counts = {d: 0 for d in dip_names}
    for pid in sub['id']:
        for d in id2dips.get(pid, []):
            if d in counts:
                counts[d] += 1
    for d in dip_names:
        row[d] = counts[d]
        row[d + '_pct'] = round(counts[d] / tot * 100.0, 1)
    dip_weekly.append(row)

bt_moc_trend = []
for moc_val, g in bt.groupby(bt['moc_dt'].dt.strftime('%Y-%m-%d')):
    bt_moc_trend.append({
        'moc': moc_val, 'n_ma': int(len(g)), 'don_sau_sum': int(g['don_sau'].sum()),
        'don_sau_avg': round(float(g['don_sau'].mean()), 1),
        'ret_sau_avg_pct': round(float(g['thuc_te_sau'].mean() * 100.0), 1),
    })

trends_data = {
    'date_range_so': f"{so_df['dt'].min().strftime('%Y-%m-%d')} → {so_df['dt'].max().strftime('%Y-%m-%d')}",
    'n_weeks': len(weeks_sorted), 'total_events': int(len(so_df)),
    'top_cats': top_cats_trend, 'cat_weekly': cat_weekly, 'cat_shift': cat_shift,
    'dip_names': dip_names, 'dip_weekly': dip_weekly, 'bt_moc_trend': bt_moc_trend,
}

# ---------------------------------------------------------------- 5. Xuất toàn bộ dữ liệu cho Dashboard & CSV
coldstart_rows = []
for i, r in m.iterrows():
    coldstart_rows.append({
        'id': r['id'],
        'name': str(r['ten']),
        'sku_count': int(r['sku_count']),
        'category': str(r['danh_muc']),
        'price_band': str(r['khoang_gia']),
        'brand': str(r['thuong_hieu']),
        'gia_ban_tb': round(float(r['gia_ban_tb']), 2),
        'is_test': bool(r['is_test']),
        'actual_orders': int(r['don']),
        'actual_net_orders': int(r['don_rong']),
        'actual_returns': int(r['hoan']),
        'actual_return_pct': None if pd.isna(r['actual_return_rate']) else round(float(r['actual_return_rate'] * 100.0), 1),
        'actual_ret_eb_pct': round(float(r['ret_eb_all'] * 100.0), 1),
        'actual_label': str(r['class_3way']),
        'y_net_winner': int(r['y_net_winner']),
        'y_return_trap': int(r['y_return_trap']),
        'y_hit3': int(r['y_hit3']),
        'lgb_score': round(float(v2_score_100[i]), 1),
        'raw_rank_score': round(float(v2_raw_unclipped[i] * 100.0), 4),
        'old_1stage_score': round(float(old_1stage_all[i]), 1),
        'pred_ret_pct': float(pred_ret_pct_all[i]),
        'pred_size_share_pct': round(float(pred_size_share_all[i]), 1),
        'vetoed': bool(veto_mask_all[i]),
        'veto_reason': veto_reasons[i],
        'knn_top2': knn_top2[i],
    })

summary = {
    'version': 'V2 — Deduplicated + Net Winner + 2-Stage Cascade (Veto -> CatBoost/GBDT)',
    'source_main': os.path.basename(src_main),
    'source_bt': os.path.basename(src_pt),
    'raw_skus': int(len(raw_m)),
    'duplicate_skus_merged': n_dup_skus,
    'conflict_clusters_resolved': n_conflict_clusters,
    'total_clean': int(N),
    'mean_orders': round(float(m['don'].mean()), 2),
    'mean_net_orders': round(float(m['don_rong'].mean()), 2),
    'split': {
        'train': int(len(tr)),
        'test': int(len(te)),
        'test_total_orders': int(te['don'].sum()),
        'test_total_net_orders': int(te['don_rong'].sum()),
        'test_net_winners': int(te['y_net_winner'].sum()),
        'test_return_traps': int(te['y_return_trap'].sum()),
        'test_hit3': int(te['y_hit3'].sum()),
        'test_hit5': int(te['y_net_winner'].sum()),
    },
    'veto_gate': {
        'n_rules': len(veto_rules),
        'test_vetoed': int(te_vetoed.sum()),
        'test_true_non_winner': int((te.y_net_winner.values[te_vetoed] == 0).sum()),
        'test_precision_pct': round(float((te.y_net_winner.values[te_vetoed] == 0).mean() * 100.0), 1) if te_vetoed.sum() else 100.0,
    },
    'module1_coldstart': {
        'baseline': cs_base,
        'old_1stage_no_leak': cs_old1,
        'lightgbm': cs_v2,  # giữ key để tương thích UI + thêm bảng đối chiếu
        'v2_cascade': cs_v2,
        'top_features': top_features,
    },
    'module2_formulas': {
        'total_formulas': int(len(fdf)),
        'good_count': int((fdf['verdict'] == 'Nên săn / Nên bán').sum()),
        'avoid_count': int((fdf['verdict'] == 'Nên tránh').sum()),
        'oos_validation': formula_oos,
    },
    'module3_timeseries': {
        'metrics': time_split_metrics,
        'action_counts': action_counts,
    },
}

payload = {
    'summary': summary,
    'formulas': fdf.drop(columns=['raw_score']).to_dict(orient='records'),
    'bt_test': bt_test_rows,
    'actions': action_rows,
    'coldstart': coldstart_rows,
    'trends': trends_data,
}

with open(os.path.join(OUT, 'summary_report.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
with open(os.path.join(OUT, 'engine_data.js'), 'w', encoding='utf-8') as f:
    f.write('window.ENGINE_DATA = ' + json.dumps(payload, ensure_ascii=False) + ';\n')

fdf.drop(columns=['raw_score']).to_csv(os.path.join(OUT, 'formula_ranking.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame(action_rows).to_csv(os.path.join(OUT, 'action_table.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame([{k: v for k, v in x.items() if k != 'knn_top2'} for x in coldstart_rows]).sort_values('lgb_score', ascending=False).to_csv(
    os.path.join(OUT, 'coldstart_ranking.csv'), index=False, encoding='utf-8-sig'
)

md = f"""# Báo cáo Cải tiến V2 — Gộp trùng tên + Nhãn Net Winner + Phễu 2 Chốt (CatBoost)

## 1. Làm sạch dữ liệu & Định nghĩa lại mục tiêu
- Gộp **{len(raw_m):,} mã SKU** (trong đó có **{n_dup_skus} mã đăng trùng tên** và **{n_conflict_clusters} cụm mâu thuẫn nhãn**) về **{N} mẫu thiết kế gốc duy nhất** (`0%` trùng tên giữa Train và Test).
- Gỡ hoàn toàn biến thiên lệch chọn mẫu `has_shop` khỏi bài toán Cold-Start.
- Tách nhãn thực tế thành 3 nhóm rõ bản chất kinh doanh:
  - **Net Winner (Bán tốt · Hoàn ổn)**: `don >= 3`, `don_rong >= 2`, `hoàn EB < 28%` ({int(m.y_net_winner.sum())}/{N} mẫu = {m.y_net_winner.mean()*100:.1f}%).
  - **Bẫy hoàn cao**: `don >= 3` nhưng hoàn cao / mất hết đơn ròng ({int(m.y_return_trap.sum())}/{N} mẫu = {m.y_return_trap.mean()*100:.1f}%).
  - **Không nên bán**: `don <= 2` ({int((m.don <= 2).sum())}/{N} mẫu).

## 2. Kết quả Cold-Start trên 100 mẫu thiết kế Test (883 Train / 100 Test)
- **Chốt 1 (Veto Gate)**: học {len(veto_rules)} luật loại trừ từ Train, chặn sớm **{int(te_vetoed.sum())}/100 mẫu Test** với độ chính xác không bỏ sót Net Winner đạt **{summary['veto_gate']['test_precision_pct']}%** ({summary['veto_gate']['test_true_non_winner']}/{int(te_vetoed.sum())}).
- **So sánh công bằng (100% không leak)** trên 100 mẫu thiết kế Test ({int(te.y_net_winner.sum())} Net Winner, {int(te.don_rong.sum())} đơn ròng):
  - **Baseline (Danh mục × Giá)**: ROC-AUC Net Winner = **{cs_base['roc_auc_net_winner']}** · Top 15 gom **{cs_base['top15']['net_orders_share_pct']}%** đơn ròng ({cs_base['top15']['nw_count']}/15 Net Winner).
  - **GBDT 1 tầng kiểu cũ (không Veto, học `don>=3` thô)**: ROC-AUC Net Winner = **{cs_old1['roc_auc_net_winner']}** · Top 15 gom **{cs_old1['top15']['net_orders_share_pct']}%** đơn ròng ({cs_old1['top15']['nw_count']}/15 Net Winner, dính {cs_old1['top15']['trap_count']} bẫy hoàn cao).
  - **V2 Phễu 2 Chốt (Veto + CatBoost/GBDT Net Winner)**: ROC-AUC Net Winner = **{cs_v2['roc_auc_net_winner']}** · Top 15 gom **{cs_v2['top15']['net_orders_share_pct']}%** đơn ròng (Lift **{cs_v2['top15']['net_orders_lift']}×**, trúng **{cs_v2['top15']['nw_count']}/15 Net Winner**, dính {cs_v2['top15']['trap_count']} bẫy hoàn cao) · Top 20 gom **{cs_v2['top20']['net_orders_share_pct']}%** đơn ròng (**{cs_v2['top20']['profit_share_pct']}%** lợi nhuận ròng proxy).
"""
with open(os.path.join(OUT, 'summary_report.md'), 'w', encoding='utf-8') as f:
    f.write(md)

print('\nĐã ghi đầy đủ kết quả V2 vào', OUT)
