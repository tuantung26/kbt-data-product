"""Rút luật (Rule-Based) từ 100% thuộc tính chung trước khi bán (CÓ GIÁ BÁN, chỉ CHE lượt bán & dữ liệu sau bán).

Đầu vào 100% là các thuộc tính chung có ở mọi sản phẩm (KHÔNG dùng don, hoan, huy, giao hàng, tick, shop):
  - gia_ban_tb & khoang_gia (7 mức: <15, 15-25, 25-35, 35-45, 45-60, 60-80, >=80)
  - danh_muc (14 nhóm)
  - thuong_hieu listing (từ viết hoa đầu tên)
  - 46 cờ thuộc tính (Dịp sử dụng, Chất liệu, Phong cách, Dáng/chi tiết, Độ dài, Tay/cổ áo)
  - mau_trong_ten (20 màu cơ bản), plus_size, so_mon_bo, ten_dai

3 mô hình chạy song song (Train: 1.069 mẫu · Test: 100 mẫu stratified, zero leakage):
  1. Decision Tree (CART nông max_depth=4): rút luật IF-THEN dạng cây (gồm cả nhánh giá bán).
  2. Subgroup Rule Mining + RuleFit (L2 Logistic Regression trên các luật 1-2 điều kiện, gồm cả thuộc tính × giá):
     tự động khai phá Top Luật 'Bán chạy' và Top Luật 'Không nên bán', rồi chấm điểm sản phẩm.
  3. HistGradientBoosting (GBDT có giá, chỉ che lượt bán): mốc đối chiếu mô hình cây phi tuyến.
"""
import sys, io, os, re, json, glob, warnings
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, _tree
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT = r'C:\dataproduct'
DATA_DIR = os.path.join(ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
OUT = os.path.join(ROOT, 'prototype_results')
os.makedirs(OUT, exist_ok=True)

src = sorted(glob.glob(os.path.join(RAW_DATA_DIR, 'KBT_Bao_cao_*.xlsx')))[-1]
xl = pd.read_excel(src, sheet_name='5c. Theo mã + tick')

# ---------------------------------------------------------------- 1. Trích xuất 100% thuộc tính chung từ `ten` (KHÔNG DÙNG GIÁ, KHÔNG DÙNG LƯỢT BÁN)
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
    'Dịp': {
        'Halloween': r'halloween|spider|skeleton|witch|vampire|gothic',
        'Giáng sinh / lễ': r'christmas|xmas|holiday|santa|festive|grinch|new year',
        'Tiệc / đi chơi đêm': r'party|club|going out|nightclub|night out|cocktail|clubwear',
        'Trang trọng / cưới': r'formal|wedding|evening|prom|bridesmaid|gown|banquet|dinner',
        'Biển / mùa hè': r'beach|summer|vacation|resort|holiday style|cover-up|bohemian',
        'Hằng ngày': r'casual|everyday|daily|basic|streetwear',
        'Hẹn hò': r'date night|\bdate\b|valentine|romantic',
        'Hóa trang / role play': r'costume|cosplay|role ?play|roleplay|police|nurse|maid',
    },
    'Chất liệu': {
        'Satin': r'satin|silk',
        'Ren (lace)': r'\blace\b(?![- ]up)',
        'Kim sa / sequin': r'sequin|glitter|sparkl|rhinestone|beaded|pearl',
        'Nhung': r'velvet',
        'Lưới / xuyên thấu': r'mesh|sheer|see-through|semi-sheer',
        'Da / PU': r'leather|\bpu\b|latex|vinyl',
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
        'Đường phố': r'streetwear|street',
        'Cổ tích / nữ tính': r'fairy|princess|romantic|cute|sweet',
    },
    'Dáng': {
        'Ôm (bodycon)': r'bodycon|fitted|tight|body-hugging|slim',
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
    'Tay / cổ': {
        'Tay dài': r'long sleeve',
        'Tay lửng / ngắn': r'half sleeve|short sleeve|puff sleeve',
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


m_raw = xl.copy()
for c in ['don', 'hoan', 'huy', 'gia_ban_tb', 'don_du_han', 'hoan_du_han']:
    m_raw[c] = pd.to_numeric(m_raw[c], errors='coerce').fillna(0)
m_raw = m_raw[(m_raw.gia_ban_tb > 0) & m_raw.ten.notna()].drop_duplicates('ma_shein').reset_index(drop=True)
m_raw['id'] = m_raw['ma_shein'].astype(str).str.replace(r'\.0$', '', regex=True)
m_raw['norm_name'] = m_raw['ten'].astype(str).str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
m_raw['rev'] = m_raw['don'] * m_raw['gia_ban_tb']

# Gộp các mã đăng trùng tên về đúng 983 mẫu thiết kế gốc (đồng bộ 100% với recommend_engine.py)
m = m_raw.sort_values('don', ascending=False).groupby('norm_name', as_index=False).agg(
    id=('id', 'first'), ten=('ten', 'first'), sku_count=('id', 'count'),
    don=('don', 'sum'), hoan=('hoan', 'sum'), huy=('huy', 'sum'),
    don_du_han=('don_du_han', 'sum'), hoan_du_han=('hoan_du_han', 'sum'), rev=('rev', 'sum')
).reset_index(drop=True)
m['gia_ban_tb'] = m['rev'] / np.maximum(1.0, m['don'])
m['don_rong'] = np.maximum(0.0, m['don'] - m['hoan'] - m['huy'])
low = m['ten'].astype(str).str.lower()

m['danh_muc'] = 'Khác'
for lab, pat in reversed(CATEGORY):
    m.loc[low.str.contains(pat, regex=True, na=False), 'danh_muc'] = lab
m['khoang_gia'] = m['gia_ban_tb'].map(price_band)

flag_cols = []
for grp, d in MULTI.items():
    for lab, pat in d.items():
        col = f'{grp}: {lab}'
        m[col] = low.str.contains(pat, regex=True, na=False).astype(int)
        flag_cols.append(col)

m['thuong_hieu'] = m['ten'].map(brand_of)
m['mau_trong_ten'] = low.map(lambda t: next((c for c in COLORS if re.search(rf'\b{c}\b', t)), '(không ghi màu)'))
m['plus_size'] = low.str.contains(r'plus size|curvy|\bplus\b', regex=True, na=False).astype(int)
m['so_mon_bo'] = (low.str.extract(r'(\d+)[- ]?(?:piece|pcs|pc\b)')[0].astype(float).fillna(1.0) >= 2).astype(int)
m['so_tu_ten'] = m['ten'].astype(str).str.split().str.len().astype(int)
m['ten_dai'] = (m['so_tu_ten'] >= 14).astype(int)

# Nhãn thực tế: Net Winner (đơn >= 3, đơn ròng >= 2, hoàn làm mượt < 28%) đồng bộ với recommend_engine.py
glob_ret_all = float(m['hoan_du_han'].sum() / max(1.0, m['don_du_han'].sum()))
m['ret_eb_all'] = (m['hoan_du_han'] + 5.0 * glob_ret_all) / (m['don_du_han'] + 5.0)
m['y_hit'] = ((m['don'] >= 3) & (m['don_rong'] >= 2) & (m['ret_eb_all'] < 0.28)).astype(int)
m['y_trap'] = ((m['don'] >= 3) & (m['y_hit'] == 0)).astype(int)
m['actual_label'] = np.where(m['y_hit'] == 1, 'Net Winner', 'Không nên bán')

# ---------------------------------------------------------------- 2. Chia 50 mẫu thiết kế Test (seed=2026, stratified đồng bộ 100% với recommend_engine.py, giữ #522987402)
rng = np.random.default_rng(2026)
N = len(m)
N_TEST = 50
PINNED_TEST_IDS = {'522987402'}
strata = np.where(m['y_hit'] == 1, 2, np.where(m['y_trap'] == 1, 1, 0))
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
base_rate = float(tr['y_hit'].mean())
base_dpm = float(tr['don_rong'].mean())
print(f'Mẫu thiết kế gốc: {N} | Train: {len(tr)} (Net Winner: {int(tr.y_hit.sum())}, {base_rate*100:.1f}%) | Test: {len(te)} (Net Winner: {int(te.y_hit.sum())}, tổng đơn ròng: {int(te.don_rong.sum())})')

# Xây tập đặc trưng nhị phân (100% thuộc tính chung CÓ GIÁ BÁN, chỉ CHE lượt bán & hậu bán hàng)
bin_feats = {}
for kg in ['< 15', '15–25', '25–35', '35–45', '45–60', '60–80', '≥ 80']:
    if (tr['khoang_gia'] == kg).sum() >= 8:
        bin_feats[f'Giá = {kg}'] = (m['khoang_gia'] == kg).astype(int).values
bin_feats['Giá cao (≥ $45)'] = (m['gia_ban_tb'] >= 45.0).astype(int).values
bin_feats['Giá trung ($25–$45)'] = ((m['gia_ban_tb'] >= 25.0) & (m['gia_ban_tb'] < 45.0)).astype(int).values
bin_feats['Giá thấp (< $25)'] = (m['gia_ban_tb'] < 25.0).astype(int).values
for dm, cnt in tr['danh_muc'].value_counts().items():
    if cnt >= 8:
        bin_feats[f'Danh mục = {dm}'] = (m['danh_muc'] == dm).astype(int).values
for th, cnt in tr['thuong_hieu'].value_counts().items():
    if th != '(không có)' and cnt >= 8:
        bin_feats[f'Brand = {th}'] = (m['thuong_hieu'] == th).astype(int).values
for col_m, cnt in tr['mau_trong_ten'].value_counts().items():
    if col_m != '(không ghi màu)' and cnt >= 10:
        bin_feats[f'Màu = {col_m}'] = (m['mau_trong_ten'] == col_m).astype(int).values
for c in flag_cols:
    if tr[c].sum() >= 8:
        bin_feats[c] = m[c].values
bin_feats['Plus size'] = m['plus_size'].values
bin_feats['Bộ nhiều món (≥2pcs)'] = m['so_mon_bo'].values
bin_feats['Tên dài (≥14 từ)'] = m['ten_dai'].values

X_bin = pd.DataFrame(bin_feats)
feat_names = list(X_bin.columns)
print(f'Số đặc trưng nhị phân thuộc tính chung (CÓ GIÁ, CHE lượt bán): {len(feat_names)}')

# Ma trận có thêm giá liên tục cho GBDT đối chiếu
cat_med_p = tr.groupby('danh_muc')['gia_ban_tb'].median().to_dict()
glob_med_p = float(tr['gia_ban_tb'].median())
X_hgb = X_bin.copy()
X_hgb['gia_ban_tb'] = m['gia_ban_tb'].values
X_hgb['log_price'] = np.log1p(m['gia_ban_tb'].values)
X_hgb['price_rel_cat'] = [p / max(1.0, cat_med_p.get(dm, glob_med_p)) for p, dm in zip(m['gia_ban_tb'], m['danh_muc'])]


def eval_model(scores, y_pred=None):
    y_te = te['y_hit'].values
    dons = te['don_rong'].values
    tot_ord = int(dons.sum())
    order = np.argsort(-scores)
    auc = float(roc_auc_score(y_te, scores))

    def topk(k):
        idx = order[:k]
        ok = int(y_te[idx].sum())
        ord_k = int(dons[idx].sum())
        return {
            'k': k, 'hit_count': ok, 'hit_pct': round(ok / k * 100.0, 1),
            'hit_lift': round((ok / k) / max(1e-9, y_te.mean()), 2),
            'orders': ord_k, 'orders_share_pct': round(ord_k / max(1, tot_ord) * 100.0, 1),
            'orders_lift': round((ord_k / k) / (tot_ord / len(y_te)), 2),
        }

    out = {'roc_auc': round(auc, 3), 'top15': topk(15), 'top20': topk(20)}
    if y_pred is not None:
        tp = int(((y_te == 1) & (y_pred == 1)).sum())
        fp = int(((y_te == 0) & (y_pred == 1)).sum())
        fn = int(((y_te == 1) & (y_pred == 0)).sum())
        tn = int(((y_te == 0) & (y_pred == 0)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        out.update({
            'accuracy': round((tp + tn) / len(y_te), 3),
            'precision': round(prec, 3),
            'recall': round(rec, 3),
            'f1': round(2 * prec * rec / max(1e-9, prec + rec), 3),
            'confusion': {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn},
        })
    return out


# ================================================================
# MODEL 1: DECISION TREE (CART) — RÚT LUẬT IF-THEN DẠNG CÂY
# ================================================================
dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=18, class_weight='balanced', random_state=42)
dt.fit(X_bin.iloc[train_idx], tr['y_hit'].values)
dt_probs_all = dt.predict_proba(X_bin)[:, 1]
dt_th = float(np.quantile(dt_probs_all[train_idx], 0.80))
dt_pred_test = (dt_probs_all[test_idx] >= dt_th).astype(int)
met_dt = eval_model(dt_probs_all[test_idx], dt_pred_test)

# Trích xuất từng nhánh lá thành luật IF-THEN đọc được
tree_ = dt.tree_
tree_rules = []


def walk_tree(node, conds):
    if tree_.feature[node] != _tree.TREE_UNDEFINED:
        fname = feat_names[tree_.feature[node]]
        # Nhánh trái: <= 0.5 (KHÔNG có thuộc tính), nhánh phải: > 0.5 (CÓ thuộc tính)
        walk_tree(tree_.children_left[node], conds + [f'KHÔNG có [{fname}]'])
        walk_tree(tree_.children_right[node], conds + [f'CÓ [{fname}]'])
    else:
        # Tính thống kê thực tế trên tập Train và Test rơi vào lá này
        mask_all = (dt.apply(X_bin) == node)
        m_tr = mask_all[train_idx]
        m_te = mask_all[test_idx]
        n_tr = int(m_tr.sum())
        hit_tr = int(tr['y_hit'].values[m_tr].sum())
        rate_tr = hit_tr / max(1, n_tr)
        dpm_tr = float(tr['don_rong'].values[m_tr].mean()) if n_tr else 0.0

        n_te = int(m_te.sum())
        hit_te = int(te['y_hit'].values[m_te].sum())
        rate_te = (hit_te / n_te * 100.0) if n_te else None

        lift = rate_tr / max(1e-9, base_rate)
        verdict = 'Bán chạy' if lift >= 1.35 else ('Không nên bán' if lift <= 0.75 else 'Trung tính')
        tree_rules.append({
            'leaf_id': int(node),
            'rule_if': ' VÀ '.join(conds),
            'verdict': verdict,
            'n_train': n_tr,
            'hit_train': hit_tr,
            'hit_rate_train_pct': round(rate_tr * 100.0, 1),
            'lift_train': round(lift, 2),
            'don_per_ma_train': round(dpm_tr, 2),
            'n_test': n_te,
            'hit_test': hit_te,
            'hit_rate_test_pct': None if rate_te is None else round(rate_te, 1),
        })


walk_tree(0, [])
tree_rules.sort(key=lambda x: -x['lift_train'])

# ================================================================
# MODEL 2: SUBGROUP RULE MINING (1-2 ĐIỀU KIỆN) + RULEFIT
# ================================================================
X_tr_mat = X_bin.iloc[train_idx].values
X_te_mat = X_bin.iloc[test_idx].values
y_tr_arr = tr['y_hit'].values
don_tr_arr = tr['don_rong'].values
y_te_arr = te['y_hit'].values
don_te_arr = te['don_rong'].values

mined_rules = []
rule_masks_all = []

def register_rule(rule_str, rtype, mask_tr, mask_te, mask_all):
    n_tr = int(mask_tr.sum())
    if n_tr < 10:
        return
    hit_tr = int(y_tr_arr[mask_tr].sum())
    # Empirical Bayes smoothed hit rate (prior m=8) để tránh luật ít mẫu bị ảo
    rate_eb = (hit_tr + 8.0 * base_rate) / (n_tr + 8.0)
    lift_eb = rate_eb / base_rate
    rate_raw = hit_tr / n_tr
    dpm_tr = float(don_tr_arr[mask_tr].mean())

    n_te = int(mask_te.sum())
    hit_te = int(y_te_arr[mask_te].sum())
    rate_te = None if n_te == 0 else round(hit_te / n_te * 100.0, 1)

    if lift_eb >= 1.25:
        direction = 'Luật Bán chạy (+)'
    elif lift_eb <= 0.78:
        direction = 'Luật Không nên bán (−)'
    else:
        return

    mined_rules.append({
        'rule_if': rule_str,
        'type': rtype,
        'direction': direction,
        'n_train': n_tr,
        'hit_train': hit_tr,
        'hit_rate_train_pct': round(rate_raw * 100.0, 1),
        'hit_rate_eb_pct': round(rate_eb * 100.0, 1),
        'lift_eb': round(lift_eb, 2),
        'don_per_ma_train': round(dpm_tr, 2),
        'n_test': n_te,
        'hit_test': hit_te,
        'hit_rate_test_pct': rate_te,
    })
    rule_masks_all.append(mask_all.astype(float))


# 1) Luật 1 điều kiện
for j, fn in enumerate(feat_names):
    ma = X_bin.iloc[:, j].values == 1
    register_rule(fn, '1 điều kiện', ma[train_idx], ma[test_idx], ma)

# 2) Luật 2 điều kiện (kết hợp các đặc trưng có support >= 18 trên Train để giữ tinh gọn)
freq_idx = [j for j in range(len(feat_names)) if X_tr_mat[:, j].sum() >= 18]
for a_pos in range(len(freq_idx)):
    j1 = freq_idx[a_pos]
    m1 = X_bin.iloc[:, j1].values == 1
    for b_pos in range(a_pos + 1, len(freq_idx)):
        j2 = freq_idx[b_pos]
        # Tránh ghép 2 danh mục, 2 brand hoặc 2 khoảng giá khác nhau (luôn rỗng/trùng)
        if feat_names[j1].startswith('Danh mục =') and feat_names[j2].startswith('Danh mục ='):
            continue
        if feat_names[j1].startswith('Brand =') and feat_names[j2].startswith('Brand ='):
            continue
        if feat_names[j1].startswith('Giá') and feat_names[j2].startswith('Giá'):
            continue
        ma = m1 & (X_bin.iloc[:, j2].values == 1)
        if ma[train_idx].sum() >= 10:
            register_rule(f'{feat_names[j1]}  VÀ  {feat_names[j2]}', '2 điều kiện', ma[train_idx], ma[test_idx], ma)

# Fit RuleFit (L2 Logistic Regression trên ma trận các luật đã khai phá + đặc trưng gốc)
R_mat = np.column_stack(rule_masks_all) if rule_masks_all else np.zeros((N, 1))
X_rulefit = np.hstack([X_bin.values.astype(float), R_mat])
rf_lr = LogisticRegression(C=0.12, class_weight='balanced', max_iter=500, random_state=42)
rf_lr.fit(X_rulefit[train_idx], y_tr_arr)
rf_probs_all = rf_lr.predict_proba(X_rulefit)[:, 1]
rf_th = float(np.quantile(rf_probs_all[train_idx], 0.80))
rf_pred_test = (rf_probs_all[test_idx] >= rf_th).astype(int)
met_rf = eval_model(rf_probs_all[test_idx], rf_pred_test)

# Gắn trọng số RuleFit vào từng luật để sắp xếp luật chất lượng nhất
rule_coefs = rf_lr.coef_[0][X_bin.shape[1]:]
for r_obj, coef in zip(mined_rules, rule_coefs):
    r_obj['rulefit_weight'] = round(float(coef), 3)

mined_rules_pos = sorted([r for r in mined_rules if r['direction'].startswith('Luật Bán chạy')], key=lambda x: (-x['lift_eb'], -x['n_train']))
mined_rules_neg = sorted([r for r in mined_rules if r['direction'].startswith('Luật Không nên bán')], key=lambda x: (x['lift_eb'], -x['n_train']))

# ================================================================
# MODEL 3: GBDT CÓ GIÁ (CHỈ CHE LƯỢT BÁN) — MỐC ĐỐI CHIẾU
# ================================================================
hgb = HistGradientBoostingClassifier(
    learning_rate=0.03, max_leaf_nodes=12, min_samples_leaf=18,
    l2_regularization=5.0, max_iter=150, random_state=42
)
pos_w = (y_tr_arr == 0).sum() / max(1, (y_tr_arr == 1).sum())
hgb.fit(X_hgb.iloc[train_idx], y_tr_arr, sample_weight=np.where(y_tr_arr == 1, pos_w * 0.8, 1.0))
hgb_probs_all = hgb.predict_proba(X_hgb)[:, 1]
hgb_th = float(np.quantile(hgb_probs_all[train_idx], 0.80))
hgb_pred_test = (hgb_probs_all[test_idx] >= hgb_th).astype(int)
met_hgb = eval_model(hgb_probs_all[test_idx], hgb_pred_test)

print('\n=== KẾT QUẢ RÚT LUẬT (CÓ GIÁ BÁN, CHỈ CHE LƯỢT BÁN) TRÊN 100 MẪU TEST ===')
print('1. Decision Tree (CART max_depth=4):', met_dt)
print('2. Rule Mining + RuleFit:', met_rf)
print('3. HistGradientBoosting (có giá):', met_hgb)

print('\n=== TOP 8 LUẬT BÁN CHẠY (RULE MINING) ===')
for r in mined_rules_pos[:8]:
    print(f"  IF {r['rule_if']} => Train: {r['hit_train']}/{r['n_train']} ({r['hit_rate_train_pct']}%, Lift {r['lift_eb']}x, {r['don_per_ma_train']} đ/mã) | Test: {r['hit_test']}/{r['n_test']}")

print('\n=== TOP 6 LUẬT KHÔNG NÊN BÁN (RULE MINING) ===')
for r in mined_rules_neg[:6]:
    print(f"  IF {r['rule_if']} => Train: {r['hit_train']}/{r['n_train']} ({r['hit_rate_train_pct']}%, Lift {r['lift_eb']}x, {r['don_per_ma_train']} đ/mã) | Test: {r['hit_test']}/{r['n_test']}")

# Tìm các luật khớp cho từng sản phẩm để hiển thị giải thích trên Dashboard
top_pos_rules = mined_rules_pos[:30]
top_neg_rules = mined_rules_neg[:20]
pos_rule_idx = [mined_rules.index(r) for r in top_pos_rules]
neg_rule_idx = [mined_rules.index(r) for r in top_neg_rules]

prod_rows = []
for i, r in m.iterrows():
    matched_pos = [mined_rules[k]['rule_if'] for k in pos_rule_idx if R_mat[i, k] > 0][:2]
    matched_neg = [mined_rules[k]['rule_if'] for k in neg_rule_idx if R_mat[i, k] > 0][:1]
    prod_rows.append({
        'id': r['id'],
        'name': str(r['ten']),
        'category': str(r['danh_muc']),
        'brand': str(r['thuong_hieu']),
        'color': str(r['mau_trong_ten']),
        'is_test': bool(r['is_test']),
        'actual_orders': int(r['don']),
        'actual_y': int(r['y_hit']),
        'actual_label': str(r['actual_label']),
        'rf_score': round(float(rf_probs_all[i] * 100.0), 1),
        'rf_pred': 'Bán chạy' if rf_probs_all[i] >= rf_th else 'Không nên bán',
        'dt_score': round(float(dt_probs_all[i] * 100.0), 1),
        'dt_pred': 'Bán chạy' if dt_probs_all[i] >= dt_th else 'Không nên bán',
        'hgb_score': round(float(hgb_probs_all[i] * 100.0), 1),
        'matched_pos': ' | '.join(matched_pos) if matched_pos else '–',
        'matched_neg': ' | '.join(matched_neg) if matched_neg else '–',
    })

summary = {
    'source': os.path.basename(src),
    'mode': 'Thuộc tính chung + Giá bán (chỉ CHE lượt bán & dữ liệu sau bán)',
    'n_features': len(feat_names),
    'n_mined_rules': len(mined_rules),
    'n_pos_rules': len(mined_rules_pos),
    'n_neg_rules': len(mined_rules_neg),
    'split': {'train': len(tr), 'train_hit': int(tr.y_hit.sum()), 'test': len(te), 'test_hit': int(te.y_hit.sum()), 'test_total_orders': int(te.don.sum())},
    'metrics': {'decision_tree': met_dt, 'rulefit': met_rf, 'gbdt_with_price': met_hgb},
}

payload = {
    'summary': summary,
    'tree_rules': tree_rules,
    'pos_rules': mined_rules_pos[:40],
    'neg_rules': mined_rules_neg[:30],
    'products': prod_rows,
}

with open(os.path.join(OUT, 'rule_data.js'), 'w', encoding='utf-8') as f:
    f.write('window.RULE_DATA = ' + json.dumps(payload, ensure_ascii=False) + ';\n')

pd.DataFrame(mined_rules_pos + mined_rules_neg).to_csv(os.path.join(OUT, 'extracted_rules.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame(tree_rules).to_csv(os.path.join(OUT, 'tree_rules.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame(prod_rows).sort_values('rf_score', ascending=False).to_csv(os.path.join(OUT, 'rule_predictions.csv'), index=False, encoding='utf-8-sig')
print('\nĐã xuất rule_data.js, extracted_rules.csv, tree_rules.csv, rule_predictions.csv vào', OUT)
