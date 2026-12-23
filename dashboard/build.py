"""Trích feature từ báo cáo KBT và xuất data.js cho dashboard.

Chạy:  python build.py [đường_dẫn_báo_cáo.xlsx]
Mặc định dùng file KBT_Bao_cao_*.xlsx mới nhất trong thư mục cha.
"""
import sys, io, re, json, glob, os
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DATA_DIR = os.path.join(ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
src = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(RAW_DATA_DIR, 'KBT_Bao_cao_*.xlsx')))[-1]
xl = pd.read_excel(src, sheet_name=None)
print('Nguồn:', src)

# ---------------------------------------------------------------- từ điển
CATEGORY = [  # thứ tự quan trọng: khớp cái đầu tiên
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


# ---------------------------------------------------------------- bảng sản phẩm
m = xl['5c. Theo mã + tick'].copy()
n_raw, don_raw = len(m), int(m.don.sum())
m = m[(m.gia_ban_tb > 0) & m.ten.notna()].drop_duplicates('ma_shein').copy()
reason_cols = ['Chất liệu / không như mô tả', 'Giao chậm', 'Hết hàng', 'Khác', 'Khách đổi ý', 'Không ghi lý do',
               'Lỗi / hỏng', 'Mất kiện', 'Sai / thiếu hàng', 'Size nhỏ', 'Size to', 'Thanh toán / địa chỉ / rủi ro']

low = m.ten.str.lower()
m['danh_muc'] = 'Khác'
for lab, pat in reversed(CATEGORY):  # reversed: cái đầu danh sách ghi đè cuối cùng → ưu tiên
    m.loc[low.str.contains(pat, regex=True), 'danh_muc'] = lab
for grp, d in MULTI.items():
    for lab, pat in d.items():
        m[f'{grp}::{lab}'] = low.str.contains(pat, regex=True)
m['thuong_hieu'] = m.ten.map(brand_of)
m['mau_trong_ten'] = low.map(lambda t: next((c for c in COLORS if re.search(rf'\b{c}\b', t)), None))
m['plus_size'] = low.str.contains(r'plus size|curvy|\bplus\b')
m['so_mon'] = low.str.extract(r'(\d+)[- ]?(?:piece|pcs|pc\b)')[0].astype(float)
m['so_tu_ten'] = m.ten.str.split().str.len()
m['khoang_gia'] = m.gia_ban_tb.map(price_band)
key = m.ten.str.strip().str.lower()
m['so_ma_cung_ten'] = key.map(key.value_counts())
m['doanh_thu'] = (m.don * m.gia_ban_tb).round(2)
m['don_rong'] = m.don - m.hoan - m.huy
m['ty_le_huy'] = (m.huy / m.don * 100).round(1)
m['ty_le_size_lech'] = ((m['Size nhỏ'] + m['Size to']) / m.don * 100).round(1)

# ghép mall_id + thuộc tính SHEIN (độ phủ thấp)
mall = {}
for s in ('Sổ đối chiếu', '3. Lệch SHEIN vs khách', 'Độ tin review SHEIN', 'Shop thay thế', '2. Cảnh báo sớm'):
    df = xl.get(s)
    if df is not None and 'mall_id' in df.columns:
        for a, b in zip(df.ma_shein, df.mall_id):
            if pd.notna(b):
                mall.setdefault(a, int(b))
m['mall_id'] = m.ma_shein.map(mall)
shop = xl['Điểm shop SHEIN'][['mall_id', 'diem', 'hang', 'mallSold', 'shop_tuoi_nam']]
m = m.merge(shop.rename(columns={'diem': 'diem_shop', 'hang': 'hang_shop'}), on='mall_id', how='left')
lech = xl['3. Lệch SHEIN vs khách'][['ma_shein', 'goodsScore', 'reviewNum', 'nhom']].drop_duplicates('ma_shein')
m = m.merge(lech, on='ma_shein', how='left')
canh = xl['2. Cảnh báo sớm'][['ma_shein', 'muc', 'dang_ban']]
m = m.merge(canh, on='ma_shein', how='left')

print(f'Sản phẩm sạch: {len(m)} mã / {int(m.don.sum())} đơn (gốc {n_raw} / {don_raw})')
print(m.danh_muc.value_counts().to_string())
print('Thương hiệu:', m.thuong_hieu.nunique(), '| không có:', (m.thuong_hieu == '(không có)').sum())
print('mall_id phủ:', m.mall_id.notna().sum(), '| hạng shop phủ:', m.hang_shop.notna().sum())

# ---------------------------------------------------------------- xuất
flag_cols = [c for c in m.columns if '::' in c]
products = []
for _, r in m.iterrows():
    def v(x):
        if isinstance(x, float) and pd.isna(x):
            return None
        if hasattr(x, 'item'):
            return x.item()
        return x
    products.append({
        'id': str(r.ma_shein), 'ten': r.ten, 'dm': r.danh_muc, 'th': r.thuong_hieu,
        'don': int(r.don), 'hoan': int(r.hoan), 'huy': int(r.huy),
        'ddh': int(r.don_du_han), 'hdh': int(r.hoan_du_han),
        'gia': round(float(r.gia_ban_tb), 2), 'kg': r.khoang_gia, 'dt': float(r.doanh_thu),
        'p50': v(r.giao_p50), 'p90': v(r.giao_p90),
        'mau': v(r.mau_trong_ten), 'plus': bool(r.plus_size), 'mon': v(r.so_mon), 'tu': int(r.so_tu_ten),
        'cung': int(r.so_ma_cung_ten), 'tick': v(r.tick_tu_don),
        'ly': {c: int(r[c]) for c in reason_cols if r[c]},
        'f': [c for c in flag_cols if r[c]],
        'shop': v(r.mall_id), 'hang': v(r.hang_shop), 'gs': v(r.goodsScore), 'rv': v(r.reviewNum),
        'nhom': v(r.nhom), 'muc': v(r.muc), 'ban': v(r.dang_ban),
    })


def recs(df):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime('%Y-%m-%d')
    return json.loads(df.to_json(orient='records', force_ascii=False))


so = xl['Sổ đối chiếu'].copy()
so['tuan'] = pd.to_datetime(so.ngay_dat).dt.to_period('W-SUN').dt.start_time
weekly = so.groupby(['tuan', 'loai']).size().unstack(fill_value=0).reset_index()

shops = xl['Điểm shop SHEIN']
tom = xl['Tóm tắt']
DATA = {
    'nguon': os.path.basename(src),
    'ngay': str(tom.iloc[0, 1]),
    'raw': {'ma': n_raw, 'don': don_raw},
    'groups': list(MULTI.keys()),
    'groupLabels': {g: list(d.keys()) for g, d in MULTI.items()},
    'categories': [c for c, _ in CATEGORY] + ['Khác'],
    'priceBands': ['< 15', '15–25', '25–35', '35–45', '45–60', '60–80', '≥ 80'],
    'products': products,
    'size': recs(xl['6. Theo size']),
    'color': recs(xl['6c. Theo màu']),
    'delivery': recs(xl['7. Thời gian giao']),
    'reasons': recs(xl['5. Nhóm lý do']),
    'weekly': recs(weekly),
    'shopRank': recs(shops.hang.value_counts().rename_axis('hang').reset_index(name='so_shop')),
    'shops': recs(shops[['mall_id', 'ghi_chu', 'diem', 'hang', 'tick_xau', 'so_ma_da_ban', 'don_KBT', 'hoan_KBT',
                         'hoan_%_giam_dan', 'giao_p90', 'mallSold', 'shop_tuoi_nam']]),
    'backtest': recs(xl['1. Backtest']),
}
with open(os.path.join(HERE, 'data.js'), 'w', encoding='utf-8') as fh:
    fh.write('window.DATA = ' + json.dumps(DATA, ensure_ascii=False, allow_nan=False, default=str) + ';\n')

# bảng feature dạng phẳng cho Excel
flat = m.drop(columns=['tick_tu_don']).copy()
flat.columns = [c.replace('::', ' | ') for c in flat.columns]
flat.to_csv(os.path.join(HERE, 'san_pham_features.csv'), index=False, encoding='utf-8-sig')
print('Đã ghi data.js và san_pham_features.csv')
