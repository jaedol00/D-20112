import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 페이지 기본 설정
st.set_page_config(
    page_title="1INCH/USD 60분 수익률 예측 대시보드",
    page_icon="📈",
    layout="wide"
)

# 데이터 로드 및 v2 전처리 함수 (캐싱 적용)
@st.cache_data
def load_and_preprocess(file_path_or_buffer):
    df_raw = pd.read_csv(file_path_or_buffer)
    if 'Unnamed: 0' in df_raw.columns:
        df_raw = df_raw.drop(columns=['Unnamed: 0'])
    
    df_raw['datetime'] = pd.to_datetime(df_raw['time'], unit='ms')
    df_raw = df_raw.sort_values('datetime').set_index('datetime')

    # 누락된 1분 구간 보간
    df_1m = df_raw[['open', 'close', 'high', 'low', 'volume']].resample('1min').agg({
        'open': 'first', 'close': 'last', 'high': 'max', 'low': 'min', 'volume': 'sum'
    })
    df_1m['close'] = df_1m['close'].ffill()
    for col in ['open', 'high', 'low']:
        df_1m[col] = df_1m[col].fillna(df_1m['close'])

    data = df_1m.copy()
    data['is_active'] = (data['volume'] > 0).astype(int)

    # 유동성 공백 및 체결 밀도 변수
    active_groups = data['is_active'].cumsum()
    data['mins_since_last_trade'] = data.groupby(active_groups).cumcount().shift(1).fillna(0)
    data['active_ratio_15m'] = data['is_active'].rolling(15).mean()
    data['active_ratio_60m'] = data['is_active'].rolling(60).mean()

    # 기술적 파생 변수
    for k in [1, 5, 15, 60]:
        data[f'ret_{k}m'] = data['close'].pct_change(k)

    data['ma_15m_ratio'] = data['close'] / data['close'].rolling(15).mean() - 1
    data['ma_60m_ratio'] = data['close'] / data['close'].rolling(60).mean() - 1
    data['hl_spread'] = (data['high'] - data['low']) / data['close']
    data['volatility_15m'] = data['ret_1m'].rolling(15).std()
    data['volatility_60m'] = data['ret_1m'].rolling(60).std()

    delta = data['close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    data['rsi_14'] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    data['log_vol'] = np.log1p(data['volume'])
    data['vol_ma_ratio'] = data['volume'] / (data['volume'].rolling(15).mean() + 1e-9)

    # 순환형 시간 인코딩 및 주말 여부
    hour = data.index.hour
    data['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    data['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    data['is_weekend'] = (data.index.dayofweek >= 5).astype(int)

    # 타겟: 60분 뒤 수익률
    data['target_ret_60m'] = data['close'].shift(-60) / data['close'] - 1

    # 결측치 제거
    data_clean = data.dropna().iloc[:-60].copy()
    return df_raw, data_clean

# 사이드바 설정
st.sidebar.title("⚙️ 분석 및 백테스트 설정")
uploaded_file = st.sidebar.file_uploader("CSV 파일 업로드 (미업로드 시 기본 1inch-usd.csv 사용)", type=["csv"])

try:
    if uploaded_file is not None:
        df_raw, df = load_and_preprocess(uploaded_file)
    else:
        df_raw, df = load_and_preprocess("1inch-usd.csv")
except Exception as e:
    st.error(f"데이터 파일을 불러오지 못했습니다. 저장소에 '1inch-usd.csv'를 포함하거나 파일을 업로드해 주세요. 오류: {e}")
    st.stop()

FEATURE_COLS = [
    'ret_1m', 'ret_5m', 'ret_15m', 'ret_60m',
    'ma_15m_ratio', 'ma_60m_ratio', 'hl_spread',
    'volatility_15m', 'volatility_60m', 'rsi_14',
    'log_vol', 'vol_ma_ratio',
    'mins_since_last_trade', 'active_ratio_15m', 'active_ratio_60m',
    'hour_sin', 'hour_cos', 'is_weekend'
]

# 모델 선택 및 백테스트 파라미터
model_name = st.sidebar.selectbox(
    "예측 모델 선택",
    [
        "ElasticNet (튜닝: alpha=0.002, l1=0.7)",
        "ElasticNet (기본: alpha=0.001, l1=0.5)",
        "Linear Regression (OLS)",
        "Ridge Regression",
        "HuberRegressor (Robust)",
        "Gradient Boosting",
        "Random Forest"
    ]
)
top_pct = st.sidebar.slider("진입 신호 임계값 (훈련 셋 상위 %)", min_value=5, max_value=50, value=20, step=5)
fee_pct = st.sidebar.slider("왕복 거래 수수료 (%)", min_value=0.0, max_value=0.5, value=0.2, step=0.05)

# 메인 타이틀
st.title("📈 1INCH/USD 60분 뒤 수익률 예측 및 백테스팅 대시보드")
st.markdown("Bitfinex 1분봉 데이터(`1inch-usd.csv`)의 **비유동성 전처리(`v2`)**, **시계열 분할(Purged Split)**, **선형/비선형 회귀 모델 백테스팅** 결과를 인터랙티브하게 탐색할 수 있습니다.")

# 시계열 분할 (70% / 15% / 15% with 60-min Purge Gaps)
n = len(df)
purge_gap = 60
train_end = int(n * 0.70)
val_start = train_end + purge_gap
val_end = val_start + int(n * 0.15)
test_start = val_end + purge_gap

train_raw = df.iloc[:train_end].copy()
val_raw = df.iloc[val_start:val_end].copy()
test_raw = df.iloc[test_start:].copy()

train_active = train_raw[train_raw['is_active'] == 1].copy()
val_active = val_raw[val_raw['is_active'] == 1].copy()
test_active = test_raw[test_raw['is_active'] == 1].copy()

X_train, y_train = train_active[FEATURE_COLS], train_active['target_ret_60m']
X_val_act, y_val_act = val_active[FEATURE_COLS], val_active['target_ret_60m']
X_test_act, y_test_act = test_active[FEATURE_COLS], test_active['target_ret_60m']

# 모델 정의
def get_model(name):
    if name == "ElasticNet (튜닝: alpha=0.002, l1=0.7)":
        return make_pipeline(StandardScaler(), ElasticNet(alpha=0.002, l1_ratio=0.7, max_iter=5000, random_state=42))
    elif name == "ElasticNet (기본: alpha=0.001, l1=0.5)":
        return make_pipeline(StandardScaler(), ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000, random_state=42))
    elif name == "Linear Regression (OLS)":
        return make_pipeline(StandardScaler(), LinearRegression())
    elif name == "Ridge Regression":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    elif name == "HuberRegressor (Robust)":
        return make_pipeline(RobustScaler(), HuberRegressor(epsilon=1.35, alpha=1.0, max_iter=500))
    elif name == "Gradient Boosting":
        return GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.03, subsample=0.8, random_state=42)
    else:
        return RandomForestRegressor(n_estimators=150, max_depth=5, min_samples_leaf=30, random_state=42, n_jobs=-1)

# 탭 구성
tab1, tab2, tab3 = st.tabs(["📊 데이터 & 전처리 요약", "🤖 모델 평가 & 피처 중요도", "💰 테스트 백테스팅 시뮬레이션"])

with tab1:
    st.subheader("원본 vs 전처리(`v2`) 개요")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("원본 행 수", f"{len(df_raw):,}행")
    c2.metric("전처리 후 전체 행 수", f"{len(df):,}행")
    c3.metric("무거래(결측) 구간 비율", f"{(1 - df['is_active'].mean()) * 100:.2f}%")
    c4.metric("학습 데이터 (체결 시점만)", f"{len(train_active):,}행")

    st.markdown("### 1INCH/USD 종가 흐름 (Train / Val / Test 분할)")
    fig_price, ax = plt.subplots(figsize=(12, 4))
    ax.plot(train_raw.index, train_raw['close'], label='Train (70%)', color='#1f77b4', linewidth=1.2)
    ax.plot(val_raw.index, val_raw['close'], label='Validation (15%)', color='#ff7f0e', linewidth=1.2)
    ax.plot(test_raw.index, test_raw['close'], label='Test (15%)', color='#2ca02c', linewidth=1.2)
    ax.set_ylabel("Close Price (USD)")
    ax.set_xlabel("Datetime (UTC)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig_price)

    st.markdown("### 전처리 완료 데이터 미리보기 (`v2`)")
    st.dataframe(df.head(10), use_container_width=True)

with tab2:
    st.subheader(f"모델 학습 결과: {model_name}")
    model = get_model(model_name)
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val_act)
    test_pred = model.predict(X_test_act)

    val_rmse = np.sqrt(mean_squared_error(y_val_act, val_pred)) * 100
    val_ic = np.corrcoef(y_val_act, val_pred)[0, 1] if np.std(val_pred) > 1e-12 else 0.0
    val_dir = ((val_pred > 0) == (y_val_act > 0)).mean() * 100

    test_rmse = np.sqrt(mean_squared_error(y_test_act, test_pred)) * 100
    test_mae = mean_absolute_error(y_test_act, test_pred) * 100
    test_ic = np.corrcoef(y_test_act, test_pred)[0, 1] if np.std(test_pred) > 1e-12 else 0.0
    test_dir = ((test_pred > 0) == (y_test_act > 0)).mean() * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test RMSE", f"{test_rmse:.4f}%", delta=f"Val: {val_rmse:.4f}%", delta_color="inverse")
    m2.metric("Test MAE", f"{test_mae:.4f}%")
    m3.metric("Test IC (상관계수)", f"{test_ic:+.4f}", delta=f"Val: {val_ic:+.4f}")
    m4.metric("Test 방향 일치율", f"{test_dir:.2f}%", delta=f"Val: {val_dir:.2f}%")

    st.markdown("### 피처 계수(선형 모델) / 중요도(트리 모델)")
    if hasattr(model, 'named_steps'):
        est = list(model.named_steps.values())[-1]
        imp_series = pd.Series(est.coef_, index=FEATURE_COLS).sort_values(key=abs, ascending=True)
        chart_title = "Standardized Regression Coefficients"
    else:
        imp_series = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
        chart_title = "Feature Importances"

    fig_imp, ax = plt.subplots(figsize=(10, 5))
    colors = ['#2ca02c' if v > 0 else '#d62728' for v in imp_series.values]
    ax.barh(imp_series.index, imp_series.values, color=colors)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title(chart_title)
    ax.grid(True, axis='x', alpha=0.3)
    st.pyplot(fig_imp)

with tab3:
    st.subheader(f"테스트 구간 백테스팅 (상위 {top_pct}% 신호 진입, 왕복 수수료 {fee_pct:.2f}%)")
    
    # 백테스트 실행 (비중복 60분 보유)
    q = 1.0 - (top_pct / 100.0)
    thresh = np.quantile(model.predict(X_train), q)
    preds_all = model.predict(test_raw[FEATURE_COLS])
    active = test_raw['is_active'].values
    actual_rets = test_raw['target_ret_60m'].values
    timestamps = test_raw.index
    fee_rate = fee_pct / 100.0

    eq_gross = np.ones(len(test_raw))
    eq_net = np.ones(len(test_raw))
    trades = []

    i = 0
    while i < len(test_raw):
        if active[i] == 1 and preds_all[i] >= thresh:
            exit_i = min(i + 60, len(test_raw) - 1)
            g_r = actual_rets[i]
            n_r = g_r - fee_rate
            eq_gross[exit_i:] *= (1 + g_r)
            eq_net[exit_i:] *= (1 + n_r)
            trades.append({
                "진입 시각": timestamps[i],
                "청산 시각": timestamps[exit_i],
                "예측 수익률(%)": round(preds_all[i] * 100, 3),
                "실제 수익률(%)": round(g_r * 100, 3),
                "순수익률(%)": round(n_r * 100, 3)
            })
            i += 60
        else:
            i += 1

    bh_ret = (test_raw['close'].iloc[-1] / test_raw['close'].iloc[0] - 1) * 100
    cum_gross = (eq_gross[-1] - 1) * 100
    cum_net = (eq_net[-1] - 1) * 100
    t_df = pd.DataFrame(trades)
    win_rate = (t_df['순수익률(%)'] > 0).mean() * 100 if len(t_df) > 0 else 0.0

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("진입 임계값", f"{thresh*100:+.3f}%")
    b2.metric("총 매매 횟수", f"{len(t_df)}회")
    b3.metric("승률 (수수료 후)", f"{win_rate:.1f}%")
    b4.metric("누적 수익률 (전 / 후)", f"{cum_gross:+.2f}% / {cum_net:+.2f}%")
    b5.metric("단순 보유 (Buy & Hold)", f"{bh_ret:+.2f}%")

    fig_bt, ax = plt.subplots(figsize=(12, 5))
    bh_curve = (test_raw['close'] / test_raw['close'].iloc[0] - 1) * 100
    ax.plot(timestamps, bh_curve, label=f'Buy & Hold ({bh_ret:+.2f}%)', color='gray', linestyle='--', alpha=0.8)
    ax.plot(timestamps, (eq_gross - 1) * 100, label=f'Strategy Gross ({cum_gross:+.2f}%)', color='#1f77b4', linewidth=2)
    ax.plot(timestamps, (eq_net - 1) * 100, label=f'Strategy Net w/ {fee_pct:.2f}% Fee ({cum_net:+.2f}%)', color='#2ca02c', linewidth=2)
    ax.axhline(0, color='black', linewidth=0.8, alpha=0.5)
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_xlabel("Datetime (UTC)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig_bt)

    if len(t_df) > 0:
        st.markdown("### 개별 매매 내역")
        st.dataframe(t_df, use_container_width=True)
    else:
        st.info("현재 임계값 조건을 만족하는 매매 신호가 없습니다. 사이드바에서 상위 % 슬라이더를 넓혀보세요.")

st.caption("⚠️ 본 대시보드는 2021년 8월 약 19일 치 과거 데이터를 활용한 교육·연구용 프로젝트이며, 실제 투자 조언이 아닙니다.")
