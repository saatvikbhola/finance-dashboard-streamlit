import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.colors as pco
import plotly.graph_objs as go
import plotly.express as px
from st_aggrid import AgGrid
from sklearn.manifold import MDS
from utils import nifty_50_symbols, sector_mapping
from datetime import datetime, timedelta
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="NIFTY50 Dashboard", layout='wide', page_icon="📈",)

# Load stock data from CSV
@st.cache_data
def load_data_from_csv(file_path):
    data = pd.read_csv(file_path, header=[0, 1], index_col=0, parse_dates=True)
    return data

@st.cache_data
def get_nifty50_index_data(period='1y'):
    nifty50 = yf.Ticker("^NSEI")  # NIFTY50 index ticker symbol
    hist_data = nifty50.history(period=period)
    return hist_data

#fetches real time data
@st.cache_data
def get_nifty50_index_RT_data(period='1d', interval='1m'):
    nifty50_RT = yf.Ticker("^NSEI")
    hist_data = nifty50_RT.history(period=period,interval=interval)
    return hist_data

@st.cache_data
def calculate_daily_returns(data, column='Close'):
    daily_returns = data[column].pct_change().dropna()  # Calculate percentage change
    return daily_returns


def calculate_log_returns(data, column='Close'):
    log_returns = np.log(data[column] / data[column].shift(1)).dropna()
    return log_returns

@st.cache_data
def calculate_log_returns1(data):
    log_returns = np.log(data / data.shift(1)).dropna()
    return log_returns

@st.cache_data
def calculate_correlation_matrix(data):
    return data.corr()

def calculate_distance_matrix(corr_matrix):
    return np.sqrt(2 * (1 - corr_matrix))

def perform_mds(distance_matrix):
    if distance_matrix.isnull().values.any():
        st.error("Distance matrix contains NaN values. Please check input data.")
        return None  # Return None if there are NaN values

    try:
        mds = MDS(n_components=3, dissimilarity="precomputed", random_state=42)
        mds_coordinates = mds.fit_transform(distance_matrix)
        return mds_coordinates
    except Exception as e:
        st.error(f"Error performing MDS: {e}")
        return None

@st.cache_data
def load_mds_with_clusters(file_path):
    return pd.read_csv(file_path)

mds_data = load_mds_with_clusters('mds_with_clusters(.csv')



# Sidebar Layout
with st.sidebar:
    st.title("Menu")

    st.markdown(
    """
    <style>
    .stButton button {
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True
    )

    if 'page' not in st.session_state:
        st.session_state.page='Dashboard'

    if st.button('Dashboard'):
        st.session_state.page= "Dashboard"
    if st.button('Specific Stock'):
        st.session_state.page= "Specific Stock"
    if st.button('Historical Data'):
        st.session_state.page= "Historical Data"
    
    st.write("Data source: Yahoo Finance, NSE India")



# Load data from the CSV file
nifty_data = load_data_from_csv('Nifty50_1y_data.csv')
# Page 1: All Stocks Overview
if st.session_state.page == "Dashboard":
    st.header("NIFTY50 Index - All Stocks Overview")

    
    # Duration selection
    cols1 = st.columns([3, 1])
    with cols1[0]:
        # Add duration selection buttons
        period = st.radio(
            "Select Duration",
            options=["Real Time", "1mo", "3mo", "6mo", "1y", "2y", "5y"],
            index=3,
            horizontal=True
        )

    with cols1[1]:
        st.write(" ")
        st.write(" ")
        show_candlestick = st.checkbox("Show Candlestick Chart", value=False)

    # Fetch data based on the selected period
    if period == "Real Time":
        nifty50_data = get_nifty50_index_RT_data(period='1d', interval='1m')
    else:
        nifty50_data = get_nifty50_index_data(period=period)

    # Layout for metrics and main chart
    cols = st.columns([3, 1])
    with cols[0]:
        fig_nifty50 = go.Figure()

        # Plot NIFTY50 index time series
        if show_candlestick:
            fig_nifty50.add_trace(go.Candlestick(
                x=nifty50_data.index,
                open=nifty50_data['Open'],
                high=nifty50_data['High'],
                low=nifty50_data['Low'],
                close=nifty50_data['Close'],
                increasing_line_color='green',
                decreasing_line_color='red'
            ))
            fig_nifty50.update_layout(title="NIFTY50 Index Candlestick Plot")
        else:
            fig_nifty50.add_trace(go.Scatter(
                x=nifty50_data.index,
                y=nifty50_data['Close'],
                mode='lines',
                name='Close Price'
            ))
            fig_nifty50.update_layout(title="NIFTY50 Index Close Price Over Time")

        fig_nifty50.update_layout(
            xaxis_title="Date",
            yaxis_title="Price (INR)"
        )
        st.plotly_chart(fig_nifty50)

    # Display metrics
    close = nifty50_data['Close'].iloc[-1]
    high = nifty50_data['High'].iloc[-1]
    open_price = nifty50_data['Open'].iloc[-1]
    low = nifty50_data['Low'].iloc[-1]

    with cols[1]:
        st.metric("Open", f"{open_price:.2f} INR")
        st.metric("Close", f"{close:.2f} INR")
        st.metric("Low", f"{low:.2f} INR")
        st.metric("High", f"{high:.2f} INR")

    st.divider()
    st.header(f"Analysis of Stocks in the NIFTY50 Index")

    # Time Series Plot
    st.subheader("Time Series Plot")
    with st.container():
        fig = go.Figure()
        for symbol in nifty_data.columns.levels[0]:
            fig.add_trace(go.Scatter(
                x=nifty_data.index,
                y=nifty_data[(symbol, 'Close')],
                mode='lines',
                name=f'{symbol}'
            ))

        fig.update_layout(
            title=f"Time Series ",
            xaxis_title="Date",
            yaxis_title="Price (INR)",
            height=500
        )
        st.plotly_chart(fig)

    # Log Returns Plot
    st.subheader("Log Returns Plot")
    with st.container():
        close_prices = nifty_data.xs('Close', level=1, axis=1)
        log_returns = calculate_log_returns1(close_prices)

        log_returns_fig = go.Figure()
        for symbol in log_returns.columns:
            log_returns_fig.add_trace(go.Scatter(
                x=log_returns.index,
                y=log_returns[symbol],
                mode='lines',
                name=f'{symbol}'
            ))

        log_returns_fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Log Returns",
            height=500
        )
        st.plotly_chart(log_returns_fig)

    # Heatmaps: Correlation and Distance
    st.subheader("Heatmaps")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Correlation Heatmap")
        corr_matrix = calculate_correlation_matrix(close_prices.pct_change().dropna())
        corr_fig = px.imshow(
            corr_matrix,
            color_continuous_scale='jet',
            zmin=-1,
            zmax=1
        )
        corr_fig.update_layout(xaxis_title="Stocks", yaxis_title="Stocks")
        st.plotly_chart(corr_fig)

    with col2:
        st.write("Distance Heatmap")
        dist_matrix = calculate_distance_matrix(corr_matrix)
        dist_fig = px.imshow(dist_matrix, color_continuous_scale='jet')
        dist_fig.update_layout(xaxis_title="Stocks", yaxis_title="Stocks")
        st.plotly_chart(dist_fig)


    st.write(" ")
    st.write(" ")
    st.write(" ")
    close_prices = nifty_data.xs('Close', level=1, axis=1)
    daily_returns = close_prices.pct_change().dropna()

    correlation_matrix = calculate_correlation_matrix(daily_returns)
    distance_matrix = calculate_distance_matrix(correlation_matrix)

    cols2 = st.columns(2,gap="large")

    with cols2[0]:
        st.subheader("MDS Plot")
    with cols2[1]:
        st.subheader("MDS Plot with Kmeans Clustering")

    cols3 = st.columns(2,gap="large")

    with cols3[0]:
        # Perform MDS and plot the results
        mds_coordinates = perform_mds(distance_matrix)
        mds_df = pd.DataFrame(mds_coordinates, index=daily_returns.columns, columns=['X', 'Y', 'Z'])

        with st.container(border=True):
            # Create the 3D MDS Plot
            mds_3d_fig = go.Figure(data=[go.Scatter3d(
                x=mds_df['X'],
                y=mds_df['Y'],
                z=mds_df['Z'],
                mode='text',
                text=mds_df.index,
                marker=dict(size=5, color='blue')
            )])

            mds_3d_fig.update_layout(
                scene=dict(
                    xaxis_title="MDS Dimension 1",
                    yaxis_title="MDS Dimension 2",
                    zaxis_title="MDS Dimension 3"
                ),
                height = 500
            )

            st.plotly_chart(mds_3d_fig)


    with cols3[1]:
        if 'Cluster' in mds_data.columns:
            
            viridis_colors = pco.sample_colorscale('Viridis', [i / (mds_data['Cluster'].nunique() - 1) for i in range(mds_data['Cluster'].nunique())])

            # Create a list of colors for text based on cluster
            text_colors = [viridis_colors[cluster] for cluster in mds_data['Cluster']]

            # Visualizing the clusters in a 3D plot
            with st.container(border=True):
                mds_3d_fig_cluster = go.Figure(data=[go.Scatter3d(
                    x=mds_data['X'],
                    y=mds_data['Y'],
                    z=mds_data['Z'],
                    mode='text',
                    text=mds_data['Stock Symbol'],  # Use the correct column for labels
                    textposition='top center',  # Position of the text labels
                    textfont=dict(size=12, color=text_colors)  # Set colors for text labels based on clusters
                )])

                mds_3d_fig_cluster.update_layout(
                    scene=dict(
                        xaxis_title="MDS Dimension 1",
                        yaxis_title="MDS Dimension 2",
                        zaxis_title="MDS Dimension 3"
                    ),
                    height = 500
                )

                st.plotly_chart(mds_3d_fig_cluster)


# Page 2: Specific Stock Analysis
elif st.session_state.page == "Specific Stock":
    st.header("Specific Stock Analysis - NIFTY50")

    col21, col22 = st.columns(2)
    with col21:
        # Sidebar input for specific stock selection
        stock_options = nifty_data.columns.levels[0].tolist()
        selected_stocks = st.multiselect("Select stocks", stock_options, default=stock_options[:1])
    with col22:
        # Choose data options to display
        data_options = st.multiselect("Select data to show", ['Open', 'Close', 'High', 'Low', 'Volume'], default='Close')
        
    show_log_returns = st.checkbox("Show Log Returns?", value=False)

    for selected_stock in selected_stocks:    
        if selected_stock in nifty_data.columns.levels[0]:
            stock_data = nifty_data[selected_stock].dropna()

            # Create Plotly figure for stock time series
            fig = go.Figure()
            option_colors = {
                'Open': 'orange',
                'Close': 'green',
                'High': 'blue',
                'Low': 'red',
                'Volume': 'purple'
            }

            for option in data_options:
                if option in stock_data.columns:
                    fig.add_trace(go.Scatter(
                        x=stock_data.index,
                        y=stock_data[option],
                        mode='lines',
                        name=f'{option}',
                        line=dict(color=option_colors.get(option, 'black'))
                    ))

            yaxis_label = "Price (INR)"
            if 'Volume' in data_options:
                yaxis_label = "Price/Volume"

            # Customize the layout
            fig.update_layout(
                title=f"{selected_stock} Time Series - Selected Data",
                xaxis_title="Date",
                yaxis_title=yaxis_label,
                hovermode="x unified"
            )

            # Display plot and log returns (if selected)
            if show_log_returns and 'Close' in stock_data.columns:
                log_returns = calculate_log_returns(stock_data, 'Close')
                log_returns_fig = go.Figure()

                log_returns_fig.add_trace(go.Scatter(
                    x=log_returns.index,
                    y=log_returns,
                    mode='lines',
                    name=f'Log Returns'
                ))

                log_returns_fig.update_layout(
                    title=f'{selected_stock} Log Returns',
                    xaxis_title="Date",
                    yaxis_title="Log Returns",
                    hovermode="x unified"
                )

                # Display side-by-side charts
                col23, col24 = st.columns(2)
                col23 = col23.container(border=True)
                col24 = col24.container(border=True)
                with col23:
                    st.plotly_chart(fig)
                with col24:
                    st.plotly_chart(log_returns_fig)

            else:
                st.plotly_chart(fig)


# Page 3: Historical Data
elif st.session_state.page == "Historical Data":
    st.header("Historical Data")
    st.write(" ")
    st.write(" ")

    col31, col32 = st.columns(2)
    col33, col34 = st.columns(2)

    with col31:
        # Date range picker
        start_date = st.date_input("Start Date", value=datetime(2023, 1, 1))
    with col32:
        end_date = st.date_input("End Date", value=datetime(2023, 12, 31))

    with col33:
        # Select stock
        selected_stock = st.selectbox("Select a Stock", nifty_50_symbols)
    with col34:
        st.write(" ")
        st.write(" ")
        fetch_bt = st.button("Fetch Data")

    # Fetch data for selected stock
    if fetch_bt:
        stock_data = yf.download(selected_stock, start=start_date, end=end_date)
        if not stock_data.empty:
            st.write(" ")
            st.write(" ")
            st.write(f"Historical data for {selected_stock}")

            # Create a single column layout to center the DataFrame
            col35 = st.columns(1)[0]  # Create a single column
            stock_data.reset_index(inplace = True)
            with col35:
                AgGrid(stock_data)

                # Add a download button
                csv = stock_data.to_csv(index=False)  # Convert DataFrame to CSV format
                st.download_button(
                    label="Download Data as CSV",
                    data=csv,
                    file_name=f"{selected_stock}_historical_data.csv",
                    mime="text/csv"
                )

        else:
            st.warning("No data found for the selected date range.")
