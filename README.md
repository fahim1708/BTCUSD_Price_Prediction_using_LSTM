# BTC/USD Price Prediction using LSTM

## Project Overview
This project focuses on predicting the future price of BTC/USD cryptocurrency using a Long Short-Term Memory (LSTM) neural network. LSTMs are particularly adept at handling time series data due to their ability to learn and remember long-term dependencies, making them well-suited for financial market forecasting.

## Methodology
The prediction model is built through a series of structured steps:
1.  **Data Acquisition:** Historical OHLCV (Open, High, Low, Close, Volume) data for BTC/USD is fetched from the Kraken exchange using the `ccxt` library.
2.  **Feature Engineering:** Technical indicators such as Moving Averages (MA), Relative Strength Index (RSI), and Exponential Moving Averages (EMA) are calculated and integrated into the dataset to enrich the features for the model.
3.  **Data Preparation:** The dataset undergoes scaling using `MinMaxScaler` to normalize the values. Time sequences are then created for the LSTM model, and the data is split into training and testing sets.
4.  **Model Training:** An LSTM model, implemented with TensorFlow/Keras, is trained on the prepared data.
5.  **Evaluation:** The model's performance is assessed using key metrics like Mean Absolute Percentage Error (MAPE) for price accuracy and Directional Accuracy to evaluate the correctness of price movement predictions.
6.  **Visualization:** The actual historical prices, the model's predicted prices, and future forecasted prices are visualized to provide a clear understanding of the model's performance and outlook.

## Setup and Installation
To run this project, you'll need the following Python libraries. You can install them using pip:

```bash
%pip install ccxt
%pip install ta
%pip install tensorflow
%pip install scikit-learn
%pip install pandas
%pip install numpy
%pip install plotly
```

## Model Architecture
The LSTM model is a `Sequential` model built with TensorFlow Keras, incorporating:
*   Two LSTM layers (64 units each), with `return_sequences=True` for the first layer.
*   Two `Dropout` layers (rate 0.3) to prevent overfitting.
*   Two `Dense` layers (32 units with ReLU activation, and a final 1-unit output layer).
*   Compiled with the `adam` optimizer and `mean_squared_error` loss function.

## Results and Evaluation
After training, the model's performance on the test set yielded the following results:
*   **Price Accuracy (MAPE-based):** 99.07%
*   **Directional Accuracy:** 50.78%

The model was then used to forecast BTC/USD prices for the next 24 hours.

## Visualization
![BTC/USD Price Prediction Visualization](plot.png)

The plot the actual historical prices, the model's predictions on the test set, and the 24-hour future price forecast, allowing for an intuitive understanding of the model's performance.

## How to Run
1.  **Clone the Repository:** (If applicable)
2.  **Install Dependencies:** Run the `pip install` commands listed above.
3.  **Execute the Notebook:** Open the Jupyter Notebook (or Google Colab notebook) and run all cells sequentially.
    *   The notebook will fetch data, preprocess it, train the LSTM model, evaluate its performance, and generate future predictions along with visualizations.

## Files in This Repository
*   `BTC/USD Price Prediction using LSTM.ipynb`: The main Jupyter/Colab notebook containing all the code for data acquisition, model building, training, evaluation, and visualization.
*   `plot.png`: The image.
*   `README.md`: This file.