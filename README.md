# Google Stock Prices - Time Series Forecasting using Recurrent Neural Networks

## Introduction

This comprehensive Jupyter notebook project demonstrates advanced time series forecasting techniques for predicting Google (GOOGL) stock prices. The analysis leverages multiple Recurrent Neural Network (RNN) architectures, including Simple RNN, Long Short-Term Memory (LSTM), and Gated Recurrent Units (GRU), along with hybrid models combining these architectures.

The project serves as an educational resource for understanding:
- Time series data preprocessing for deep learning
- Implementation of various RNN architectures
- Hyperparameter tuning using Keras Tuner
- Model evaluation and comparison
- Visualization of financial time series predictions

## Dataset

The dataset consists of historical Google stock prices obtained from Yahoo Finance using the `yfinance` library. The data spans from January 1, 2010, to January 1, 2024, and includes daily stock metrics such as:
- Open price
- High price
- Low price
- Close price
- Adjusted close price
- Volume

For this analysis, we focus on the adjusted close price as the primary target variable.

## Methodology

### Data Preprocessing

1. **Data Acquisition**: Download historical stock data using `yfinance`
2. **Train/Test Split**: Divide the dataset into training (80%) and testing (20%) sets
3. **Normalization**: Apply MinMaxScaler to normalize the data between 0 and 1
4. **Windowing**: Create input sequences of 30 days (time steps) to predict the next 5 days of stock prices
5. **Reshaping**: Transform data into 3D tensors required by RNN layers: `(samples, time_steps, features)`

### Model Architectures

#### 1. Simple RNN
- Basic recurrent neural network architecture
- Multiple layers with dropout for regularization
- Hyperparameter tuning for optimal configuration

#### 2. LSTM (Long Short-Term Memory)
- Advanced RNN variant designed to handle long-term dependencies
- Forget, input, and output gates for better memory management
- Tuned hyperparameters including number of layers, units, and dropout rates

#### 3. GRU (Gated Recurrent Unit)
- Simplified version of LSTM with fewer parameters
- Reset and update gates for controlling information flow
- Often performs similarly to LSTM with faster training

#### 4. Hybrid Models
- **Stacked LSTM-GRU**: Sequential combination of LSTM and GRU layers
- **Parallel LSTM-GRU**: Parallel branches of LSTM and GRU with concatenated outputs

### Hyperparameter Tuning

All models utilize Keras Tuner's Hyperband algorithm for efficient hyperparameter optimization:
- Number of hidden layers (1-5)
- Number of units per layer (16, 32, 64, 128)
- Dropout rates (0.0-0.4)
- Learning rates (10^-4 to 10^-2)

### Training Configuration
- Loss function: Mean Absolute Error (MAE)
- Optimizer: Adam with tuned learning rates
- Early stopping to prevent overfitting
- Validation split of 10% during training

## Evaluation Metrics

Models are evaluated using:
- **Mean Absolute Error (MAE)**: Average absolute difference between predicted and actual values
- Visual comparison plots of predicted vs. actual stock prices

## Results

The table below summarizes the performance of all implemented models on the test set:

| Model                     | MAE (Test) |
| ------------------------- | ---------- |
| GRU                       | **3.195**  |
| LSTM                      | **3.323**  |
| SimpleRNN                 | **3.442**  |
| Hybrid Parallel LSTM+GRU  | **4.117**  |
| Hybrid Stacked LSTM+GRU   | **5.040**  |

### Key Findings

1. **GRU Superior Performance**: The GRU model achieved the lowest MAE, outperforming both LSTM and SimpleRNN
2. **LSTM vs SimpleRNN**: LSTM showed improvement over SimpleRNN, demonstrating the benefit of gating mechanisms
3. **Hybrid Models Underperformance**: Surprisingly, the hybrid architectures performed worse than individual models, possibly due to increased complexity and overfitting

## Requirements

### Software Prerequisites
- Python 3.7+
- Jupyter Notebook or Jupyter Lab
- VS Code (optional, for enhanced notebook experience)

### Python Libraries
- tensorflow >= 2.0.0
- keras-tuner >= 1.0.0
- pandas >= 1.0.0
- numpy >= 1.18.0
- matplotlib >= 3.0.0
- scikit-learn >= 0.22.0
- yfinance >= 0.1.0

## Installation

1. **Clone or download the repository**

2. **Create a virtual environment (recommended)**:
   ```bash
   python -m venv stock_env
   source stock_env/bin/activate  # On Windows: stock_env\Scripts\activate
   ```

3. **Install required packages**:
   ```bash
   pip install tensorflow pandas numpy matplotlib scikit-learn yfinance keras-tuner
   ```

4. **Verify installation**:
   ```python
   import tensorflow as tf
   import yfinance as yf
   print("TensorFlow version:", tf.__version__)
   ```

## Usage

1. **Launch Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```
   Or open in VS Code with Jupyter extension.

2. **Open the notebook**:
   ```
   google-stock-price-prediction-lstm-gru-rnn.ipynb
   ```

3. **Run cells sequentially**:
   - Execute cells in order from top to bottom
   - The notebook is self-contained and will download data automatically
   - Training may take several minutes depending on hardware

4. **Key sections**:
   - **Data Loading**: Fetches Google stock data from Yahoo Finance
   - **Preprocessing**: Normalizes and prepares data for modeling
   - **Model Building**: Implements and tunes each architecture
   - **Evaluation**: Compares model performance
   - **Visualization**: Plots predictions vs actual values

## Project Structure

```
├── google-stock-price-prediction-lstm-gru-rnn.ipynb  # Main notebook
├── README.md                                         # This file
└── kt_dir/                                           # Keras Tuner results (generated)
    ├── google_rnn/
    ├── google_lstm/
    └── google_gru/
```

## Expected Output

After running the notebook, you should see:
- Downloaded stock data plots
- Training progress with loss curves
- Model performance metrics (MAE values)
- Comparison plots of actual vs predicted stock prices
- Hyperparameter tuning results

## Troubleshooting

### Common Issues

1. **Keras Tuner Installation**: If you encounter issues with keras-tuner, try:
   ```bash
   pip install keras-tuner --upgrade
   ```

2. **Memory Issues**: For large datasets or complex models, ensure sufficient RAM (8GB+ recommended)

3. **Yahoo Finance Data**: If data download fails, check internet connection and try again

4. **TensorFlow GPU**: For faster training, ensure CUDA and cuDNN are properly installed for GPU support

### Performance Tips

- Use GPU acceleration if available
- Reduce epochs for faster experimentation
- Adjust batch size based on available memory
- Consider using Google Colab for cloud-based execution

## Educational Value

This project demonstrates:
- Practical application of deep learning to financial time series
- Comparison of different RNN architectures
- Importance of hyperparameter tuning
- Model evaluation techniques for regression tasks
- Data preprocessing pipelines for time series data

## Future Improvements

Potential enhancements:
- Incorporate additional features (technical indicators, sentiment analysis)
- Experiment with attention mechanisms
- Implement ensemble methods
- Add confidence intervals for predictions
- Deploy as a web application for real-time predictions

## References

- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural computation.
- Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. arXiv preprint.
- Keras Tuner Documentation: https://keras.io/keras_tuner/
- Yahoo Finance API: https://pypi.org/project/yfinance/

## License

This project is for educational purposes. Please refer to Yahoo Finance terms of service for data usage restrictions.

## Contributing

Feel free to fork this repository and experiment with different architectures or datasets. Pull requests for improvements are welcome!