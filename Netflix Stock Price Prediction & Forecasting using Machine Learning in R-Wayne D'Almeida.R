# To write program in R for	Netflix Stock Price Prediction & Forecasting using Machine Learning in R

# =====================================================
# I. To Install the Required Packages
# =====================================================

# Run install.packages() only once
#install.packages(c("caret","randomForest","xgboost","TTR","lubridate","ggplot2","tidyr"))

# =================================
# II. To Load the Required Packages
# =================================

library(caret)
library(randomForest)
library(xgboost)
library(TTR)
library(lubridate)
library(ggplot2)
library(tidyr)

# ===============================================
# III. To Load the dataset and Read the file path
# ===============================================

netflix <- read.csv(
  "C:/Users/Wandon/Desktop/General/Dvoc/Dvoc/R--programming/R -Programming Project Work/(NFLX) Stock Price 2002-2025.csv",
  stringsAsFactors = FALSE
)

# =====================================================
# IV. To Format the Date in a proper Sequence
# =====================================================

netflix$Date <- as.Date(netflix$Date, format = "%d-%b-%y")
netflix <- netflix[!is.na(netflix$Date), ]

# =====================================================
# V. Convert Price Columns to Numeric
# =====================================================

numeric_cols <- c("Open","High","Low","Close","Adj.Close","Volume")

for(col in numeric_cols){
  netflix[[col]] <- as.numeric(gsub(",", "", netflix[[col]]))
}

netflix <- na.omit(netflix)

# =====================================================
# VI. To Sort the given Data by Date
# =====================================================

netflix <- netflix[order(netflix$Date), ]

# =====================================================
# VII. To Create Technical Indicators
# =====================================================

netflix$SMA10 <- SMA(netflix$Close, n = 10)
netflix$SMA50 <- SMA(netflix$Close, n = 50)
netflix$RSI   <- RSI(netflix$Close, n = 14)

# =====================================================
# VIII.To  Create Lag Features (Prevents Data Leakage)
# =====================================================

netflix$Lag_Close <- lag(netflix$Close, 1)
netflix$Lag_SMA10 <- lag(netflix$SMA10, 1)
netflix$Lag_SMA50 <- lag(netflix$SMA50, 1)
netflix$Lag_RSI   <- lag(netflix$RSI, 1)
netflix$Lag_Volume <- lag(netflix$Volume, 1)

netflix <- na.omit(netflix)

# =============================================================
# IX. To test the data by using Train-Test Split (80-20) method
# =============================================================

set.seed(123)

split_index <- floor(0.8 * nrow(netflix))

train_data <- netflix[1:split_index, ]
test_data  <- netflix[(split_index+1):nrow(netflix), ]

# =====================================================
# X.To check the data using the  Random Forest Model
# =====================================================

rf_model <- randomForest(
  Close ~ Lag_Close + Lag_SMA10 + Lag_SMA50 + Lag_RSI + Lag_Volume,
  data = train_data,
  ntree = 300
)

rf_pred <- predict(rf_model, test_data)

# Performance Metrics
rmse_rf <- sqrt(mean((rf_pred - test_data$Close)^2))
mae_rf  <- mean(abs(rf_pred - test_data$Close))
r2_rf   <- cor(rf_pred, test_data$Close)^2

cat("Random Forest Performance:\n")
cat("RMSE:", rmse_rf, "\n")
cat("MAE :", mae_rf, "\n")
cat("R2  :", r2_rf, "\n\n")

# Feature Importance (RF)
varImpPlot(rf_model)

# =====================================================
# XI.To check the data using the XGBoost Model
# =====================================================

features <- c("Lag_Close","Lag_SMA10","Lag_SMA50","Lag_RSI","Lag_Volume")

train_x <- as.matrix(train_data[, features])
test_x  <- as.matrix(test_data[, features])

colnames(train_x) <- features
colnames(test_x)  <- features

train_y <- train_data$Close
test_y  <- test_data$Close

xgb_model <- xgboost(
  data = train_x,
  label = train_y,
  nrounds = 300,
  objective = "reg:squarederror",
  verbose = 0
)

xgb_pred <- predict(xgb_model, test_x)

# Performance Metrics
rmse_xgb <- sqrt(mean((xgb_pred - test_y)^2))
mae_xgb  <- mean(abs(xgb_pred - test_y))
r2_xgb   <- cor(xgb_pred, test_y)^2

cat("XGBoost Performance:\n")
cat("RMSE:", rmse_xgb, "\n")
cat("MAE :", mae_xgb, "\n")
cat("R2  :", r2_xgb, "\n\n")

# Feature Importance (XGB)
importance_matrix <- xgb.importance(
  feature_names = colnames(train_x),
  model = xgb_model
)

print(importance_matrix)
xgb.plot.importance(importance_matrix)

# =====================================================
# XII. Visualization: Actual vs Predicted
# =====================================================

comparison <- data.frame(
  Date = test_data$Date,
  Actual = test_data$Close,
  RandomForest = rf_pred,
  XGBoost = xgb_pred
)

comparison_long <- pivot_longer(
  comparison,
  cols = -Date,
  names_to = "Model",
  values_to = "Price"
)

#===============================================
#XIII.To represen the data in a graphical manner
#===============================================



ggplot(comparison_long, aes(x = Date, y = Price, color = Model)) +
  geom_line(size = 1) +
  labs(
    title = "Netflix Stock Price Prediction: Actual vs ML Models",
    x = "Date",
    y = "Closing Price"
  ) +
  theme_minimal() +
  theme(legend.position = "left") +
  scale_color_manual(
    values = c(
      "Actual" = "red",
      "RandomForest" = "blue",
      "XGBoost" = "yellow"
    )
  )
