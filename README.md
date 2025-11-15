# Cloudflight Data Science / AI Contest - Bird Observation Project

This repository contains solutions for the Cloudflight Data Science/AI contest, focusing on bird observation point (BOP) analysis, species classification, and arrival prediction using machine learning techniques.

## 📋 Project Overview

The project consists of 5 levels, each solving increasingly complex data science and AI challenges:

- **Level 1**: BOP Popularity Ranking - Sort bird observation points by temperature and humidity preferences
- **Level 2**: Temperature Correction & Bird Love Score Prediction - Convert Fahrenheit to Celsius and predict missing bird love scores using linear regression
- **Level 3**: Bird Species Classification (6 species, 6 flocks) - Classify bird flocks into species based on behavioral patterns
- **Level 4**: Bird Species Classification (360 flocks) - Large-scale classification with missing species prediction
- **Level 5**: BOP Arrivals Prediction - Advanced machine learning model to predict bird arrivals at observation points

## 🏗️ Project Structure

```
cccproject/
├── ex1.py              # Level 1: BOP sorting
├── ex2.py              # Level 2: Temperature conversion & regression
├── ex3.py              # Level 3: Species classification (6 flocks)
├── ex4.py              # Level 4: Species classification (360 flocks)
├── ex5.py              # Level 5: Arrivals prediction model
├── requirements.txt    # Python dependencies
│
├── level1/             # Level 1 input/output files
├── level2/             # Level 2 input/output files
├── level3/             # Level 3 input/output files
├── level4/             # Level 4 input/output files
└── level5/             # Level 5 input/output files
```

## 🚀 Quick Start

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd cccproject
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

For optimal performance (especially for Level 5), install optional packages:
```bash
pip install tqdm xgboost
```

For GPU acceleration (NVIDIA CUDA):
```bash
pip install xgboost[gpu]
```

### Running the Solutions

#### Level 1: BOP Sorting
```bash
python ex1.py
```
Processes all test cases in `level1/` and generates output files.

#### Level 2: Temperature Correction & Regression
```bash
python ex2.py
```
- Converts Fahrenheit temperatures to Celsius
- Trains a linear regression model to predict missing Bird Love Scores
- Outputs predictions to `level2/level_2_a.out`

#### Level 3: Species Classification (6 Flocks)
```bash
python ex3.py
```
Classifies 6 bird flocks into 6 species based on behavioral patterns.

#### Level 4: Species Classification (360 Flocks)
```bash
python ex4.py
```
Large-scale classification of 360 flocks with missing species prediction.

#### Level 5: Arrivals Prediction
```bash
python ex5.py
```
Advanced ML model for predicting bird arrivals at observation points.

## 📊 Level Descriptions

### Level 1: BOP Popularity Ranking
**Problem**: Sort bird observation points (BOPs) by popularity based on:
- Higher temperature is preferred
- For same temperature, lower humidity is preferred
- For ties, lower BOP ID comes first

**Solution**: Multi-criteria sorting algorithm with custom key function.

### Level 2: Temperature Correction & Bird Love Score Prediction
**Problem**: 
- Some temperatures are in Fahrenheit and need conversion to Celsius
- Predict missing "Bird Love Scores" using temperature, humidity, vegetation, insects, and urban light

**Solution**: 
- Outlier detection (>50°C) to identify Fahrenheit temperatures
- Linear regression model using scikit-learn
- Feature engineering from multiple data sources

### Level 3: Bird Species Classification (6 Species)
**Problem**: Classify 6 bird flocks into 6 species based on behavioral patterns:
- **Hurracurra Bird**: Travels through hot regions only
- **Medieval Bluetit**: Flies back through the same BOPs (cycle)
- **Flanking Blackfinch**: Always together (same set of BOPs, different order)
- **Rusty Goldhammer**: Common prefix, then split
- **Red Firefinch**: Nest together, occasionally split up
- **Sticky Wolfthroat**: Wait along Medieval Bluetit paths

**Solution**: Rule-based classification with constraint satisfaction (each species appears exactly once).

### Level 4: Bird Species Classification (360 Flocks)
**Problem**: Classify 360 flocks with missing species, following specific priority order:
1. Hurracurra Bird (temperature check)
2. Rusty Goldhammer (prefix divergence)
3. Flanking Blackfinch (always together, not cycle)
4. Red Firefinch (nest together, >75% unique paths)
5. Sticky Wolfthroat (overlaps with Medieval Bluetit, independent groups)

**Key Constraints**:
- Different Sticky Wolfthroat flocks NEVER share BOPs
- Red Firefinch always start and end at the same point
- Medieval Bluetit identified globally before classification

**Solution**: Ordered rule-based classification with global constraint tracking.

### Level 5: BOP Arrivals Prediction
**Problem**: Predict bird arrivals at observation points using historical data.

**Solution**: Advanced machine learning model with:
- Feature engineering from historical patterns
- XGBoost for GPU-accelerated training (falls back to scikit-learn)
- Time-series analysis and pattern recognition

## 🔧 Technical Details

### Algorithms & Techniques

- **Data Preprocessing**: CSV parsing, outlier detection, temperature conversion
- **Machine Learning**: 
  - Linear Regression (Level 2)
  - K-Nearest Neighbors (Level 3)
  - Random Forest (Level 4)
  - XGBoost (Level 5)
- **Rule-Based Classification**: Pattern matching for behavioral rules
- **Constraint Satisfaction**: Global constraints for species classification

### Key Features

- **GPU Acceleration**: Optional XGBoost GPU support for faster training
- **Progress Tracking**: tqdm progress bars for long-running operations
- **Modular Design**: Each level is self-contained and independently runnable

## 📝 Input/Output Format

### Level 1
- **Input**: CSV with `BOP, Temperature [°C], Humidity [%]`
- **Output**: Space-separated BOP IDs sorted by popularity

### Level 2
- **Input**: 
  - `all_data_from_level_1.in` - Temperature and humidity data
  - `level_2_a.in` - Features and known/missing Bird Love Scores
- **Output**: CSV with `BOP,Bird Love Score [<3]` for missing values

### Level 3 & 4
- **Input**: 
  - Flock data with paths and species (or "missing")
  - Temperature data
  - Species list
- **Output**: CSV with `Flock ID,Species`

### Level 5
- **Input**: Historical arrival data
- **Output**: Predicted arrivals

## 🧪 Testing

Each level includes sample test cases in their respective directories:
- `level1/level_1_sample.in` / `level_1_sample.out`
- `level2/level_2_sample.in` / `level_2_sample.out`
- `level3/level_3_sample.in` / `level_3_sample.out`
- `level4/level_4_sample.in` / `level_4_sample.out`
- `level5/level_5_sample.out`

## 📦 Dependencies

### Required
- `numpy>=1.20.0` - Numerical computations
- `pandas>=1.3.0` - Data manipulation
- `scikit-learn>=1.0.0` - Machine learning algorithms

### Optional (Recommended)
- `tqdm>=4.60.0` - Progress bars
- `xgboost>=1.6.0` - GPU-accelerated gradient boosting (Level 5)

## 🎯 Performance Notes

- **Level 1-4**: Fast execution (< 1 second per test case)
- **Level 5**: Training time depends on data size and hardware:
  - CPU only: ~5-10 minutes
  - With GPU: ~1-2 minutes
  - Falls back to CPU if GPU unavailable

## 🤝 Contributing

This is a contest submission. For questions or issues, please refer to the contest guidelines.

## 📄 License

This project is part of the Cloudflight Data Science/AI Contest.

## 👤 Author

Contest submission for Cloudflight Data Science/AI Contest.

---

**Note**: This project was developed as part of a competitive data science challenge. All solutions are optimized for accuracy and performance within the contest constraints.

