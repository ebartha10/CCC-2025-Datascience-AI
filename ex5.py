"""
BOP Arrivals Prediction Model - GPU Optimized

REQUIRED PACKAGES (install with pip):
    pip install numpy pandas scikit-learn

OPTIONAL PACKAGES (recommended for better performance):
    # For progress bars (highly recommended)
    pip install tqdm
    
    # For GPU acceleration (highly recommended for faster training)
    pip install xgboost
    
    # For GPU support with CUDA (NVIDIA GPUs only)
    # Option 1: Pre-built binary (easiest)
    pip install xgboost[gpu]
    
    # Option 2: Build from source with CUDA support
    # See: https://xgboost.readthedocs.io/en/latest/build.html

INSTALLATION COMMANDS:
    # Minimum installation (CPU only, no progress bars)
    pip install numpy pandas scikit-learn
    
    # Recommended installation (with progress bars and GPU support)
    pip install numpy pandas scikit-learn tqdm xgboost
    
    # Full installation with GPU support (NVIDIA CUDA)
    pip install numpy pandas scikit-learn tqdm xgboost[gpu]

NOTE: If XGBoost is not installed, the code will fall back to scikit-learn models (slower).
      If tqdm is not installed, progress bars will be replaced with simple text updates.
"""

import csv
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.metrics import mean_absolute_error
import warnings
import time
from datetime import datetime
warnings.filterwarnings('ignore')

# Try to import tqdm for progress bars
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("⚠ tqdm not available. Install with: pip install tqdm (for progress bars)")
    # Simple progress bar fallback
    def tqdm(iterable, desc=None, total=None, **kwargs):
        if desc:
            print(f"{desc}...")
        return iterable

# Try to import XGBoost with GPU support, fallback to CPU if not available
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
    print("✓ XGBoost available - will use GPU if configured")
except ImportError:
    print("⚠ XGBoost not available. Install with: pip install xgboost (for GPU acceleration)")
    print("   For CUDA GPU support: pip install xgboost[gpu]")
    XGBOOST_AVAILABLE = False
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

def load_level5_data(filename):
    """Load level 5 data into a pandas DataFrame"""
    start_time = time.time()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading level 5 data...")
    df = pd.read_csv(filename, encoding='utf-8')
    
    # Handle encoding issues with column names
    cols = df.columns.tolist()
    insects_col = None
    for col in cols:
        if 'Insects' in col or 'Delta' in col:
            insects_col = col
            break
    
    df['Day'] = df['Day'].astype(int)
    df['BOP'] = df['BOP'].astype(int)
    
    # Handle missing values - replace 'missing' with NaN, then fill or drop
    df['Arrivals'] = pd.to_numeric(df['Arrivals'], errors='coerce')
    df['Occupancy'] = pd.to_numeric(df['Occupancy'], errors='coerce')
    df['Wind X [m/s]'] = pd.to_numeric(df['Wind X [m/s]'], errors='coerce')
    df['Wind Y [m/s]'] = pd.to_numeric(df['Wind Y [m/s]'], errors='coerce')
    
    if insects_col:
        df['Insects'] = pd.to_numeric(df[insects_col], errors='coerce')
    else:
        df['Insects'] = 0.0
    
    # Fill missing values with 0 or forward fill for time series
    df['Arrivals'] = df['Arrivals'].fillna(0)
    df['Occupancy'] = df['Occupancy'].fillna(0)
    df['Wind X [m/s]'] = df['Wind X [m/s]'].fillna(0)
    df['Wind Y [m/s]'] = df['Wind Y [m/s]'].fillna(0)
    df['Insects'] = df['Insects'].fillna(0)
    
    # Convert to float after filling
    df['Arrivals'] = df['Arrivals'].astype(float)
    df['Occupancy'] = df['Occupancy'].astype(float)
    df['Wind X [m/s]'] = df['Wind X [m/s]'].astype(float)
    df['Wind Y [m/s]'] = df['Wind Y [m/s]'].astype(float)
    df['Insects'] = df['Insects'].astype(float)
    
    elapsed = time.time() - start_time
    print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ Loaded {len(df)} rows, days {df['Day'].min()}-{df['Day'].max()} ({elapsed:.1f}s)")
    return df

def load_path_data(filename):
    """Load path data from level 4 to understand BOP visit patterns"""
    start_time = time.time()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading path data from level 4...")
    bop_visit_counts = defaultdict(int)
    bop_visit_frequency = defaultdict(int)
    
    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        for row in tqdm(rows, desc="  Processing paths", disable=not TQDM_AVAILABLE):
            path = [int(x) for x in row['BOP Path'].split()]
            for bop in path:
                bop_visit_counts[bop] += 1
            # Count unique visits per path
            unique_bops = set(path)
            for bop in unique_bops:
                bop_visit_frequency[bop] += 1
    
    elapsed = time.time() - start_time
    print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ Found visit data for {len(bop_visit_counts)} BOPs ({elapsed:.1f}s)")
    return bop_visit_counts, bop_visit_frequency

def create_time_features(bop_data_array, bop_days_array, target_day):
    """Create time-based features - ultra-fast version"""
    if len(bop_data_array) == 0:
        return None
    
    features = []
    arrivals = bop_data_array
    n = len(arrivals)
    
    # Only use most important windows (7, 30 days) - skip 14 to save time
    for window in [7, 30]:
        if n >= window:
            recent = arrivals[-window:]
            features.append(np.mean(recent))
            features.append(np.max(recent))
            features.append(np.min(recent))
        else:
            features.extend([np.mean(arrivals), np.max(arrivals), np.min(arrivals)] if n > 0 else [0, 0, 0])
    
    # Single trend feature (7-day) - simplified
    if n >= 14:
        features.append(np.mean(arrivals[-7:]) - np.mean(arrivals[-14:-7]))
    else:
        features.append(0)
    
    # Simple momentum
    if n >= 2:
        features.append(arrivals[-1] - arrivals[-2])
    else:
        features.append(0)
    
    # Day of week and month patterns
    day_in_week = (target_day % 7) + 1
    day_in_month = (target_day % 30) + 1
    features.append(day_in_week)
    features.append(day_in_month)
    
    # Historical average for same day of week - simplified (no mask if not enough data)
    if n >= 7:
        same_dow_mask = (bop_days_array % 7) == (day_in_week - 1)
        same_dow_arrivals = arrivals[same_dow_mask]
        if len(same_dow_arrivals) > 0:
            features.append(np.mean(same_dow_arrivals[-4:]) if len(same_dow_arrivals) >= 4 else np.mean(same_dow_arrivals))
        else:
            features.append(np.mean(arrivals))
    else:
        features.append(np.mean(arrivals) if n > 0 else 0)
    
    # Overall mean only (skip max to save time)
    features.append(np.mean(arrivals) if n > 0 else 0)
    
    return features

def create_environmental_features(df, day, bop, is_future_day=False):
    """Create environmental features for a specific day and BOP"""
    # Get environmental data for this BOP on recent days
    bop_data = df[df['BOP'] == bop].sort_values('Day')
    
    if len(bop_data) == 0:
        return [0] * 10
    
    # For future days, use most recent data; otherwise use data up to that day
    if is_future_day:
        recent = bop_data.tail(7)
        # For wind (same for all BOPs on a day), use most recent day's wind
        max_day = df['Day'].max()
        last_day_data = df[df['Day'] == max_day]
        if len(last_day_data) > 0:
            wind_x = last_day_data['Wind X [m/s]'].iloc[0]
            wind_y = last_day_data['Wind Y [m/s]'].iloc[0]
        else:
            wind_x = recent['Wind X [m/s]'].mean() if len(recent) > 0 else 0
            wind_y = recent['Wind Y [m/s]'].mean() if len(recent) > 0 else 0
    else:
        # Use data up to this day
        day_data = df[(df['Day'] == day) & (df['BOP'] == bop)]
        if len(day_data) > 0:
            wind_x = day_data['Wind X [m/s]'].iloc[0]
            wind_y = day_data['Wind Y [m/s]'].iloc[0]
        else:
            recent = bop_data.tail(7)
            wind_x = recent['Wind X [m/s]'].mean() if len(recent) > 0 else 0
            wind_y = recent['Wind Y [m/s]'].mean() if len(recent) > 0 else 0
    
    recent = bop_data.tail(7)
    
    features = [
        wind_x,
        wind_y,
        recent['Insects'].mean() if len(recent) > 0 else 0,
        recent['Occupancy'].mean() if len(recent) > 0 else 0,
        recent['Wind X [m/s]'].std() if len(recent) > 1 else 0,
        recent['Wind Y [m/s]'].std() if len(recent) > 1 else 0,
        recent['Insects'].std() if len(recent) > 1 else 0,
        recent['Occupancy'].std() if len(recent) > 1 else 0,
        recent['Insects'].max() if len(recent) > 0 else 0,
        recent['Occupancy'].max() if len(recent) > 0 else 0,
    ]
    
    return features

def extract_features_for_prediction_optimized(bop_data_dict, bop, day, bop_visit_counts, bop_visit_frequency, 
                                               df_last_day_wind, is_future_day=False):
    """Extract all features for predicting arrivals - optimized version using pre-computed data"""
    features = []
    
    # Get BOP data (pre-computed arrays)
    if bop in bop_data_dict:
        bop_days = bop_data_dict[bop]['days']
        bop_arrivals = bop_data_dict[bop]['arrivals']
        bop_wind_x = bop_data_dict[bop]['wind_x']
        bop_wind_y = bop_data_dict[bop]['wind_y']
        bop_insects = bop_data_dict[bop]['insects']
        bop_occupancy = bop_data_dict[bop]['occupancy']
        
        # Filter to historical data only (up to but not including current day)
        hist_mask = bop_days < day
        hist_days = bop_days[hist_mask]
        hist_arrivals = bop_arrivals[hist_mask]
    else:
        hist_days = np.array([])
        hist_arrivals = np.array([])
        bop_wind_x = np.array([])
        bop_wind_y = np.array([])
        bop_insects = np.array([])
        bop_occupancy = np.array([])
    
    # Time-based features (pass target_day for better day-of-week/month patterns)
    time_features = create_time_features(hist_arrivals, hist_days, day)
    if time_features is None:
        return None
    features.extend(time_features)
    
    # Environmental features - optimized
    if is_future_day:
        # Use most recent data
        if len(bop_wind_x) > 0:
            wind_x = bop_wind_x[-1] if len(bop_wind_x) > 0 else df_last_day_wind['wind_x']
            wind_y = bop_wind_y[-1] if len(bop_wind_y) > 0 else df_last_day_wind['wind_y']
        else:
            wind_x = df_last_day_wind['wind_x']
            wind_y = df_last_day_wind['wind_y']
        
        recent_insects = bop_insects[-7:] if len(bop_insects) >= 7 else bop_insects
        recent_occupancy = bop_occupancy[-7:] if len(bop_occupancy) >= 7 else bop_occupancy
    else:
        # Use data for this specific day if available
        day_mask = hist_days == day
        if np.any(day_mask):
            idx = np.where(day_mask)[0][0]
            wind_x = bop_wind_x[idx]
            wind_y = bop_wind_y[idx]
        else:
            recent = bop_wind_x[-7:] if len(bop_wind_x) >= 7 else bop_wind_x
            wind_x = np.mean(recent) if len(recent) > 0 else 0
            wind_y = np.mean(bop_wind_y[-7:]) if len(bop_wind_y) >= 7 else (np.mean(bop_wind_y) if len(bop_wind_y) > 0 else 0)
        
        recent_insects = bop_insects[-7:] if len(bop_insects) >= 7 else bop_insects
        recent_occupancy = bop_occupancy[-7:] if len(bop_occupancy) >= 7 else bop_occupancy
    
    env_features = [
        wind_x,
        wind_y,
        np.mean(recent_insects) if len(recent_insects) > 0 else 0,
        np.mean(recent_occupancy) if len(recent_occupancy) > 0 else 0,
        np.std(bop_wind_x[-7:]) if len(bop_wind_x) > 1 else 0,
        np.std(bop_wind_y[-7:]) if len(bop_wind_y) > 1 else 0,
        np.std(recent_insects) if len(recent_insects) > 1 else 0,
        np.std(recent_occupancy) if len(recent_occupancy) > 1 else 0,
        np.max(recent_insects) if len(recent_insects) > 0 else 0,
        np.max(recent_occupancy) if len(recent_occupancy) > 0 else 0,
    ]
    features.extend(env_features)
    
    # Path-based features (raw only, no normalization to save time)
    features.append(bop_visit_counts.get(bop, 0))
    features.append(bop_visit_frequency.get(bop, 0))
    
    # BOP ID (normalized)
    features.append(bop / 2500.0)
    
    # Day features
    day_in_week = (day % 7) + 1
    day_in_month = (day % 30) + 1
    features.append(day)
    features.append(day_in_week)
    features.append(day_in_month)
    
    # Simplified lag features (only lag 1 and 7 - skip 14 to save time)
    if len(hist_days) > 0:
        # Create lookup dict for O(1) access
        day_to_arrival = dict(zip(hist_days, hist_arrivals))
        for lag in [1, 7]:
            lag_day = day - lag
            features.append(day_to_arrival.get(lag_day, 0))
    else:
        features.extend([0, 0])
    
    # Simplified occupancy features (mean only, skip max)
    if len(hist_days) > 0 and len(bop_occupancy) > 0:
        hist_occupancy = bop_occupancy[hist_mask]
        if len(hist_occupancy) > 0:
            recent_occ = hist_occupancy[-7:] if len(hist_occupancy) >= 7 else hist_occupancy
            features.append(np.mean(recent_occ))
        else:
            features.append(0)
    else:
        features.append(0)
    
    # Simplified insects features (mean only)
    if len(hist_days) > 0 and len(bop_insects) > 0:
        hist_insects = bop_insects[hist_mask]
        if len(hist_insects) > 0:
            recent_insects = hist_insects[-7:] if len(hist_insects) >= 7 else hist_insects
            features.append(np.mean(recent_insects))
        else:
            features.append(0)
    else:
        features.append(0)
    
    return features

def prepare_training_data(df, bop_visit_counts, bop_visit_frequency):
    """Prepare training data for regression model - highly optimized version"""
    start_time = time.time()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Preparing training data...")
    
    # Pre-compute BOP data into numpy arrays for fast access
    print(f"[{datetime.now().strftime('%H:%M:%S')}]   Pre-computing BOP data structures...")
    prep_start = time.time()
    df_sorted = df.sort_values(['BOP', 'Day']).copy()
    unique_bops = df['BOP'].unique()
    
    bop_data_dict = {}
    for bop in unique_bops:
        bop_mask = df_sorted['BOP'] == bop
        bop_data = df_sorted[bop_mask]
        bop_data_dict[bop] = {
            'days': bop_data['Day'].values,
            'arrivals': bop_data['Arrivals'].values,
            'wind_x': bop_data['Wind X [m/s]'].values,
            'wind_y': bop_data['Wind Y [m/s]'].values,
            'insects': bop_data['Insects'].values,
            'occupancy': bop_data['Occupancy'].values,
        }
    
    # Get last day wind data for future predictions
    last_day = df['Day'].max()
    last_day_data = df[df['Day'] == last_day]
    df_last_day_wind = {
        'wind_x': last_day_data['Wind X [m/s]'].iloc[0] if len(last_day_data) > 0 else 0,
        'wind_y': last_day_data['Wind Y [m/s]'].iloc[0] if len(last_day_data) > 0 else 0,
    }
    prep_elapsed = time.time() - prep_start
    print(f"[{datetime.now().strftime('%H:%M:%S')}]   ✓ Pre-computed data for {len(unique_bops)} BOPs ({prep_elapsed:.1f}s)")
    
    print(f"[{datetime.now().strftime('%H:%M:%S')}]   Extracting features (vectorized approach)...")
    
    # Pre-compute path features once
    visit_count_arr = np.array([bop_visit_counts.get(bop, 0) for bop in unique_bops])
    visit_freq_arr = np.array([bop_visit_frequency.get(bop, 0) for bop in unique_bops])
    bop_to_idx = {bop: idx for idx, bop in enumerate(unique_bops)}
    
    # Estimate total samples for progress bar
    total_samples = len(df_sorted)
    X_train = []
    y_train = []
    
    # Process all data at once with progress tracking
    sample_count = 0
    progress_iter = tqdm(zip(df_sorted['BOP'], df_sorted['Day'], df_sorted['Arrivals']), 
                         total=total_samples, desc="    Extracting features", disable=not TQDM_AVAILABLE)
    
    for bop, day, arrivals in progress_iter:
        features = extract_features_for_prediction_optimized(
            bop_data_dict, bop, day, bop_visit_counts, bop_visit_frequency,
            df_last_day_wind, is_future_day=False
        )
        
        if features is not None:
            X_train.append(features)
            y_train.append(arrivals)
            sample_count += 1
        
        # Update progress every 10000 samples
        if sample_count % 10000 == 0:
            progress_iter.set_description(f"    Extracted {sample_count} samples")
    
    elapsed = time.time() - start_time
    print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ Created {len(X_train)} training samples ({elapsed:.1f}s, {len(X_train)/elapsed:.0f} samples/s)")
    return np.array(X_train), np.array(y_train), bop_data_dict, df_last_day_wind

def train_model(X_train, y_train):
    """Train regression model - optimized for GPU"""
    start_time = time.time()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Training regression model...")
    print(f"[{datetime.now().strftime('%H:%M:%S')}]   Training data shape: {X_train.shape}")
    
    if XGBOOST_AVAILABLE:
        # Use XGBoost with GPU acceleration
        print("  Using XGBoost with GPU acceleration...")
        
        # Check if GPU is available (XGBoost 3.1+ uses 'device' instead of 'gpu_id')
        GPU_AVAILABLE = False
        try:
            # Try to detect CUDA availability
            import subprocess
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=2)
            if result.returncode == 0:
                # NVIDIA GPU detected, try to use it
                try:
                    # XGBoost 3.1+ API: use 'device' instead of 'gpu_id'
                    test_params = {
                        'tree_method': 'hist',
                        'device': 'cuda:0',  # New API for XGBoost 3.1+
                        'n_estimators': 1,
                    }
                    test_model = xgb.XGBRegressor(**test_params)
                    test_model.fit(X_train[:100], y_train[:100])
                    GPU_AVAILABLE = True
                    print("  ✓ GPU detected and available (CUDA)")
                except Exception as e:
                    GPU_AVAILABLE = False
                    print(f"  ⚠ GPU detected but XGBoost GPU support not available: {str(e)[:150]}")
                    print("     Falling back to CPU")
            else:
                GPU_AVAILABLE = False
                print("  ⚠ No NVIDIA GPU detected, using CPU")
        except (subprocess.TimeoutExpired, FileNotFoundError, Exception) as e:
            GPU_AVAILABLE = False
            print("  ⚠ GPU check failed, using CPU")
        
        if GPU_AVAILABLE:
            # GPU-accelerated XGBoost - optimized for speed
            params = {
                'n_estimators': 150,  # Reduced for faster training
                'max_depth': 10,
                'learning_rate': 0.1,  # Higher learning rate = faster convergence
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_weight': 3,
                'gamma': 0.1,
                'reg_alpha': 0.1,
                'reg_lambda': 1.0,
                'tree_method': 'hist',
                'device': 'cuda:0',
                'random_state': 42,
                'verbosity': 0,  # Less output = faster
                'objective': 'reg:squarederror',
                'eval_metric': 'mae'
            }
        else:
            # CPU fallback - optimized for speed
            params = {
                'n_estimators': 150,  # Reduced for faster training
                'max_depth': 10,
                'learning_rate': 0.1,  # Higher learning rate = faster convergence
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_weight': 3,
                'gamma': 0.1,
                'reg_alpha': 0.1,
                'reg_lambda': 1.0,
                'tree_method': 'hist',
                'random_state': 42,
                'n_jobs': -1,
                'verbosity': 0,  # Less output = faster
                'objective': 'reg:squarederror',
                'eval_metric': 'mae'
            }
        
        model = xgb.XGBRegressor(**params)
        
        train_start = time.time()
        print(f"[{datetime.now().strftime('%H:%M:%S')}]   Training XGBoost model...")
        print(f"[{datetime.now().strftime('%H:%M:%S')}]     This may take several minutes...")
        
        # Train directly on full dataset (skip validation split for speed)
        model.fit(X_train, y_train)
        train_elapsed = time.time() - train_start
        
        print(f"[{datetime.now().strftime('%H:%M:%S')}]   Evaluating model...")
        train_pred = model.predict(X_train)
        mae = mean_absolute_error(y_train, train_pred)
        elapsed = time.time() - start_time
        print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ XGBoost - Training MAE: {mae:.2f}")
        print(f"[{datetime.now().strftime('%H:%M:%S')}]   Training time: {train_elapsed/60:.1f} minutes ({elapsed/60:.1f} minutes total)")
        
        def predict(X):
            return model.predict(X)
        
        return predict, [model]
    
    else:
        # Fallback to scikit-learn if XGBoost not available
        print(f"[{datetime.now().strftime('%H:%M:%S')}]   Using scikit-learn (CPU only)...")
        models = [
            RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=10,
                random_state=42,
                n_jobs=-1
            ),
            GradientBoostingRegressor(
                n_estimators=100,
                max_depth=8,
                learning_rate=0.1,
                random_state=42
            )
        ]
        
        trained_models = []
        for i, model in enumerate(models, 1):
            model_start = time.time()
            print(f"[{datetime.now().strftime('%H:%M:%S')}]   Training {type(model).__name__} ({i}/{len(models)})...")
            model.fit(X_train, y_train)
            train_pred = model.predict(X_train)
            mae = mean_absolute_error(y_train, train_pred)
            model_elapsed = time.time() - model_start
            print(f"[{datetime.now().strftime('%H:%M:%S')}]   ✓ {type(model).__name__} - Training MAE: {mae:.2f} ({model_elapsed/60:.1f} min)")
            trained_models.append(model)
        
        def predict(X):
            preds = [model.predict(X) for model in trained_models]
            return np.mean(preds, axis=0)
        
        return predict, trained_models

def predict_missing_days(bop_data_dict, predict_fn, bop_visit_counts, bop_visit_frequency, 
                         df_last_day_wind, unique_bops, start_day=731, end_day=760):
    """Predict arrivals for missing days and get top 50 BOPs per day - optimized version"""
    start_time = time.time()
    total_days = end_day - start_day + 1
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Predicting arrivals for days {start_day}-{end_day} ({total_days} days)...")
    
    results = {}
    
    day_iter = tqdm(range(start_day, end_day + 1), desc="  Processing days", disable=not TQDM_AVAILABLE)
    for day in day_iter:
        day_start = time.time()
        day_iter.set_description(f"  Processing day {day}")
        predictions = {}
        
        # Batch predict for all BOPs at once (much faster on GPU)
        batch_features = []
        batch_bops = []
        
        for bop in unique_bops:
            features = extract_features_for_prediction_optimized(
                bop_data_dict, bop, day, bop_visit_counts, bop_visit_frequency,
                df_last_day_wind, is_future_day=True
            )
            
            if features is not None:
                batch_features.append(features)
                batch_bops.append(bop)
        
        # Batch prediction (much faster on GPU - processes all 2500 BOPs at once)
        if len(batch_features) > 0:
            batch_X = np.array(batch_features)
            batch_preds = predict_fn(batch_X)
            
            for bop, pred in zip(batch_bops, batch_preds):
                predictions[bop] = max(0, pred)  # Ensure non-negative
        
        # Get top 50 BOPs by predicted arrivals
        top_bops = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:50]
        top_bop_ids = [str(bop) for bop, _ in top_bops]
        results[day] = ' '.join(top_bop_ids)
        
        day_elapsed = time.time() - day_start
        if not TQDM_AVAILABLE:
            print(f"    Day {day}: {day_elapsed:.1f}s")
    
    elapsed = time.time() - start_time
    print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ Completed predictions for {total_days} days ({elapsed:.1f}s, {elapsed/total_days:.1f}s per day)")
    return results

def write_output(results, filename):
    """Write predictions to output file"""
    start_time = time.time()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Writing predictions to {filename}...")
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Day', 'Top 50 Arrivals BOPs'])
        
        for day in sorted(results.keys()):
            writer.writerow([day, results[day]])
    
    elapsed = time.time() - start_time
    print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ Wrote {len(results)} predictions ({elapsed:.1f}s)")

def main():
    total_start_time = time.time()
    print("=" * 70)
    print("BOP Arrivals Prediction - GPU Optimized")
    print("=" * 70)
    
    # Load data
    df = load_level5_data('level5/level_5.in')
    
    # Load path data for additional features
    bop_visit_counts, bop_visit_frequency = load_path_data('level5/all_data_from_level_4.in')
    
    # Prepare training data (returns optimized data structures)
    X_train, y_train, bop_data_dict, df_last_day_wind = prepare_training_data(df, bop_visit_counts, bop_visit_frequency)
    
    # Train model
    predict_fn, models = train_model(X_train, y_train)
    
    # Predict missing days using optimized structures
    unique_bops = df['BOP'].unique()
    results = predict_missing_days(bop_data_dict, predict_fn, bop_visit_counts, bop_visit_frequency,
                                    df_last_day_wind, unique_bops)
    
    # Write output
    write_output(results, 'level_5_predictions.out')
    
    total_elapsed = time.time() - total_start_time
    print("=" * 70)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ Prediction complete!")
    print(f"    Predicted top 50 BOPs for days 731-760")
    print(f"    Total time: {total_elapsed/60:.1f} minutes ({total_elapsed:.1f} seconds)")
    print("=" * 70)

if __name__ == '__main__':
    main()

