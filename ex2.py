def fahrenheit_to_celsius(fahrenheit):
    """
    Convert temperature from Fahrenheit to Celsius.
    Formula: C = (F - 32) * 5/9
    """
    return int((fahrenheit - 32) * 5 / 9)


def process_temperature_file(input_file, output_file):
    """
    Read CSV file, identify Fahrenheit outliers (>50°C), convert to Celsius, and write to new file.
    """
    with open(input_file, 'r') as fin:
        lines = fin.readlines()
    
    # Process header
    header = lines[0].strip()
    output_lines = [header + '\n']
    
    converted_count = 0
    
    # Process data lines
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 3:
            output_lines.append(line + '\n')
            continue
        
        try:
            bop_id = parts[0]
            temp_str = parts[1]
            humidity = parts[2]
            
            # Try to parse temperature
            try:
                temperature = int(temp_str)
                original_temp = temperature
                
                # Check if temperature is an outlier (likely Fahrenheit)
                # Assume anything above 50°C is actually in Fahrenheit
                if temperature > 50:
                    temperature = fahrenheit_to_celsius(temperature)
                    converted_count += 1
                    print(f"BOP {bop_id}: {original_temp}°F -> {temperature}°C")
                
                # Write corrected line
                output_lines.append(f"{bop_id},{temperature},{humidity}\n")
            except ValueError:
                # If temperature is not a number, keep as is
                output_lines.append(line + '\n')
        except (ValueError, IndexError):
            # Skip invalid lines
            output_lines.append(line + '\n')
    
    # Write to output file
    with open(output_file, 'w') as fout:
        fout.writelines(output_lines)
    
    print(f"\nConversion complete!")
    print(f"Total temperatures converted from Fahrenheit to Celsius: {converted_count}")
    print(f"Output written to: {output_file}")


def train_bird_love_regression():
    """
    Train a linear regression model to predict Bird Love Score based on:
    - Temperature and Humidity (from all_data_from_level_1_corrected.in)
    - Vegetation, Insects, and Urban Light (from level_2_a.in)
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score
    import numpy as np
    
    # Load temperature and humidity data
    temp_humidity_data = {}
    with open("level2/all_data_from_level_1_corrected.in", 'r') as f:
        lines = f.readlines()
        for line in lines[1:]:  # Skip header
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                try:
                    bop_id = int(parts[0])
                    temperature = float(parts[1])
                    humidity = float(parts[2])
                    temp_humidity_data[bop_id] = (temperature, humidity)
                except (ValueError, IndexError):
                    continue
    
    # Load level 2 data (vegetation, insects, urban light, bird love score)
    features = []  # [temperature, humidity, vegetation, insects, urban_light]
    targets = []   # bird_love_score
    bop_ids_with_data = []
    
    with open("level2/level_2_b.in", 'r') as f:
        lines = f.readlines()
        for line in lines[1:]:  # Skip header
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 5:
                try:
                    bop_id = int(parts[0])
                    vegetation = float(parts[1])
                    insects = float(parts[2])
                    urban_light = float(parts[3])
                    bird_love_score = parts[4]
                    
                    # Skip if bird love score is missing
                    if bird_love_score.lower() == 'missing':
                        continue
                    
                    bird_love_score = float(bird_love_score)
                    
                    # Get temperature and humidity for this BOP
                    if bop_id in temp_humidity_data:
                        temperature, humidity = temp_humidity_data[bop_id]
                        
                        # Add features: [temperature, humidity, vegetation, insects, urban_light]
                        features.append([temperature, humidity, vegetation, insects, urban_light])
                        targets.append(bird_love_score)
                        bop_ids_with_data.append(bop_id)
                except (ValueError, IndexError):
                    continue
    
    # Convert to numpy arrays
    X = np.array(features)
    y = np.array(targets)
    
    print(f"Loaded {len(X)} training samples")
    print(f"Feature names: Temperature, Humidity, Vegetation, Insects, Urban Light")
    print(f"Target: Bird Love Score")
    
    # Train linear regression model
    model = LinearRegression()
    model.fit(X, y)
    
    # Make predictions
    y_pred = model.predict(X)
    
    # Calculate metrics
    mse = mean_squared_error(y, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y, y_pred)
    
    print(f"\nModel Performance:")
    print(f"R² Score: {r2:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MSE: {mse:.4f}")
    
    print(f"\nModel Coefficients:")
    feature_names = ['Temperature', 'Humidity', 'Vegetation', 'Insects', 'Urban Light']
    for name, coef in zip(feature_names, model.coef_):
        print(f"  {name}: {coef:.6f}")
    print(f"  Intercept: {model.intercept_:.6f}")
    
    # Predict missing bird love scores
    print(f"\nPredicting missing Bird Love Scores...")
    missing_predictions = []
    
    with open("level2/level_2_c.in", 'r') as f:
        lines = f.readlines()
        for line in lines[1:]:  # Skip header
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 5:
                try:
                    bop_id = int(parts[0])
                    vegetation = float(parts[1])
                    insects = float(parts[2])
                    urban_light = float(parts[3])
                    bird_love_score = parts[4]
                    
                    # Only predict for missing values
                    if bird_love_score.lower() == 'missing':
                        if bop_id in temp_humidity_data:
                            temperature, humidity = temp_humidity_data[bop_id]
                            features = np.array([[temperature, humidity, vegetation, insects, urban_light]])
                            prediction = model.predict(features)[0]
                            missing_predictions.append((bop_id, prediction))
                            print(f"  BOP {bop_id}: {prediction:.2f}")
                except (ValueError, IndexError):
                    continue
    
    print(f"\nTotal missing predictions: {len(missing_predictions)}")
    
    return model, X, y, bop_ids_with_data, missing_predictions


def write_missing_predictions(missing_predictions, output_file):
    """
    Write missing bird love score predictions to an output file.
    Format matches level_2_sample.out: BOP,Bird Love Score [<3]
    """
    # Sort by BOP ID
    missing_predictions.sort(key=lambda x: x[0])
    
    with open(output_file, 'w') as f:
        # Write header
        f.write("BOP,Bird Love Score [<3]\n")
        
        # Write predictions
        for bop_id, prediction in missing_predictions:
            f.write(f"{bop_id},{prediction:.2f}\n")
    
    print(f"\nMissing predictions written to: {output_file}")


if __name__ == "__main__":
    input_file = "level2/all_data_from_level_1.in"
    output_file = "level2/all_data_from_level_1_corrected.in"
    process_temperature_file(input_file, output_file)
    model, X, y, bop_ids, missing_predictions = train_bird_love_regression()

    # Write missing predictions to output file
    output_file = "level2/level_2_a.out"
    write_missing_predictions(missing_predictions, output_file)
    
