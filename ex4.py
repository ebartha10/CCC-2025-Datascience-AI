import csv
from collections import defaultdict
from sklearn.ensemble import RandomForestClassifier
import numpy as np

def load_temperature_data(filename):
    """Load temperature data from all_data_from_level_1.in"""
    temp_data = {}
    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        # Get the actual column names (handle encoding issues with degree symbol)
        headers = reader.fieldnames
        temp_col = None
        for h in headers:
            if 'Temperature' in h or 'Temp' in h:
                temp_col = h
                break
        
        if temp_col is None:
            # Fallback: try common variations
            for h in headers:
                if 'C' in h and '[' in h:
                    temp_col = h
                    break
        
        if temp_col is None:
            raise ValueError(f"Could not find temperature column. Available columns: {headers}")
        
        for row in reader:
            bop = int(row['BOP'])
            temp = float(row[temp_col])
            temp_data[bop] = temp
    return temp_data

def parse_flock_data(filename, has_species=False):
    """Parse flock data from input file"""
    flocks = defaultdict(list)
    flock_species = {}
    
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            flock_id = int(row['Flock ID'])
            path = [int(x) for x in row['BOP Path'].split()]
            flocks[flock_id].append(path)
            
            if has_species and 'Species' in row:
                species = row['Species']
                if species != 'missing':
                    flock_species[flock_id] = species
    
    return flocks, flock_species

def is_cycle(path):
    """Check if path is a cycle (start == end)"""
    return len(path) > 0 and path[0] == path[-1]

def is_palindrome(path):
    """Check if path is a palindrome"""
    return path == path[::-1]

def get_shared_prefix(paths):
    """Get the longest common prefix of all paths"""
    if not paths or len(paths) == 0:
        return []
    
    prefix = paths[0]
    for path in paths[1:]:
        new_prefix = []
        for i in range(min(len(prefix), len(path))):
            if prefix[i] == path[i]:
                new_prefix.append(prefix[i])
            else:
                break
        prefix = new_prefix
        if not prefix:
            break
    return prefix

def get_shared_suffix(paths):
    """Get the longest common suffix of all paths"""
    if not paths or len(paths) == 0:
        return []
    
    suffix = paths[0]
    for path in paths[1:]:
        new_suffix = []
        min_len = min(len(suffix), len(path))
        for i in range(min_len):
            if suffix[-(i+1)] == path[-(i+1)]:
                new_suffix.insert(0, suffix[-(i+1)])
            else:
                break
        suffix = new_suffix
        if not suffix:
            break
    return suffix

def get_path_sets(paths):
    """Get sets of BOPs visited by each path"""
    return [set(path) for path in paths]

def calculate_set_overlap_ratio(path_sets):
    """Calculate how much paths overlap in terms of BOPs visited"""
    if not path_sets or len(path_sets) == 0:
        return 0.0
    
    if len(path_sets) == 1:
        return 1.0
    
    # Calculate average intersection over union
    total_intersection = 0
    total_union = 0
    
    for i in range(len(path_sets)):
        for j in range(i + 1, len(path_sets)):
            intersection = len(path_sets[i] & path_sets[j])
            union = len(path_sets[i] | path_sets[j])
            if union > 0:
                total_intersection += intersection
                total_union += union
    
    if total_union == 0:
        return 0.0
    
    return total_intersection / total_union

def extract_features(flock_paths, temp_data, medieval_bluetit_paths=None):
    """Extract comprehensive features for a flock"""
    features = []
    
    if not flock_paths:
        return [0] * 38  # Return zeros if no paths (38 features total)
    
    num_paths = len(flock_paths)
    path_lengths = [len(path) for path in flock_paths]
    avg_path_length = np.mean(path_lengths) if path_lengths else 0
    std_path_length = np.std(path_lengths) if len(path_lengths) > 1 else 0
    
    # A. Route topology features
    features.append(num_paths)
    features.append(avg_path_length)
    features.append(std_path_length)
    
    # Cycle features
    cycle_count = sum(1 for path in flock_paths if is_cycle(path))
    is_cycle_ratio = cycle_count / num_paths if num_paths > 0 else 0
    all_cycles = (cycle_count == num_paths)
    features.append(is_cycle_ratio)
    features.append(int(all_cycles))
    
    # Path identity features
    path_strs = [tuple(path) for path in flock_paths]
    unique_paths = len(set(path_strs))
    path_identical_ratio = 1.0 - (unique_paths / num_paths) if num_paths > 0 else 0
    all_identical = (unique_paths == 1)
    features.append(path_identical_ratio)
    features.append(int(all_identical))
    features.append(unique_paths)
    
    # Palindrome features (for Medieval Bluetit)
    palindrome_count = sum(1 for path in flock_paths if is_palindrome(path))
    all_palindromes = (palindrome_count == num_paths and num_paths > 0)
    palindrome_ratio = palindrome_count / num_paths if num_paths > 0 else 0
    features.append(palindrome_ratio)
    features.append(int(all_palindromes))
    
    # Start/End point features
    startpoints = [path[0] for path in flock_paths if path]
    endpoints = [path[-1] for path in flock_paths if path]
    unique_startpoints = len(set(startpoints))
    unique_endpoints = len(set(endpoints))
    same_start = (unique_startpoints == 1 and len(startpoints) > 0)
    same_end = (unique_endpoints == 1 and len(endpoints) > 0)
    same_start_end = (same_start and same_end and startpoints[0] == endpoints[0] if startpoints and endpoints else False)
    features.append(unique_startpoints)
    features.append(unique_endpoints)
    features.append(int(same_start))
    features.append(int(same_end))
    features.append(int(same_start_end))
    
    # B. Shared structure features
    shared_prefix = get_shared_prefix(flock_paths)
    shared_prefix_length = len(shared_prefix)
    shared_prefix_ratio = shared_prefix_length / avg_path_length if avg_path_length > 0 else 0
    features.append(shared_prefix_length)
    features.append(shared_prefix_ratio)
    
    shared_suffix = get_shared_suffix(flock_paths)
    shared_suffix_length = len(shared_suffix)
    shared_suffix_ratio = shared_suffix_length / avg_path_length if avg_path_length > 0 else 0
    features.append(shared_suffix_length)
    features.append(shared_suffix_ratio)
    
    # Rusty Goldhammer: common prefix, diverge, common suffix
    has_long_prefix = shared_prefix_ratio > 0.3
    has_long_suffix = shared_suffix_ratio > 0.2
    diverges_after_prefix = (shared_prefix_length < min(path_lengths) if path_lengths else False)
    features.append(int(has_long_prefix))
    features.append(int(has_long_suffix))
    features.append(int(diverges_after_prefix))
    
    # Set overlap features (for Flanking Blackfinch)
    path_sets = get_path_sets(flock_paths)
    same_set_ratio = calculate_set_overlap_ratio(path_sets)
    # Check if all paths visit the same set of BOPs (but different order)
    if len(path_sets) > 1:
        all_same_set = all(path_sets[0] == ps for ps in path_sets[1:])
    else:
        all_same_set = True
    features.append(same_set_ratio)
    features.append(int(all_same_set))
    
    # Path order similarity (for Flanking Blackfinch - same set, different order)
    if all_same_set and not all_identical and all_cycles:
        # This is a strong signal for Flanking Blackfinch
        order_diversity = unique_paths / num_paths if num_paths > 0 else 0
    else:
        order_diversity = 0
    features.append(order_diversity)
    
    # C. Temperature features
    all_bops = set()
    for path in flock_paths:
        all_bops.update(path)
    
    temps = [temp_data.get(bop, 0) for bop in all_bops if bop in temp_data]
    if temps:
        min_temp = min(temps)
        max_temp = max(temps)
        avg_temp = np.mean(temps)
        # hot_ratio: how much of path is hot (> 30°C)
        hot_count = sum(1 for t in temps if t > 30)
        hot_ratio = hot_count / len(temps) if len(temps) > 0 else 0
        # ALL hot (for Hurracurra)
        all_hot = all(t > 30 for t in temps)
    else:
        min_temp = 0
        max_temp = 0
        avg_temp = 0
        hot_ratio = 0
        all_hot = False
    
    features.append(min_temp)
    features.append(max_temp)
    features.append(avg_temp)
    features.append(hot_ratio)
    features.append(int(all_hot))
    
    # D. Overlap features (for Sticky Wolfthroat detection)
    if medieval_bluetit_paths is not None:
        bluetit_bops = set()
        for path in medieval_bluetit_paths:
            bluetit_bops.update(path)
        
        flock_bops = set()
        for path in flock_paths:
            flock_bops.update(path)
        
        overlap_bops = flock_bops & bluetit_bops
        overlap_with_bluetit_ratio = len(overlap_bops) / len(flock_bops) if len(flock_bops) > 0 else 0
        num_bluetit_overlap_bops = len(overlap_bops)
        has_bluetit_overlap = (len(overlap_bops) > 0)
    else:
        overlap_with_bluetit_ratio = 0.0
        num_bluetit_overlap_bops = 0
        has_bluetit_overlap = False
    
    features.append(overlap_with_bluetit_ratio)
    features.append(num_bluetit_overlap_bops)
    features.append(int(has_bluetit_overlap))
    
    # E. Combined features for specific species
    # Medieval Bluetit: cycle + palindrome + identical
    is_medieval_bluetit_like = int(all_cycles and all_palindromes and all_identical)
    features.append(is_medieval_bluetit_like)
    
    # Flanking Blackfinch: cycle + same set + different order
    is_flanking_blackfinch_like = int(all_cycles and all_same_set and not all_identical and same_start_end)
    features.append(is_flanking_blackfinch_like)
    
    # Red Firefinch: same start and end (nest), different middle, cycle
    is_red_firefinch_like = int(all_cycles and same_start and same_end and not all_identical)
    features.append(is_red_firefinch_like)
    
    # Rusty Goldhammer: long prefix, diverge, long suffix
    is_rusty_goldhammer_like = int(has_long_prefix and diverges_after_prefix and has_long_suffix)
    features.append(is_rusty_goldhammer_like)
    
    # Sticky Wolfthroat: cycle, not identical, overlaps with bluetit
    is_sticky_wolfthroat_like = int(all_cycles and not all_identical and has_bluetit_overlap)
    features.append(is_sticky_wolfthroat_like)
    
    return features

def get_medieval_bluetit_paths(flocks, flock_species):
    """Extract paths of all Medieval Bluetit flocks from training data"""
    bluetit_paths = []
    for flock_id, species in flock_species.items():
        if species == 'Medieval Bluetit':
            bluetit_paths.extend(flocks[flock_id])
    return bluetit_paths if bluetit_paths else None

def main():
    # Load temperature data
    print("Loading temperature data...")
    temp_data = load_temperature_data('level4/all_data_from_level_1.in')
    print(f"Loaded {len(temp_data)} BOP temperature records")
    
    # Load training data from level_4.in (labeled flocks)
    print("Loading level_4.in data...")
    flocks_l4, species_l4 = parse_flock_data('level4/level_4.in', has_species=True)
    
    # Load additional training data from level_3_c, level_3_a, level_3_b
    print("Loading level_3_c data...")
    flocks_l3c, _ = parse_flock_data('level3/level_3_c.in', has_species=False)
    species_l3c = {}
    with open('level3/level_3_c.out', 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            flock_id = int(row['Flock ID'])
            species_l3c[flock_id] = row['Species']
    
    print("Loading level_3_a data...")
    flocks_l3a, _ = parse_flock_data('level3/level_3_a.in', has_species=False)
    species_l3a = {}
    with open('level3/level_3_a.out', 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            flock_id = int(row['Flock ID'])
            species_l3a[flock_id] = row['Species']
    
    print("Loading level_3_b data...")
    flocks_l3b, _ = parse_flock_data('level3/level_3_b.in', has_species=False)
    species_l3b = {}
    with open('level3/level_3_b.out', 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            flock_id = int(row['Flock ID'])
            species_l3b[flock_id] = row['Species']
    
    # Combine all training data
    all_flocks = defaultdict(list)
    all_species = {}
    
    # Add level_4 labeled data
    for flock_id, paths in flocks_l4.items():
        if flock_id in species_l4:
            all_flocks[flock_id] = paths
            all_species[flock_id] = species_l4[flock_id]
    
    # Add level_3_c labeled data (offset by 10000 to avoid ID conflicts)
    for flock_id, paths in flocks_l3c.items():
        if flock_id in species_l3c:
            new_id = flock_id + 10000
            all_flocks[new_id] = paths
            all_species[new_id] = species_l3c[flock_id]
    
    # Add level_3_a labeled data (offset by 20000)
    for flock_id, paths in flocks_l3a.items():
        if flock_id in species_l3a:
            new_id = flock_id + 20000
            all_flocks[new_id] = paths
            all_species[new_id] = species_l3a[flock_id]
    
    # Add level_3_b labeled data (offset by 30000)
    for flock_id, paths in flocks_l3b.items():
        if flock_id in species_l3b:
            new_id = flock_id + 30000
            all_flocks[new_id] = paths
            all_species[new_id] = species_l3b[flock_id]
    
    print(f"Training data: {len(all_species)} labeled flocks")
    
    # Get Medieval Bluetit paths for overlap features
    medieval_bluetit_paths = get_medieval_bluetit_paths(all_flocks, all_species)
    print(f"Found {len(medieval_bluetit_paths) if medieval_bluetit_paths else 0} Medieval Bluetit paths for overlap detection")
    
    # Extract features for training
    print("Extracting features for training data...")
    X_train = []
    y_train = []
    
    for flock_id in all_species.keys():
        features = extract_features(all_flocks[flock_id], temp_data, medieval_bluetit_paths)
        X_train.append(features)
        y_train.append(all_species[flock_id])
    
    X_train = np.array(X_train)
    
    # Train Random Forest Classifier with better hyperparameters
    print("Training Random Forest Classifier...")
    # Increased n_estimators, adjusted max_depth, added min_samples_split
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        max_depth=25,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        class_weight='balanced'  # Handle class imbalance
    )
    rf.fit(X_train, y_train)
    
    train_acc = rf.score(X_train, y_train)
    print(f"Training accuracy: {train_acc:.4f}")
    
    # Cross-validation for better accuracy estimate
    from sklearn.model_selection import cross_val_score
    cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring='accuracy')
    print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Find flocks with missing tags in level_4.in
    # Note: parse_flock_data only adds to species_l4 if species != 'missing'
    # So flocks with "missing" won't be in species_l4
    print("Finding flocks with missing tags...")
    missing_flocks = {}
    for flock_id, paths in flocks_l4.items():
        if flock_id not in species_l4:
            missing_flocks[flock_id] = paths
    
    print(f"Found {len(missing_flocks)} flocks with missing tags")
    
    # Predict missing tags
    print("Predicting missing tags...")
    predictions = {}
    
    for flock_id, paths in missing_flocks.items():
        features = extract_features(paths, temp_data, medieval_bluetit_paths)
        X_pred = np.array([features])
        pred = rf.predict(X_pred)[0]
        predictions[flock_id] = pred
    
    # Write output
    print("Writing predictions to level_4_predictions.out...")
    with open('level_4_predictions.out', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Flock ID', 'Species'])
        
        # Write predictions for missing flocks
        for flock_id in sorted(predictions.keys()):
            writer.writerow([flock_id, predictions[flock_id]])
    
    print("Done! Predictions written to level_4_predictions.out")
    
    # Print some statistics
    print("\nPrediction summary:")
    from collections import Counter
    pred_counts = Counter(predictions.values())
    for species, count in pred_counts.most_common():
        print(f"  {species}: {count}")

if __name__ == '__main__':
    main()

