import numpy as np
from collections import defaultdict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def load_temperature_data(filename):
    """Load BOP temperature data."""
    temp_data = {}
    with open(filename, 'r') as f:
        lines = f.readlines()
        for line in lines[1:]:  # Skip header
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 2:
                try:
                    bop_id = int(parts[0])
                    temperature = float(parts[1])
                    temp_data[bop_id] = temperature
                except (ValueError, IndexError):
                    continue
    return temp_data


def load_flock_data(filename):
    """Load flock data and group by flock ID."""
    flocks = defaultdict(list)
    with open(filename, 'r') as f:
        lines = f.readlines()
        for line in lines[1:]:  # Skip header
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 2:
                try:
                    flock_id = int(parts[0])
                    path_str = parts[1]
                    path = [int(x) for x in path_str.split()]
                    flocks[flock_id].append(path)
                except (ValueError, IndexError):
                    continue
    return flocks


def extract_features(flock_paths, temp_data):
    """
    Extract features for classification:
    1. Is cycle (starts and ends at same BOP)
    2. Path similarity (all identical vs different)
    3. Common prefix length
    4. Average temperature of visited BOPs
    5. Min temperature
    6. Max temperature
    7. Path set similarity (same BOPs visited)
    8. Path divergence point
    """
    features = []
    
    # Check if all paths are cycles
    is_cycle = all(path[0] == path[-1] for path in flock_paths)
    
    # Check if all paths are identical
    all_identical = all(path == flock_paths[0] for path in flock_paths)
    
    # Calculate path similarity (Jaccard similarity of path sets)
    path_sets = [set(path) for path in flock_paths]
    if len(path_sets) > 1:
        # Average pairwise Jaccard similarity
        similarities = []
        for i in range(len(path_sets)):
            for j in range(i + 1, len(path_sets)):
                intersection = len(path_sets[i] & path_sets[j])
                union = len(path_sets[i] | path_sets[j])
                if union > 0:
                    similarities.append(intersection / union)
        avg_path_similarity = np.mean(similarities) if similarities else 0
    else:
        avg_path_similarity = 1.0
    
    # Find common prefix length
    if len(flock_paths) > 1:
        min_len = min(len(p) for p in flock_paths)
        common_prefix = 0
        for i in range(min_len):
            if all(path[i] == flock_paths[0][i] for path in flock_paths):
                common_prefix += 1
            else:
                break
    else:
        common_prefix = len(flock_paths[0]) if flock_paths else 0
    
    # Temperature features
    all_bops = set()
    for path in flock_paths:
        all_bops.update(path)
    
    temps = [temp_data.get(bop, 0) for bop in all_bops if bop in temp_data]
    avg_temp = np.mean(temps) if temps else 0
    min_temp = min(temps) if temps else 0
    max_temp = max(temps) if temps else 0
    
    # Check if all BOPs are "hot" (temperature > 30°C)
    all_hot = all(temp_data.get(bop, 0) > 30 for bop in all_bops if bop in temp_data) if all_bops else False
    
    # Path divergence analysis
    # For Rusty Goldhammer: common prefix, then diverge
    if len(flock_paths) > 1:
        # Check if paths share a common prefix then diverge
        diverges_after_prefix = common_prefix < min(len(p) for p in flock_paths) and common_prefix > 0
    else:
        diverges_after_prefix = False
    
    # Number of unique paths
    unique_paths = len(set(tuple(p) for p in flock_paths))
    
    # Path length statistics
    path_lengths = [len(p) for p in flock_paths]
    avg_path_length = np.mean(path_lengths)
    path_length_variance = np.var(path_lengths)
    
    features = [
        int(is_cycle),
        int(all_identical),
        avg_path_similarity,
        common_prefix / max(avg_path_length, 1),  # Normalized
        avg_temp,
        min_temp,
        max_temp,
        int(all_hot),
        int(diverges_after_prefix),
        unique_paths / len(flock_paths) if flock_paths else 0,
        path_length_variance
    ]
    
    return features


def classify_flock(flock_id, flock_paths, temp_data, medieval_bluetit_paths=None):
    """
    Classify a flock using rule-based approach first, then features if needed.
    """
    # Rule 1: Hurracurra Bird - travels through hot regions only
    all_bops = set()
    for path in flock_paths:
        all_bops.update(path)
    
    temps = [temp_data.get(bop, 0) for bop in all_bops if bop in temp_data]
    if temps and all(temp > 30 for temp in temps):
        return "Hurracurra Bird"
    
    # Rule 2: Medieval Bluetit - flies back through same BOPs (cycle + identical paths)
    is_cycle = all(path[0] == path[-1] for path in flock_paths)
    all_identical = all(path == flock_paths[0] for path in flock_paths)
    
    if is_cycle and all_identical:
        return "Medieval Bluetit"
    
    # Rule 3: Sticky Wolfthroat - cycle but different paths, wait along Medieval Bluetit paths
    if is_cycle and not all_identical:
        # Check if paths overlap with known Medieval Bluetit paths
        if medieval_bluetit_paths:
            # Check if any BOPs in this flock's paths appear in Medieval Bluetit paths
            flock_bops = set()
            for path in flock_paths:
                flock_bops.update(path)
            
            medieval_bops = set()
            for path in medieval_bluetit_paths:
                medieval_bops.update(path)
            
            overlap = len(flock_bops & medieval_bops) / len(flock_bops) if flock_bops else 0
            if overlap > 0.5:  # Significant overlap
                return "Sticky Wolfthroat"
        # If no medieval bluetit data, use heuristic: cycle with different paths
        return "Sticky Wolfthroat"
    
    # Rule 4: Rusty Goldhammer - go together to a point, then return split up
    if len(flock_paths) > 1:
        min_len = min(len(p) for p in flock_paths)
        common_prefix = 0
        for i in range(min_len):
            if all(path[i] == flock_paths[0][i] for path in flock_paths):
                common_prefix += 1
            else:
                break
        
        # If they share a significant common prefix and then diverge
        if common_prefix > min_len * 0.3 and common_prefix < min_len:
            # Check if they return (paths end at same or different points)
            start_points = [p[0] for p in flock_paths]
            end_points = [p[-1] for p in flock_paths]
            
            # If they start together but end split up
            if len(set(start_points)) == 1 and len(set(end_points)) > 1:
                return "Rusty Goldhammer"
    
    # Rule 5: Flanking Blackfinch - always together, different BOPs but same set
    path_sets = [set(path) for path in flock_paths]
    if len(path_sets) > 1:
        # Check if all paths visit the same set of BOPs
        first_set = path_sets[0]
        all_same_set = all(s == first_set for s in path_sets)
        
        if all_same_set and not all_identical:
            return "Flanking Blackfinch"
    
    # Rule 6: Red Firefinch - nest together, occasionally one splits up
    # Mostly same paths, but some variation
    if len(flock_paths) > 1:
        # Most paths are identical, but a few differ
        path_counts = defaultdict(int)
        for path in flock_paths:
            path_counts[tuple(path)] += 1
        
        most_common_count = max(path_counts.values())
        if most_common_count >= len(flock_paths) * 0.7:  # At least 70% same
            return "Red Firefinch"
    
    # Default: use feature-based classification if rules don't match
    return None


def load_species_list(species_file):
    """Load the list of all species."""
    species = []
    with open(species_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                species.append(line)
    return species


def get_species_scores(flock_paths, temp_data, medieval_bluetit_paths, all_species):
    """
    Get confidence scores for each possible species classification.
    Returns a dictionary mapping species names to confidence scores.
    """
    scores = {species: 0.0 for species in all_species}
    
    # Extract features
    features = extract_features(flock_paths, temp_data)
    
    # Hurracurra Bird - hot regions only
    all_bops = set()
    for path in flock_paths:
        all_bops.update(path)
    temps = [temp_data.get(bop, 0) for bop in all_bops if bop in temp_data]
    if temps and all(temp > 30 for temp in temps):
        scores["Hurracurra Bird"] += 10.0
    elif temps and any(temp > 30 for temp in temps):
        scores["Hurracurra Bird"] += 2.0
    
    # Medieval Bluetit - cycle + identical paths
    is_cycle = all(path[0] == path[-1] for path in flock_paths)
    all_identical = all(path == flock_paths[0] for path in flock_paths)
    if is_cycle and all_identical:
        scores["Medieval Bluetit"] += 10.0
    elif is_cycle:
        scores["Medieval Bluetit"] += 1.0
    
    # Sticky Wolfthroat - cycle but different paths, overlap with Medieval Bluetit
    if is_cycle and not all_identical:
        if medieval_bluetit_paths:
            flock_bops = set()
            for path in flock_paths:
                flock_bops.update(path)
            medieval_bops = set()
            for path in medieval_bluetit_paths:
                medieval_bops.update(path)
            overlap = len(flock_bops & medieval_bops) / len(flock_bops) if flock_bops else 0
            if overlap > 0.5:
                scores["Sticky Wolfthroat"] += 10.0
            elif overlap > 0.2:
                scores["Sticky Wolfthroat"] += 5.0
        else:
            scores["Sticky Wolfthroat"] += 3.0
    
    # Rusty Goldhammer - common prefix then diverge
    if len(flock_paths) > 1:
        min_len = min(len(p) for p in flock_paths)
        common_prefix = 0
        for i in range(min_len):
            if all(path[i] == flock_paths[0][i] for path in flock_paths):
                common_prefix += 1
            else:
                break
        
        start_points = [p[0] for p in flock_paths]
        end_points = [p[-1] for p in flock_paths]
        
        if common_prefix > min_len * 0.3 and len(set(start_points)) == 1 and len(set(end_points)) > 1:
            scores["Rusty Goldhammer"] += 10.0
        elif common_prefix > min_len * 0.2:
            scores["Rusty Goldhammer"] += 3.0
    
    # Flanking Blackfinch - same BOP set, different order
    path_sets = [set(path) for path in flock_paths]
    if len(path_sets) > 1:
        first_set = path_sets[0]
        all_same_set = all(s == first_set for s in path_sets)
        if all_same_set and not all_identical:
            scores["Flanking Blackfinch"] += 10.0
        elif all_same_set:
            scores["Flanking Blackfinch"] += 2.0
    
    # Red Firefinch - mostly same paths, occasional splits
    if len(flock_paths) > 1:
        path_counts = defaultdict(int)
        for path in flock_paths:
            path_counts[tuple(path)] += 1
        most_common_count = max(path_counts.values())
        similarity_ratio = most_common_count / len(flock_paths)
        if similarity_ratio >= 0.7:
            scores["Red Firefinch"] += 10.0
        elif similarity_ratio >= 0.5:
            scores["Red Firefinch"] += 5.0
        elif similarity_ratio >= 0.3:
            scores["Red Firefinch"] += 2.0
    
    return scores


def print_path_temperatures(flocks, temp_data):
    """Print temperature information for each path in each flock."""
    print("\n" + "="*80)
    print("PATH TEMPERATURE ANALYSIS")
    print("="*80)
    
    for flock_id in sorted(flocks.keys()):
        paths = flocks[flock_id]
        print(f"\nFlock {flock_id} ({len(paths)} birds):")
        print("-" * 80)
        
        for bird_idx, path in enumerate(paths, 1):
            print(f"  Bird {bird_idx} path: {' -> '.join(map(str, path))}")
            temps = []
            for bop_id in path:
                temp = temp_data.get(bop_id, None)
                if temp is not None:
                    temps.append(temp)
                    print(f"    BOP {bop_id}: {temp}°C")
                else:
                    print(f"    BOP {bop_id}: temperature unknown")
            
            if temps:
                print(f"    Temperature stats: min={min(temps):.1f}°C, max={max(temps):.1f}°C, avg={sum(temps)/len(temps):.1f}°C")
                all_hot = all(t > 30 for t in temps)
                print(f"    All BOPs hot (>30°C): {all_hot}")
            print()
    
    print("="*80 + "\n")


def classify_all_flocks(input_file, temp_file, species_file, output_file):
    """Main classification function with constraint: each species appears exactly once."""
    # Load data
    temp_data = load_temperature_data(temp_file)
    flocks = load_flock_data(input_file)
    all_species = load_species_list(species_file)
    
    # Print temperature information for all paths
    print_path_temperatures(flocks, temp_data)
    
    # First pass: identify Medieval Bluetit flocks (needed for Sticky Wolfthroat)
    medieval_bluetit_paths = []
    for flock_id, paths in flocks.items():
        is_cycle = all(path[0] == path[-1] for path in paths)
        all_identical = all(path == paths[0] for path in paths)
        if is_cycle and all_identical:
            medieval_bluetit_paths.extend(paths)
    
    # Calculate scores for each flock-species pair
    flock_scores = {}
    for flock_id, paths in flocks.items():
        flock_scores[flock_id] = get_species_scores(paths, temp_data, medieval_bluetit_paths, all_species)
    
    # Constraint satisfaction: assign each species to exactly one flock
    # Use greedy assignment: assign highest confidence matches first
    classifications = {}
    used_species = set()
    
    # Sort flocks by their maximum score to prioritize high-confidence matches
    flock_assignments = []
    for flock_id, scores in flock_scores.items():
        best_species = max(scores.items(), key=lambda x: x[1])
        flock_assignments.append((flock_id, best_species[0], best_species[1]))
    
    # Sort by score (descending) to assign best matches first
    flock_assignments.sort(key=lambda x: x[2], reverse=True)
    
    # Assign species, ensuring each appears exactly once
    for flock_id, species, score in flock_assignments:
        if species not in used_species:
            classifications[flock_id] = species
            used_species.add(species)
            print(f"Flock {flock_id}: {species} (confidence: {score:.2f})")
    
    # If any flocks remain unassigned (shouldn't happen with 6 flocks and 6 species)
    # assign remaining species to remaining flocks
    remaining_flocks = set(flocks.keys()) - set(classifications.keys())
    remaining_species = set(all_species) - used_species
    
    for flock_id in remaining_flocks:
        if remaining_species:
            # Assign the species with highest score for this flock
            best_species = max(remaining_species, key=lambda s: flock_scores[flock_id][s])
            classifications[flock_id] = best_species
            remaining_species.remove(best_species)
            print(f"Flock {flock_id}: {best_species} (fallback assignment)")
    
    # Write output
    with open(output_file, 'w') as f:
        f.write("Flock ID,Species\n")
        for flock_id in sorted(classifications.keys()):
            f.write(f"{flock_id},{classifications[flock_id]}\n")
    
    print(f"\nClassifications written to: {output_file}")
    print(f"All {len(all_species)} species assigned to {len(classifications)} flocks")
    return classifications


if __name__ == "__main__":
    input_file = "level3/level_3_a.in"
    temp_file = "level3/all_data_from_level_1_corrected.in"
    species_file = "level3/level_3_species.in"
    output_file = "level3/level_3_a.out"
    
    classify_all_flocks(input_file, temp_file, species_file, output_file)

