def fast_read(u):
    if u == 0:
        s = "level1/level_1_sample.in"
    else:
        s = "level1/level_1_" + chr(ord('a') + u - 1) + ".in"
    
    try:
        fin = open(s, 'r')
    except IOError:
        print("No input.\n")
        return
    
    try:
        fout = open(str(u) + ".out", 'w')
    except IOError:
        print("No output.")
        fin.close()
        return
    
    solve(fin, fout)
    
    fin.close()
    fout.flush()
    fout.close()
    print(f"Finished Test #{u}")


def solve(fin, fout):
    # Read the CSV header
    header = fin.readline().strip()
    
    # Parse BOP data
    bops = []
    for line in fin:
        line = line.strip()
        if not line:
            continue
        
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 3:
            continue
        
        try:
            bop_id = int(parts[0])
            # Handle temperature - might be a number or text
            try:
                temperature = int(parts[1])
            except ValueError:
                # If temperature is not a number, treat it as very low priority
                temperature = -1
            humidity = int(parts[2])
            
            bops.append((bop_id, temperature, humidity))
        except (ValueError, IndexError):
            # Skip invalid lines
            continue
    
    # Sort: most popular first
    # 1. Higher temperature is preferred
    # 2. For same temperature, lower humidity is preferred
    # 3. For ties, lower BOP ID comes first
    bops.sort(key=lambda x: (-x[1], x[2], x[0]))
    
    # Write output: BOP IDs separated by spaces
    bop_ids = [str(bop[0]) for bop in bops]
    fout.write(' '.join(bop_ids))



if __name__ == "__main__":
    for i in range(0, 6):
        fast_read(i)

