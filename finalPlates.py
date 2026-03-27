import re
from collections import defaultdict, Counter

INPUT_FILE = "detected_plates.txt"
OUTPUT_FILE = "detected_plates.txt"

# Read detected plates from the file
def read_detected_plates(file_path):
    plates = []
    with open(file_path, "r") as file:
        for line in file:
            match = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) - (.+)", line.strip())
            if match:
                timestamp, plate_text = match.groups()
                plates.append((timestamp, plate_text.strip()))
    return plates

# Get all substrings of a word with a given length
def get_substrings(word, length=3):
    return {word[i:i+length] for i in range(len(word) - length + 1)}

# Check if two plate texts share at least one common substring of length 3
def are_similar(plate1, plate2):
    return len(get_substrings(plate1, 3) & get_substrings(plate2, 3)) >= 1

# Check if at least 3 characters are in the exact same position in both plates
def same_position_match(plate1, plate2):
    return sum(c1 == c2 for c1, c2 in zip(plate1, plate2)) >= 3

# Group similar plates together
def group_plates(plates):
    clusters = []
    for timestamp, plate_text in plates:
        found_cluster = False
        for cluster in clusters:
            if any(are_similar(plate_text, existing_plate) or same_position_match(plate_text, existing_plate) 
                   for _, existing_plate in cluster):
                cluster.append((timestamp, plate_text))
                found_cluster = True
                break
        
        if not found_cluster:
            clusters.append([(timestamp, plate_text)])

    return clusters

# Pick the most frequent plate text from a cluster
def get_most_likely_plate(cluster):
    plate_counter = Counter([plate for _, plate in cluster])
    for plate, _ in plate_counter.most_common():
        if 6 <= len(plate) <= 8:  
            return plate
    return None  

# Process plates, group them, and save final results
def process_plates():
    plates = read_detected_plates(INPUT_FILE)
    grouped_plates = group_plates(plates)

    final_plates = []
    for cluster in grouped_plates:
        best_plate = get_most_likely_plate(cluster)
        if best_plate:  
            first_timestamp = cluster[0][0]
            final_plates.append(f"{first_timestamp} - {best_plate}")

    with open(OUTPUT_FILE, "w") as file:
        file.write("\n".join(final_plates))
    
    print(f"Processed {len(plates)} detections into {len(final_plates)} unique plates.")
    print(f"Results saved in '{OUTPUT_FILE}'.")

if __name__ == "__main__":
    process_plates()





