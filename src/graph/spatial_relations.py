import json
import numpy as np

def calculate_centroid(points_dict):
    """Calcule le centroïde d'un bounding box."""
    x_coords = [p[0] for p in points_dict.values()]
    y_coords = [p[1] for p in points_dict.values()]
    return np.array([sum(x_coords) / len(x_coords), sum(y_coords) / len(y_coords)])

def get_spatial_relation(box1, box2):
    """Détermine la relation spatiale (distance, position) entre deux boîtes."""
    c1 = calculate_centroid(box1['points'])
    c2 = calculate_centroid(box2['points'])
    
    distance = np.linalg.norm(c1 - c2)
    dist_cat = "proche" if distance < 300 else "loin"

    dx = c2[0] - c1[0]
    dy = c2[1] - c1[1]

    if abs(dx) > abs(dy): 
        pos_cat = "droite" if dx > 0 else "gauche"
    else: 
        pos_cat = "bas" if dy > 0 else "haut"
        
    return f"{dist_cat}-{pos_cat}"


def add_relations_to_annotated_data(annotated_json_path, output_json_path):
    print(f"Chargement de {annotated_json_path}...")
    with open(annotated_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    new_data = {}
    for image_filename, tokens in data.items():
     
        for i, token in enumerate(tokens):
            token['id'] = f"token_{i}"
        
        relations = []
        for i in range(len(tokens)):
            for j in range(len(tokens)):
                if i == j: continue
                
                token1 = tokens[i]
                token2 = tokens[j]
                
                relation_type = get_spatial_relation(token1, token2)
                
                relations.append({
                    "from_id": token1['id'],
                    "to_id": token2['id'],
                    "type": relation_type
                })
        
        new_data[image_filename] = {
            "tokens": tokens,
            "relations": relations
        }

    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(new_data, f, indent=2, ensure_ascii=False)
    print(f"JSON avec relations sauvegardé dans : {output_json_path}")


if __name__ == "__main__":
    add_relations_to_annotated_data(
        "annotated_ocr_results_specific_tolerances_mixed_1.json",
        "relational_ocr_data_1.json"
    )