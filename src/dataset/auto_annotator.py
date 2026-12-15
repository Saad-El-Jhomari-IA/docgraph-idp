import json
import math


CLASSES_CIBLES = ["Prenom", "Nom", "Date_de_naissance", "Date_d_expiration", "CIN", "Ville", "Autre"]


TEMPLATE_FIELDS = [
    
    {
        "label": "Prenom", "source_template": "Template 1",
        "points": {"top_left": [284, 126], "top_right": [346, 126], "bottom_right": [346, 148], "bottom_left": [284, 148]}
    },
    {
        "label": "Nom", "source_template": "Template 1",
        "points": {"top_left": [287, 185], "top_right": [380, 185], "bottom_right": [380, 206], "bottom_left": [287, 206]}
    },
    {
        "label": "Date_de_naissance", "source_template": "Template 1",
        "points": {"top_left": [465, 214], "top_right": [575, 214], "bottom_right": [575, 234], "bottom_left": [465, 234]}
    },
    {
        "label": "Ville", "source_template": "Template 1",
        "points": {"top_left": [305, 274], "top_right": [388, 274], "bottom_right": [388, 294], "bottom_left": [305, 294]}
    },
    {
        "label": "Date_d_expiration", "source_template": "Template 1", 
        "points": {"top_left": [460, 462], "top_right": [670, 458], "bottom_right": [670, 477], "bottom_left": [460, 482]}
    },
    {
        "label": "CIN", "source_template": "Template 1",
        "points": {"top_left": [103, 463], "top_right": [189, 463], "bottom_right": [189, 479], "bottom_left": [103, 479]}
    },
    
    {
        "label": "Prenom", "source_template": "Template 2", 
        "points": {"top_left": [320, 135], "top_right": [386, 135], "bottom_right": [386, 156], "bottom_left": [320, 156]}
    },
    {
        "label": "Nom", "source_template": "Template 2",
        "points": {"top_left": [329, 198], "top_right": [420, 198], "bottom_right": [420, 219], "bottom_left": [329, 219]}
    },
    {
        "label": "Date_de_naissance", "source_template": "Template 2",
        "points": {"top_left": [520, 230], "top_right": [629, 230], "bottom_right": [629, 250], "bottom_left": [520, 250]}
    },
    {
        "label": "Ville", "source_template": "Template 2",
        "points": {"top_left": [349, 297], "top_right": [442, 297], "bottom_right": [442, 317], "bottom_left": [349, 317]}
    },
    {
        "label": "CIN", "source_template": "Template 2",
        "points": {"top_left": [137, 485], "top_right": [218, 485], "bottom_right": [218, 503], "bottom_left": [137, 503]}
    },
    {
        "label": "Date_d_expiration", "source_template": "Template 2", 
        "points": {"top_left": [514, 487], "top_right": [725, 483], "bottom_right": [725, 504], "bottom_left": [514, 508]}
    }
]


LABEL_TOLERANCES = {
    "Prenom": 62,
    "Nom": 40,
    "Date_de_naissance": 10,
    "Date_d_expiration": 30,
    "CIN": 10,
    "Ville": 40
}


DEFAULT_COORDINATE_TOLERANCE = 40 

def calculate_centroid(points_dict):
    """Calcule le centroïde d'un bounding box."""
    if isinstance(points_dict, dict): 
        x_coords = [points_dict['top_left'][0], points_dict['top_right'][0], points_dict['bottom_right'][0], points_dict['bottom_left'][0]]
        y_coords = [points_dict['top_left'][1], points_dict['top_right'][1], points_dict['bottom_right'][1], points_dict['bottom_left'][1]]
    else: 
         x_coords = [p[0] for p in points_dict]
         y_coords = [p[1] for p in points_dict]
    return sum(x_coords) / len(x_coords), sum(y_coords) / len(y_coords)

def euclidean_distance(point1, point2):
    """Calcule la distance euclidienne entre deux points."""
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def annotate_ocr_data(ocr_results_json_path, annotated_output_json_path):
    """
    Annote les données OCR en se basant sur la proximité des coordonnées
    avec les champs des templates, en utilisant des tolérances spécifiques par label.
    """
    try:
        with open(ocr_results_json_path, 'r', encoding='utf-8') as f:
            all_images_ocr_data = json.load(f)
    except FileNotFoundError:
        print(f"Erreur: Le fichier JSON d'entrée '{ocr_results_json_path}' n'a pas été trouvé.")
        return
    except json.JSONDecodeError:
        print(f"Erreur: Le fichier JSON d'entrée '{ocr_results_json_path}' n'est pas valide.")
        return

    annotated_data = {}

    
    template_field_centroids = []
    for field in TEMPLATE_FIELDS:
        template_field_centroids.append({
            "label": field["label"],
            "centroid": calculate_centroid(field["points"]),
            "source_template": field.get("source_template", "N/A")
        })

    for image_filename, tokens in all_images_ocr_data.items():
        print(f"Annotation de l'image : {image_filename}")
        annotated_tokens = []
        if not tokens: 
            annotated_data[image_filename] = []
            continue

        for token in tokens:
            token_centroid = calculate_centroid(token['points'])
            
            best_match_label = "Autre"
            min_distance_for_accepted_match = float('inf')
            accepted_match_details = None
            
            overall_min_distance = float('inf')
            overall_closest_template_details = None

            for template_field_info in template_field_centroids:
                template_centroid = template_field_info["centroid"]
                distance = euclidean_distance(token_centroid, template_centroid)

                if distance < overall_min_distance:
                    overall_min_distance = distance
                    overall_closest_template_details = template_field_info

                current_label_tolerance = LABEL_TOLERANCES.get(
                    template_field_info["label"], 
                    DEFAULT_COORDINATE_TOLERANCE
                )

                if distance <= current_label_tolerance:
                    if distance < min_distance_for_accepted_match:
                        min_distance_for_accepted_match = distance
                        best_match_label = template_field_info["label"]
                        accepted_match_details = template_field_info.copy()
                        accepted_match_details["tolerance_used"] = current_label_tolerance
            
            annotated_token = token.copy()
            annotated_token['label'] = best_match_label
            
            if accepted_match_details:
                annotated_token['debug_match_info'] = {
                    "matched_field_label": accepted_match_details["label"],
                    "matched_field_centroid": [round(c, 2) for c in accepted_match_details["centroid"]],
                    "token_centroid": [round(c, 2) for c in token_centroid],
                    "distance": round(min_distance_for_accepted_match, 2),
                    "source_template": accepted_match_details["source_template"],
                    "tolerance_used": accepted_match_details["tolerance_used"]
                }
            elif overall_closest_template_details:
                tolerance_for_closest = LABEL_TOLERANCES.get(
                    overall_closest_template_details["label"],
                    DEFAULT_COORDINATE_TOLERANCE
                )
                annotated_token['debug_match_info'] = {
                    "closest_field_label (rejected)": overall_closest_template_details["label"],
                    "closest_field_centroid": [round(c, 2) for c in overall_closest_template_details["centroid"]],
                    "token_centroid": [round(c, 2) for c in token_centroid],
                    "distance_to_closest": round(overall_min_distance, 2),
                    "source_template": overall_closest_template_details["source_template"],
                    "tolerance_for_closest": tolerance_for_closest,
                    "reason_for_rejection": f"Distance ({round(overall_min_distance,2)}) > Tolerance ({tolerance_for_closest})"
                }
            annotated_tokens.append(annotated_token)
        
        annotated_data[image_filename] = annotated_tokens

    with open(annotated_output_json_path, 'w', encoding='utf-8') as f:
        json.dump(annotated_data, f, indent=4, ensure_ascii=False)
    print(f"\n Données annotées sauvegardées dans : {annotated_output_json_path}")

if __name__ == "__main__":
    
    input_ocr_json = "mixed.json" 
    
    output_annotated_json = "annotated_ocr_results_specific_tolerances_mixed_1.json" 
    
    print(f"Utilisation de tolérances spécifiques par label. Défaut: {DEFAULT_COORDINATE_TOLERANCE}px")
    print(f"Tolérances spécifiques: {LABEL_TOLERANCES}")
    
   
    annotate_ocr_data(input_ocr_json, output_annotated_json)

  
    print("\n--- Exemple d'annotations (première image si disponible) ---")
    try:
        with open(output_annotated_json, 'r', encoding='utf-8') as f:
            results = json.load(f)
            if results: 
                first_image_key = next(iter(results), None) 
                if first_image_key and results[first_image_key]: 
                    print(f"Image: {first_image_key}")
                    for token in results[first_image_key][:15]:
                        print(f"  Texte: '{token['text']}', Label: {token['label']}")
                        if 'debug_match_info' in token:
                             print(f"    Debug: {token['debug_match_info']}")
                elif first_image_key:
                    print(f"Image: {first_image_key} - Aucun token trouvé.")
                else:
                    print("Aucune image trouvée dans les résultats annotés.")
            else:
                print("Aucune donnée annotée à afficher (le fichier de sortie est peut-être vide).")
    except FileNotFoundError:
        print(f"Le fichier de sortie '{output_annotated_json}' n'a pas été créé. Vérifiez les erreurs précédentes.")
    except Exception as e:
        print(f"Impossible d'afficher l'exemple des résultats: {e}")