
import cv2
import numpy as np
import argparse
import json
from paddleocr import PaddleOCR
import os


SUPPORTED_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif')

def ocr_extract_with_boxes(image_path, ocr_engines, output_annotated_dir):
    
    print(f"--- Traitement de l'image : {image_path} ---")
    img = cv2.imread(image_path)
    if img is None:
        print(f"Erreur: Impossible de charger l'image {image_path}")
        return [] 

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    all_detections_for_image = []
    for ocr_engine in ocr_engines:
        ocr_result = ocr_engine.predict(img_rgb)
        print(f"Structure des résultats pour {image_path}: {ocr_result}")

        
        if ocr_result and len(ocr_result) > 0 and isinstance(ocr_result[0], dict):
            res = ocr_result[0]
            if 'rec_texts' in res and 'rec_scores' in res and 'rec_polys' in res:
                texts = res['rec_texts']
                scores = res['rec_scores']
                polys = res['rec_polys']

                for text, score, poly in zip(texts, scores, polys):
                    if score >= 0.6: 
                        pts = [tuple(map(int, point)) for point in poly]
                        pts_array = np.array(pts, dtype=np.int32)
                        cv2.polylines(img, [pts_array], isClosed=True, color=(0, 255, 0), thickness=2)

                        token = {
                            'text': text,
                            'confidence': round(float(score), 2),
                            'points': {
                                'top_left': pts[0],
                                'top_right': pts[1],
                                'bottom_right': pts[2],
                                'bottom_left': pts[3]
                            }
                        }
                        all_detections_for_image.append(token)
            else:
                print(f"Aucune détection de texte valide pour l'image {image_path} avec ce moteur OCR.")
        else:
            print(f"Aucun résultat OCR exploitable pour l'image {image_path} avec ce moteur OCR.")

    if not all_detections_for_image:
        print(f"Aucune détection de texte trouvée dans {image_path}")
        output_image_name = "annotated_" + os.path.basename(image_path)
        output_image_path = os.path.join(output_annotated_dir, output_image_name)
        cv2.imwrite(output_image_path, img)
        print(f"Image (sans annotations car pas de texte détecté) enregistrée : {output_image_path}")
        return []

  
    tokens_sorted = sorted(all_detections_for_image, key=lambda t: (t['points']['top_left'][1], t['points']['top_left'][0]))

    output_image_name = "annotated_" + os.path.basename(image_path)
    output_image_path = os.path.join(output_annotated_dir, output_image_name)
    cv2.imwrite(output_image_path, img)
    print(f"Image enregistrée avec annotations : {output_image_path}")

    return tokens_sorted

def main():
    parser = argparse.ArgumentParser(description="OCR sur un dossier d'images avec PaddleOCR")
    parser.add_argument("folder_path", help="Chemin vers le dossier contenant les images à traiter")
    parser.add_argument("--langs", default="fr", help="Langues séparées par des virgules (ex: fr,en,ar)")
    parser.add_argument("--output_json", default="ocr_results.json", help="Nom du fichier JSON de sortie")
    parser.add_argument("--output_annotated_dir", default="annotated_images", help="Dossier pour sauvegarder les images annotées")

    args = parser.parse_args()

    if not os.path.isdir(args.folder_path):
        print(f"Erreur: Le dossier spécifié n'existe pas : {args.folder_path}")
        return

    os.makedirs(args.output_annotated_dir, exist_ok=True)

    langs_list = [lang.strip() for lang in args.langs.split(',')]
    print(f"Initialisation des moteurs OCR pour les langues : {langs_list}...")
    try:
        ocr_engines = [PaddleOCR(lang=lang, use_textline_orientation=True) for lang in langs_list]
        print("Moteurs OCR initialisés.")
    except Exception as e:
        print(f"Erreur lors de l'initialisation de PaddleOCR : {e}")
        return

    all_images_ocr_data = {}

    for filename in os.listdir(args.folder_path):
        if filename.lower().endswith(SUPPORTED_EXTENSIONS):
            image_full_path = os.path.join(args.folder_path, filename)
            image_tokens = ocr_extract_with_boxes(image_full_path, ocr_engines, args.output_annotated_dir)
            all_images_ocr_data[filename] = image_tokens
        else:
            print(f"Ignoré (pas une image supportée) : {filename}")

    if all_images_ocr_data:
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(all_images_ocr_data, f, indent=4, ensure_ascii=False)
        print(f"\n✅ Tous les résultats OCR ont été sauvegardés dans : {args.output_json}")
    else:
        print("\nAucune image n'a été traitée ou trouvée dans le dossier.")

if __name__ == "__main__":
    main()

