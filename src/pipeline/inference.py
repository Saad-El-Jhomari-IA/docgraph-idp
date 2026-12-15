import torch
import cv2
import numpy as np
import json
import os
import sys
import argparse
from paddleocr import PaddleOCR

from model import OcrGNN
from spatial_graph_builder import SpatialGraphConstruction
from graph4nlp.pytorch.data.data import GraphData

class PaddleOCRInferenceEngine:
    
    
    def __init__(self, model_path, vocab_path="./ocr_dataset/processed/spatial_graph_k4/vocab.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.vocab_path = vocab_path
        
       
        self.k_neighbors = 4
        self.text_embed_size = 256
        self.geometry_feat_size = 4
        self.gnn_hidden_size = 128
        self.num_gnn_layers = 2
        self.num_heads = 8
        self.classifier_dropout = 0.3
        
       
        self.label_map = {
            "Autre": 0, "Prenom": 1, "Nom": 2, "Date_de_naissance": 3, 
            "Date_d_expiration": 4, "CIN": 5, "Ville": 6
        }
        self.inv_label_map = {v: k for k, v in self.label_map.items()}
        
        
        self.colors = {
            "Prenom": (255, 0, 0),          
            "Nom": (0, 255, 0),             
            "Date_de_naissance": (0, 0, 255), 
            "Date_d_expiration": (255, 255, 0), 
            "CIN": (255, 0, 255),           
            "Ville": (0, 255, 255),         
            "Autre": (128, 128, 128)        
        }
        
        self._load_models()
    
    def _load_models(self):
        """Charge le vocabulaire et le modèle GNN entraîné"""
        print(" Chargement du vocabulaire...")
        try:
            self.vocab_model = torch.load(self.vocab_path, map_location=self.device)
            print(f" Vocabulaire chargé: {self.vocab_model.in_word_vocab.get_vocab_size()} mots")
        except FileNotFoundError:
            print(f" Erreur: Vocabulaire non trouvé à {self.vocab_path}")
            sys.exit(1)
        
        print(" Chargement du modèle GNN...")
        try:
            self.model = OcrGNN(
                vocab_size=self.vocab_model.in_word_vocab.get_vocab_size(),
                num_classes=len(self.label_map),
                text_embed_size=self.text_embed_size,
                geometry_feat_size=self.geometry_feat_size,
                gnn_hidden_size=self.gnn_hidden_size,
                num_gnn_layers=self.num_gnn_layers,
                num_heads=self.num_heads,
                classifier_dropout=self.classifier_dropout
            ).to(self.device)
            
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            self.model.eval()
            print(" Modèle GNN chargé et prêt")
        except FileNotFoundError:
            print(f" Erreur: Modèle non trouvé à {self.model_path}")
            sys.exit(1)
        
        
        print(" Initialisation de PaddleOCR avec votre configuration...")
        self.ocr = PaddleOCR(
            use_doc_orientation_classify=True,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang='en',
            device="cpu",
            enable_mkldnn=True,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="en_PP-OCRv3_mobile_rec",
            text_det_limit_side_len=960,
            text_det_limit_type="max",
            text_det_box_thresh=0.6,
            text_det_unclip_ratio=1.6,
            text_recognition_batch_size=25,
            enable_hpi=False,
            cpu_threads=4,
            precision="fp16",
            use_tensorrt=False
        )
        print(" OCR initialisé")
        
        
        self.graph_builder = SpatialGraphConstruction(k=self.k_neighbors)
    
    def extract_and_process_ocr(self, image_path, confidence_threshold=0.8):
        """
        Extrait le texte avec votre configuration PaddleOCR et parse le résultat
        """
        print(f" Extraction OCR de {image_path} avec votre configuration...")
        
        try:
          
            result = self.ocr.predict(image_path)
            
            if not result:
                print(" Aucun résultat OCR")
                return []
            
            print(f" PaddleOCR result type: {type(result)}")
            print(f" Number of result objects: {len(result)}")
            
            
            formatted_results = []
            
            for res_obj in result:
                print(f" Processing result object of type: {type(res_obj)}")
                
                
                if hasattr(res_obj, 'res'):
                    res_data = res_obj.res
                    print(f" Found 'res' attribute, type: {type(res_data)}")
                else:
                    print(" No 'res' attribute found")
                    continue
                
                
                if isinstance(res_data, dict):
                    rec_texts = res_data.get('rec_texts', [])
                    rec_scores = res_data.get('rec_scores', [])
                    rec_polys = res_data.get('rec_polys', [])
                    
                    print(f" Extracted data:")
                    print(f"   - {len(rec_texts)} texts")
                    print(f"   - {len(rec_scores)} scores") 
                    print(f"   - {len(rec_polys)} polygons")
                    
                  
                    if len(rec_texts) == len(rec_scores) == len(rec_polys):
                        for i, (text, score, poly) in enumerate(zip(rec_texts, rec_scores, rec_polys)):
                            
                            if score >= confidence_threshold and text.strip():
                               
                                if i < 5:
                                    print(f"  Element {i}: '{text}' (score: {score:.3f})")
                                
                                
                                if isinstance(poly, (list, np.ndarray)) and len(poly) >= 4:
                                    
                                    points_array = np.array(poly[:4])
                                    points_list = [[int(p[0]), int(p[1])] for p in points_array]
                                    
                                    formatted_item = {
                                        "text": text,
                                        "confidence": float(score),
                                        "points_list": points_list,
                                        "points": {
                                            "top_left": points_list[0],
                                            "top_right": points_list[1],
                                            "bottom_right": points_list[2],
                                            "bottom_left": points_list[3]
                                        }
                                    }
                                    formatted_results.append(formatted_item)
                    else:
                        print("  Incohérence dans les tailles des listes de données")
                else:
                    print(f"  res_data n'est pas un dictionnaire: {type(res_data)}")
            
            if not formatted_results:
                print("  Aucun texte retenu après filtrage")
                return []
            
           
            tokens_sorted = sorted(formatted_results, 
                                 key=lambda t: (t['points']['top_left'][1], t['points']['top_left'][0]))
            
            print(f" {len(tokens_sorted)} éléments textuels extraits et triés")
            
         
            print(" Premiers éléments extraits:")
            for i, item in enumerate(tokens_sorted[:5]):
                print(f"  {i}: '{item['text']}' (conf: {item['confidence']:.3f})")
            
            return tokens_sorted
            
        except Exception as e:
            print(f" Erreur lors de l'extraction OCR: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def build_graph_for_inference(self, ocr_results):
        """Construit un graphe à partir des résultats OCR"""
        print("  Construction du graphe spatial...")
        
        if not ocr_results:
            return None
        
       
        graph = self.graph_builder.topology(raw_text_data=ocr_results)
        if graph is None:
            print("❌ Erreur lors de la construction du graphe")
            return None
        
        
        token_ids = []
        geometry_features = []
        
        print("🔤 Vectorisation des tokens...")
        for i, ocr_item in enumerate(ocr_results):
           
            text = ocr_item['text']
            words = text.lower().split()
            word = words[0] if words else '<unk>'
            token_id = self.vocab_model.in_word_vocab.getIndex(word)
            token_ids.append(token_id)
            
            
            points = ocr_item['points']
            x_coords = [p[0] for p in points.values()]
            y_coords = [p[1] for p in points.values()]
            
            cx = sum(x_coords) / 4 / 1000.0
            cy = sum(y_coords) / 4 / 500.0
            w = (max(x_coords) - min(x_coords)) / 1000.0
            h = (max(y_coords) - min(y_coords)) / 500.0
            
            geometry_features.append([cx, cy, w, h])
        
        
        graph.node_features['token_id'] = torch.tensor(token_ids, dtype=torch.long)
        graph.node_features['geometry_feat'] = torch.tensor(geometry_features, dtype=torch.float)
        graph.node_features['label_id'] = torch.zeros(len(ocr_results), dtype=torch.long)
        
        print(f" Graphe construit: {len(ocr_results)} nœuds, {len(graph.get_all_edges())} arêtes")
        return graph
    
    def predict(self, graph):
        """Fait une prédiction avec le modèle GNN"""
        print(" Prédiction avec le modèle GNN...")
        
        graph = graph.to(self.device)
        
        with torch.no_grad():
            output_graph = self.model(graph)
            logits = output_graph.node_features['logits']
            predictions = torch.argmax(logits, dim=1)
            probabilities = torch.softmax(logits, dim=1)
            confidence_scores = torch.max(probabilities, dim=1)[0]
        
       
        predicted_labels = [self.inv_label_map[pred.item()] for pred in predictions]
        confidences = confidence_scores.cpu().numpy()
        
        print(f" Prédictions terminées")
        return predicted_labels, confidences
    
    def visualize_results(self, image_path, ocr_results, predictions, confidences, output_path):
        """Visualise les résultats sur l'image"""
        print(" Génération de l'image annotée...")
        
       
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Erreur: Impossible de charger l'image {image_path}")
            return False
        
        print(f" Dessin de {len(ocr_results)} boîtes englobantes...")
        
        
        for i, (ocr_item, label, confidence) in enumerate(zip(ocr_results, predictions, confidences)):
            text = ocr_item['text']
            
            
            pts = np.array(ocr_item['points_list'], np.int32).reshape((-1, 1, 2))
            
           
            color = self.colors.get(label, (255, 255, 255))
            
           
            cv2.polylines(image, [pts], isClosed=True, color=color, thickness=2)
            
            
            display_text = f"{label} ({confidence:.2f})"
            
          
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            font_thickness = 1
            
           
            (text_width, text_height), baseline = cv2.getTextSize(
                display_text, font, font_scale, font_thickness
            )
            
           
            first_point = pts[0][0]
            text_x = int(first_point[0])
            text_y = max(text_height + 5, int(first_point[1]) - 5)
            
           
            cv2.rectangle(image, 
                         (text_x, text_y - text_height - 3),
                         (text_x + text_width + 4, text_y + baseline - 2),
                         color, -1)
            
         
            cv2.putText(image, display_text, (text_x + 2, text_y - 2),
                       font, font_scale, (0, 0, 0), font_thickness)
            
          
            if i < 3:
                print(f"  Element {i} '{text}' -> {label} (conf: {confidence:.3f})")
        
       
        success = cv2.imwrite(output_path, image)
        if success:
            print(f" Image annotée sauvegardée: {output_path}")
            return True
        else:
            print(f" Erreur lors de la sauvegarde: {output_path}")
            return False
    
    def save_results_json(self, ocr_results, predictions, confidences, output_path):
        """Sauvegarde les résultats au format JSON"""
        print(" Sauvegarde des résultats JSON...")
        
        results = {
            "entities": [],
            "summary": {
                "total_entities": len(predictions),
                "entities_by_type": {}
            }
        }
        
       
        for label in predictions:
            if label in results["summary"]["entities_by_type"]:
                results["summary"]["entities_by_type"][label] += 1
            else:
                results["summary"]["entities_by_type"][label] = 1
        
       
        for ocr_item, label, confidence in zip(ocr_results, predictions, confidences):
            entity = {
                "text": ocr_item["text"],
                "label": label,
                "confidence": float(confidence),
                "ocr_confidence": ocr_item["confidence"],
                "bounding_box": ocr_item["points"]
            }
            results["entities"].append(entity)
        
    
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f" Résultats JSON sauvegardés: {output_path}")
    
    def process_image(self, image_path, output_dir="./output"):
        """Traite une image complète: OCR → Graphe → Prédiction → Visualisation"""
        print(f"\n TRAITEMENT AVEC NOUVELLE API PADDLEOCR: {image_path}")
        print("=" * 70)
        
      
        os.makedirs(output_dir, exist_ok=True)
        
      
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        
        ocr_results = self.extract_and_process_ocr(image_path)
        if not ocr_results:
            print(" Aucun texte extrait, arrêt du traitement")
            return False
        
      
        graph = self.build_graph_for_inference(ocr_results)
        if graph is None:
            print(" Impossible de construire le graphe, arrêt du traitement")
            return False
        
       
        predictions, confidences = self.predict(graph)
        
        
        print("\n RÉSULTATS DES PRÉDICTIONS:")
        print("-" * 50)
        for ocr_item, label, confidence in zip(ocr_results, predictions, confidences):
            status = "🟢" if confidence > 0.8 else "🟡" if confidence > 0.5 else "🔴"
            print(f"{status} '{ocr_item['text']}' → {label} (confiance: {confidence:.3f})")
        
        
        output_image = os.path.join(output_dir, f"{base_name}_classified.png")
        output_json = os.path.join(output_dir, f"{base_name}_entities.json")
        
    
        self.visualize_results(image_path, ocr_results, predictions, confidences, output_image)
        
   
        self.save_results_json(ocr_results, predictions, confidences, output_json)
        
        print(f"\n TRAITEMENT TERMINÉ!")
        print(f" Image classifiée: {output_image}")
        print(f" Entités JSON: {output_json}")
        
        return True

def main():
    """Fonction principale avec interface ligne de commande"""
    parser = argparse.ArgumentParser(description='Classification d\'entités avec PaddleOCR API')
    
    parser.add_argument('--image', '-i', required=True,
                       help='Chemin vers l\'image d\'entrée')
    
    parser.add_argument('--model', '-m', required=True,
                       help='Chemin vers le modèle entraîné (.pth)')
    
    parser.add_argument('--vocab', '-v', 
                       default="./ocr_dataset/processed/spatial_graph_k4/vocab.pt",
                       help='Chemin vers le vocabulaire')
    
    parser.add_argument('--output', '-o', default="./paddleocr_output",
                       help='Dossier de sortie pour les résultats')
    
    args = parser.parse_args()
    
  
    if not os.path.exists(args.image):
        print(f" Erreur: Image non trouvée: {args.image}")
        sys.exit(1)
    
    if not os.path.exists(args.model):
        print(f" Erreur: Modèle non trouvé: {args.model}")
        sys.exit(1)
    
    if not os.path.exists(args.vocab):
        print(f" Erreur: Vocabulaire non trouvé: {args.vocab}")
        sys.exit(1)
    
    
    print(" Initialisation du moteur d'inférence avec PaddleOCR API...")
    engine = PaddleOCRInferenceEngine(args.model, args.vocab)
    
   
    success = engine.process_image(args.image, args.output)
    
    if success:
        print("\n Classification terminée avec succès!")
    else:
        print("\n Échec de la classification")
        sys.exit(1)

if __name__ == "__main__":
    main()