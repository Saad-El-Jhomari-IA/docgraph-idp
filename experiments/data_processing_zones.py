import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch 
from transformers import AutoTokenizer, AutoModel 

from utils import get_bbox_center, is_within_zone, clean_ville_text, calculate_relative_position, extract_heuristic_features
from config import LABEL_MAP, NUM_HEURISTIC_FEATURES 


def run_ocr_on_image(image_path_or_cv_img, arg_ocr_engine):
    if arg_ocr_engine is None:
        print("Erreur: Moteur OCR non disponible pour run_ocr_on_image.")
        return []
    try:
        ocr_results_raw = arg_ocr_engine.ocr(image_path_or_cv_img, cls=True)
        tokens = []
        if ocr_results_raw and ocr_results_raw[0]:
            for line in ocr_results_raw[0]:
                bbox_coords = line[0]
                text = line[1][0]
                conf = line[1][1]
                pts = [tuple(map(int, point)) for point in bbox_coords]
                token = {
                    'text': text, 'confidence': round(conf, 2),
                    'points': {'top_left': pts[0], 'top_right': pts[1], 'bottom_right': pts[2], 'bottom_left': pts[3]}
                }
                tokens.append(token)
        return tokens
    except Exception as e:
        image_id = image_path_or_cv_img if isinstance(image_path_or_cv_img, str) else "image en mémoire"
        print(f"Erreur pendant l'OCR sur '{image_id}': {e}")
        return []


def annotate_ocr_tokens(tokens_ocr, current_target_zones):
    annotated_tokens = []
    assigned_token_indices = set()
    priority_labels = [
        "PRENOM_LATIN", "NOM_LATIN", "DATE_NAISSANCE_LATIN", "VILLE_LATIN",
        "CIN_VALEUR", "DATE_EXPIRATION_VALEUR"
    ]
    other_labels = [k for k in current_target_zones if k not in priority_labels]

    def assign_label_if_in_zone(token_index, token, label_key, zone_info):
        nonlocal assigned_token_indices
        if token_index in assigned_token_indices and label_key in priority_labels and token.get('label_semantique_priority', False):
             return None
        center_x, center_y = get_bbox_center(token['points'])
        if is_within_zone(center_x, center_y, zone_info['coords']):
            label = zone_info['label']
            if label == "VILLE_LATIN":
                token['text'] = clean_ville_text(token['text'])
            if label_key in priority_labels:
                 assigned_token_indices.add(token_index)
                 token['label_semantique_priority'] = True
            return label
        return None

    for i, token_original in enumerate(tokens_ocr):
        token = token_original.copy()
        token['label_semantique'] = "AUTRE"; token['label_semantique_priority'] = False
        label_found_for_this_token = None
        for label_key in priority_labels:
            zone_info = current_target_zones.get(label_key)
            if zone_info:
                assigned_label = assign_label_if_in_zone(i, token, label_key, zone_info)
                if assigned_label: label_found_for_this_token = assigned_label; break
        if not label_found_for_this_token:
             for label_key in other_labels:
                 zone_info = current_target_zones.get(label_key)
                 if zone_info:
                    assigned_label = assign_label_if_in_zone(i, token, label_key, zone_info)
                    if assigned_label: label_found_for_this_token = assigned_label; break
        if label_found_for_this_token: token['label_semantique'] = label_found_for_this_token
        annotated_tokens.append(token)
    return annotated_tokens


def create_node_features(annotated_tokens, image_width, image_height,
                         arg_tokenizer_lm, arg_language_model_lm, arg_device_lm, arg_embedding_dim_lm):
    node_features_list = []
    num_spatial_features = 5
    total_feature_dim = arg_embedding_dim_lm + num_spatial_features + NUM_HEURISTIC_FEATURES

    use_real_embeddings = arg_tokenizer_lm is not None and arg_language_model_lm is not None

    for token in annotated_tokens:
        text_to_embed = token.get('text', "")
        if use_real_embeddings and text_to_embed.strip():
            try:
                inputs = arg_tokenizer_lm(text_to_embed, return_tensors="pt",
                                   truncation=True, max_length=64, padding="max_length")
                inputs = {k: v.to(arg_device_lm) for k, v in inputs.items()}
                with torch.no_grad(): outputs = arg_language_model_lm(**inputs)
                text_emb = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
                if text_emb.ndim == 0 or text_emb.size != arg_embedding_dim_lm:
                    text_emb = np.zeros(arg_embedding_dim_lm, dtype=np.float32)
            except Exception: text_emb = np.zeros(arg_embedding_dim_lm, dtype=np.float32)
        else: text_emb = np.zeros(arg_embedding_dim_lm, dtype=np.float32)

        bbox_points = token.get('points', {}); default_point = (0,0)
        p_tl = bbox_points.get('top_left', default_point); p_tr = bbox_points.get('top_right', default_point)
        p_br = bbox_points.get('bottom_right', default_point); p_bl = bbox_points.get('bottom_left', default_point)
        x_coords = [p_tl[0], p_tr[0], p_br[0], p_bl[0]]; y_coords = [p_tl[1], p_tr[1], p_br[1], p_bl[1]]
        x_min, x_max = min(x_coords) if all(isinstance(c, (int, float)) for c in x_coords) else 0, \
                       max(x_coords) if all(isinstance(c, (int, float)) for c in x_coords) else 0
        y_min, y_max = min(y_coords) if all(isinstance(c, (int, float)) for c in y_coords) else 0, \
                       max(y_coords) if all(isinstance(c, (int, float)) for c in y_coords) else 0

        norm_x_center = ((x_min + x_max) / 2) / image_width if image_width > 0 else 0
        norm_y_center = ((y_min + y_max) / 2) / image_height if image_height > 0 else 0
        norm_width = (x_max - x_min) / image_width if image_width > 0 else 0
        norm_height = (y_max - y_min) / image_height if image_height > 0 else 0
        spatial_features = np.array([
            norm_x_center, norm_y_center, norm_width, norm_height, token.get('confidence', 0.0)
        ], dtype=np.float32)
        heuristic_fts = extract_heuristic_features(text_to_embed)
        node_features_list.append(np.concatenate((text_emb, spatial_features, heuristic_fts)))

    if not node_features_list: return np.empty((0, total_feature_dim), dtype=np.float32)
    return np.array(node_features_list, dtype=np.float32)

def create_graph_edges_knn(annotated_tokens, k):
    num_nodes = len(annotated_tokens)
    if num_nodes <= 1: return np.array([], dtype=np.int64).reshape(2, 0), np.array([], dtype=np.float32).reshape(0,3)
    centers = np.array([get_bbox_center(token['points']) for token in annotated_tokens])
    if centers.size == 0 or centers.ndim != 2 or centers.shape[1] != 2 :
         return np.array([], dtype=np.int64).reshape(2, 0), np.array([], dtype=np.float32).reshape(0,3)
    k_actual = min(k + 1, num_nodes)
    nbrs = NearestNeighbors(n_neighbors=k_actual, algorithm='ball_tree').fit(centers)
    _, indices = nbrs.kneighbors(centers)
    edge_list_source, edge_list_target, edge_features_list = [], [], []
    for i in range(num_nodes):
        center_i = centers[i]
        for j_idx in range(1, k_actual):
            neighbor_idx = indices[i, j_idx]
            center_neighbor = centers[neighbor_idx]
            dist, rel_dx, rel_dy = calculate_relative_position(center_i, center_neighbor)
            edge_list_source.append(i); edge_list_target.append(neighbor_idx)
            edge_features_list.append([dist, rel_dx, rel_dy])
    if not edge_list_source: return np.array([], dtype=np.int64).reshape(2, 0), np.array([], dtype=np.float32).reshape(0,3)
    return np.array([edge_list_source, edge_list_target], dtype=np.int64), np.array(edge_features_list, dtype=np.float32)

def create_graph_data_for_json(annotated_tokens, image_width, image_height, k_neighbors,
                               arg_tokenizer_lm, arg_language_model_lm, arg_device_lm, arg_embedding_dim_lm):
    current_embedding_dim = arg_embedding_dim_lm if arg_language_model_lm is not None else 0
    total_feature_dim = current_embedding_dim + 5 + NUM_HEURISTIC_FEATURES

    if not annotated_tokens:
        return {
            "node_features_shape": (0, total_feature_dim), "node_labels": [], "edge_index": [[], []],
            "edge_features_shape": (0, 3), "annotated_tokens": [], "image_width": image_width, "image_height": image_height
        }
    node_features_array = create_node_features(
        annotated_tokens, image_width, image_height,
        arg_tokenizer_lm, arg_language_model_lm, arg_device_lm, current_embedding_dim
    )
    node_labels_list = [LABEL_MAP.get(token['label_semantique'], LABEL_MAP["AUTRE"]) for token in annotated_tokens]
    edge_index_array, edge_features_array = create_graph_edges_knn(annotated_tokens, k_neighbors)
    return {
        "node_features_shape": node_features_array.shape, "node_labels": node_labels_list,
        "edge_index": edge_index_array.tolist(), "edge_features_shape": edge_features_array.shape,
        "annotated_tokens": annotated_tokens, "image_width": image_width, "image_height": image_height
    }