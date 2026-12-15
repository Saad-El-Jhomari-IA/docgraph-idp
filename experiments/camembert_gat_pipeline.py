import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import dgl
import json
import argparse
from transformers import CamembertModel, CamembertTokenizer
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


from graph4nlp.pytorch.data.data import GraphData
from graph4nlp.pytorch.modules.graph_embedding import GAT
from graph4nlp.pytorch.modules.prediction.classification.node_classification import FeedForwardNN




print("Chargement des modèles et configuration...")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKENIZER = CamembertTokenizer.from_pretrained('camembert-base')
BERT_MODEL = CamembertModel.from_pretrained('camembert-base').to(DEVICE)
BERT_MODEL.eval()  

LABEL_MAP = {"Prenom": 0, "Nom": 1, "Date_de_naissance": 2, "Date_d_expiration": 3, "CIN": 4, "Ville": 5, "Autre": 6}

INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
NUM_CLASSES = len(LABEL_MAP)
print(f"Appareil utilisé : {DEVICE}")
print("Configuration terminée.")

def build_graph_from_ocr(single_document_ocr_data, image_width, image_height, k_neighbors=8):
   
    if not single_document_ocr_data:
        return None

    num_nodes = len(single_document_ocr_data)
    initial_node_features = []
    node_centroids = []
    ground_truth_labels = []

    for node_data in single_document_ocr_data:
     
        text = node_data.get('text', '')
        inputs = TOKENIZER(text, return_tensors="pt", truncation=True, max_length=32).to(DEVICE)
        with torch.no_grad():
            outputs = BERT_MODEL(**inputs)
        text_feature = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

        
        points = np.array(list(node_data['points'].values()))
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        centroid = np.array([(x_min + x_max) / 2, (y_min + y_max) / 2])
        node_centroids.append(centroid)
        
        spatial_feature = np.array([
            x_min / image_width, y_min / image_height,
            x_max / image_width, y_max / image_height,
            (x_max - x_min) / image_width, (y_max - y_min) / image_height
        ])
        
        feature_vector = np.concatenate([text_feature, spatial_feature])
        initial_node_features.append(feature_vector)
        
        ground_truth_labels.append(LABEL_MAP[node_data['label']])

    
    node_centroids = np.array(node_centroids)
    dist_matrix = euclidean_distances(node_centroids)
    src_nodes, dst_nodes = [], []
    for i in range(num_nodes):
    
        num_actual_neighbors = min(k_neighbors, num_nodes - 1)
        if num_actual_neighbors <= 0: continue
        
        distances = dist_matrix[i, :]
        nearest_indices = np.argsort(distances)[1:num_actual_neighbors + 1]
        for neighbor_idx in nearest_indices:
            src_nodes.append(i)
            dst_nodes.append(neighbor_idx)

    
    dgl_graph = dgl.graph((torch.tensor(src_nodes), torch.tensor(dst_nodes)), num_nodes=num_nodes)
    dgl_graph = dgl.add_self_loop(dgl_graph)  
    
    graph = GraphData()
    graph.from_dgl(dgl_graph)
    graph.node_features['node_feat'] = torch.tensor(initial_node_features, dtype=torch.float32)
    graph.node_features['label'] = torch.tensor(ground_truth_labels, dtype=torch.long)
    
    return graph



class CNIExtractor(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, num_gat_heads=4):
        super(CNIExtractor, self).__init__()
        
     
        self.gnn_encoder = GAT(
            num_layers=2,
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=hidden_size,
            heads=[num_gat_heads, 1],
            direction_option='bi_sep',
            feat_drop=0.2,
            attn_drop=0.2,
            activation=F.elu,
            residual=True
        )

        
        gnn_output_size = hidden_size * 2 
        self.node_classifier = FeedForwardNN(
            input_size=gnn_output_size,
            num_class=num_classes,
            hidden_size=[hidden_size], 
            activation=nn.ReLU()
        )

    def forward(self, graph_data):
       
        graph_data = self.gnn_encoder(graph_data)
        
        
        graph_data = self.node_classifier(graph_data)
        
        return graph_data



def train_epoch(model, optimizer, loss_fn, train_graphs):
    model.train()
    total_loss = 0
    for graph in train_graphs:
        graph = graph.to(DEVICE)
        
        optimizer.zero_grad()
        
        
        output_graph = model(graph)
        logits = output_graph.node_features['logits']
        labels = output_graph.node_features['label']
        
        
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(train_graphs)

def evaluate(model, test_graphs):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for graph in test_graphs:
            graph = graph.to(DEVICE)
            output_graph = model(graph)
            
            logits = output_graph.node_features['logits']
            labels = output_graph.node_features['label'].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels)
            
    target_names = [INV_LABEL_MAP[i] for i in range(NUM_CLASSES)]
    report = classification_report(all_labels, all_preds, target_names=target_names)
    return report


def main():
    parser = argparse.ArgumentParser(description="Entraîner et tester un GNN pour l'extraction d'entités sur CNI.")
    parser.add_argument("--json_dir", required=True, help="Dossier contenant les fichiers JSON annotés.")
    parser.add_argument("--width", type=int, default=960, help="Largeur de l'image de référence.")
    parser.add_argument("--height", type=int, default=600, help="Hauteur de l'image de référence.")
    parser.add_argument("--epochs", type=int, default=30, help="Nombre d'époques d'entraînement.")
    parser.add_argument("--lr", type=float, default=0.001, help="Taux d'apprentissage (learning rate).")
    parser.add_argument("--hidden_size", type=int, default=128, help="Taille des couches cachées.")
    args = parser.parse_args()

    
    print("\nÉtape 1: Chargement et construction des graphes...")
    import os
    all_graphs = []
    json_files = [f for f in os.listdir(args.json_dir) if f.endswith('.json')]
    for filename in json_files:
        filepath = os.path.join(args.json_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            ocr_data = json.load(f)
        
        first_key = next(iter(ocr_data))
        list_of_tokens = ocr_data[first_key]
        
        graph = build_graph_from_ocr(list_of_tokens, args.width, args.height)
        if graph:
            all_graphs.append(graph)
    print(f"{len(all_graphs)} graphes ont été construits.")

    if not all_graphs:
        print("Aucun graphe n'a pu être construit. Vérifiez votre dossier de données.")
        return

    
    train_graphs, test_graphs = train_test_split(all_graphs, test_size=0.2, random_state=42)
    print(f"Taille de l'ensemble d'entraînement: {len(train_graphs)}")
    print(f"Taille de l'ensemble de test: {len(test_graphs)}")

    
    print("\nÉtape 2: Initialisation du modèle...")
   
    input_feature_size = train_graphs[0].node_features['node_feat'].shape[1]
    model = CNIExtractor(
        input_size=input_feature_size,
        hidden_size=args.hidden_size,
        num_classes=NUM_CLASSES
    ).to(DEVICE)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    print(model)

 
    print("\nÉtape 3: Début de l'entraînement...")
    for epoch in range(args.epochs):
        avg_loss = train_epoch(model, optimizer, loss_fn, train_graphs)
        print(f"Époque {epoch+1}/{args.epochs} - Perte moyenne: {avg_loss:.4f}")

  
    print("\nÉtape 4: Évaluation du modèle sur l'ensemble de test...")
    report = evaluate(model, test_graphs)
    print("Rapport de classification:")
    print(report)


    print("\nÉtape 5: Test d'inférence sur le premier graphe de test...")
    model.eval()
    with torch.no_grad():
        sample_graph = test_graphs[0]
        original_tokens = json.load(open(os.path.join(args.json_dir, json_files[0]), 'r'))[next(iter(json.load(open(os.path.join(args.json_dir, json_files[0]), 'r'))))]
        
        output_graph = model(sample_graph.to(DEVICE))
        logits = output_graph.node_features['logits']
        predictions = torch.argmax(logits, dim=1).cpu().numpy()
        
        print("Prédictions vs Vérité terrain :")
        for i in range(len(predictions)):
            original_text = original_tokens[i]['text']
            true_label = INV_LABEL_MAP[sample_graph.node_features['label'][i].item()]
            pred_label = INV_LABEL_MAP[predictions[i]]
            print(f"  - Texte: '{original_text[:20]}...' -> Prédit: {pred_label:<18} (Vrai: {true_label})")


if __name__ == "__main__":
    main()