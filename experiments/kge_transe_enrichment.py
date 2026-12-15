import json
import torch
import numpy as np
from tqdm import tqdm
import argparse
import os
import sys

from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer



def build_spatial_graph(tokens, k=3):
    
    if len(tokens) <= k:
        return []

    centers = np.array([
        [
            sum(p[0] for p in token['points'].values()) / 4,
            sum(p[1] for p in token['points'].values()) / 4
        ] for token in tokens
    ])
    
    adj_matrix = kneighbors_graph(centers, n_neighbors=k, mode='connectivity', include_self=False)
    
    triples = []
    rows, cols = adj_matrix.nonzero()
    for i, j in zip(rows, cols):
        triples.append((tokens[i]['text'], 'spatial_neighbor', tokens[j]['text']))
    return triples

def build_semantic_graph(tokens, sentence_model, threshold=0.7):
    
    if not tokens:
        return []
        
    texts = [token['text'] for token in tokens]
    embeddings = sentence_model.encode(texts, show_progress_bar=False)
    sim_matrix = cosine_similarity(embeddings)
    
    triples = []
    n = len(tokens)
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i, j] > threshold:
                triples.append((texts[i], 'semantic_similar', texts[j]))
    return triples



def generate_kge_embeddings(all_triples, embedding_size):
    
    if not all_triples:
        print("Avertissement : Aucun triplet n'a été généré. Impossible d'entraîner le modèle KGE.")
        return {}

    tf = TriplesFactory.from_labeled_triples(np.array(all_triples))
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Utilisation du device : {device} pour l'entraînement PyKEEN")
    
    result = pipeline(
        training=tf,
        model='TransE',
        epochs=50,
        embedding_dim=embedding_size,
        random_seed=42,
        device=device,
    )
    
    entity_embeddings = result.model.entity_representations[0]().detach().cpu().numpy()
    id_to_entity = {v: k for k, v in result.training.entity_to_id.items()}
    
    return {id_to_entity[i]: entity_embeddings[i] for i in range(len(id_to_entity))}



def main(args):
   
    
    if not os.path.exists(args.input_file):
        print(f"Erreur : Le fichier d'entrée '{args.input_file}' n'a pas été trouvé.")
        sys.exit(1)

    
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, 'annotated_ocr_results_with_kge_embeddings.json')


    print(f"Chargement des données depuis : {args.input_file}")
    with open(args.input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print("Chargement du modèle SentenceTransformer (distiluse-base-multilingual-cased-v1)...")
    sentence_model = SentenceTransformer('distiluse-base-multilingual-cased-v1')
    print("Modèle chargé.")

    
    all_triples = []
    for image_id, tokens in tqdm(data.items(), desc="Construction des graphes de connaissance"):
        all_triples.extend(build_spatial_graph(tokens))
        all_triples.extend(build_semantic_graph(tokens, sentence_model))

    all_triples = list(set(all_triples)) 
    print(f"Nombre total de triplets uniques générés : {len(all_triples)}")

   
    embedding_dim = 512
    kge_embeddings = generate_kge_embeddings(all_triples, embedding_dim)

    if not kge_embeddings:
        print("Le processus s'arrête car aucun embedding n'a pu être généré.")
        return

    
    for image_id, tokens in tqdm(data.items(), desc="Assignation des embeddings KGE"):
        for token in tokens:
           
            token['embedding'] = kge_embeddings.get(token['text'], np.zeros(embedding_dim)).tolist()

   
    print(f"Sauvegarde des résultats dans : {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("Traitement terminé avec succès.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Génère des embeddings de graphes pour des données OCR.")
    parser.add_argument(
        '--input_file',
        type=str,
        required=True,
        help="Chemin vers le fichier JSON d'entrée contenant les résultats OCR annotés."
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help="Répertoire où le fichier JSON de sortie sera sauvegardé."
    )

    arguments = parser.parse_args()
    main(arguments)