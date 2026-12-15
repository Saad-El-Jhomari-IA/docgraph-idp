import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Ellipse
import numpy as np

def create_ocr_gnn_architecture():
    
    
   
    fig, ax = plt.subplots(1, 1, figsize=(16, 14))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 14)
    ax.axis('off')
    
    
    colors = {
        'input': '#E8F5E8',          
        'embedding': '#E3F2FD',      
        'feature': '#FFF3E0',        
        'graph': '#F3E5F5',          
        'gnn': '#FFEBEE',            
        'classifier': '#E0F2F1',     
        'output': '#FCE4EC',         
        'border': '#424242',         
        'text': '#212121',           
        'arrow': '#1976D2',          
        'dimension': '#666666'       
    }
    
    
    ax.text(8, 13.5, 'Architecture Fonctionnelle du Modèle OcrGNN', 
            fontsize=18, fontweight='bold', ha='center', color=colors['text'])
    ax.text(8, 13.1, 'De la vectorisation des nœuds à la prédiction des logits', 
            fontsize=12, ha='center', color=colors['text'], style='italic')
    
    
    input_y = 11.5
    
    
    token_box = FancyBboxPatch((1, input_y), 2.5, 0.8, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['input'], 
                               edgecolor=colors['border'], linewidth=2)
    ax.add_patch(token_box)
    ax.text(2.25, input_y + 0.5, 'Token IDs', fontsize=12, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    ax.text(2.25, input_y + 0.2, '[N]', fontsize=10, 
            ha='center', va='center', color=colors['dimension'])
    
    
    geo_box = FancyBboxPatch((4.5, input_y), 2.5, 0.8, 
                             boxstyle="round,pad=0.1", 
                             facecolor=colors['input'], 
                             edgecolor=colors['border'], linewidth=2)
    ax.add_patch(geo_box)
    ax.text(5.75, input_y + 0.5, 'Geometry Features', fontsize=12, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    ax.text(5.75, input_y + 0.2, '[N, 4]', fontsize=10, 
            ha='center', va='center', color=colors['dimension'])
    
    
    raw_box = FancyBboxPatch((8, input_y), 2.5, 0.8, 
                             boxstyle="round,pad=0.1", 
                             facecolor=colors['input'], 
                             edgecolor=colors['border'], linewidth=2)
    ax.add_patch(raw_box)
    ax.text(9.25, input_y + 0.5, 'Raw Text', fontsize=12, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    ax.text(9.25, input_y + 0.2, 'List[str]', fontsize=10, 
            ha='center', va='center', color=colors['dimension'])
    
   
    graph_struct_box = FancyBboxPatch((11.5, input_y), 2.5, 0.8, 
                                      boxstyle="round,pad=0.1", 
                                      facecolor=colors['input'], 
                                      edgecolor=colors['border'], linewidth=2)
    ax.add_patch(graph_struct_box)
    ax.text(12.75, input_y + 0.5, 'Graph Structure', fontsize=12, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    ax.text(12.75, input_y + 0.2, 'k-NN Spatial', fontsize=10, 
            ha='center', va='center', color=colors['dimension'])
    
    
    embedding_y = 10
    
    
    embed_box = FancyBboxPatch((1, embedding_y), 3, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['embedding'], 
                               edgecolor=colors['border'], linewidth=2)
    ax.add_patch(embed_box)
    ax.text(2.5, embedding_y + 0.7, 'Text Embedding', fontsize=12, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    ax.text(2.5, embedding_y + 0.4, 'nn.Embedding', fontsize=10, 
            ha='center', va='center', color=colors['text'], style='italic')
    ax.text(2.5, embedding_y + 0.1, '[N, 256]', fontsize=10, 
            ha='center', va='center', color=colors['dimension'])
    
    
    enhanced_box = FancyBboxPatch((8, embedding_y), 3, 1, 
                                  boxstyle="round,pad=0.1", 
                                  facecolor=colors['feature'], 
                                  edgecolor=colors['border'], linewidth=2)
    ax.add_patch(enhanced_box)
    ax.text(9.5, embedding_y + 0.7, 'Enhanced Features', fontsize=12, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    ax.text(9.5, embedding_y + 0.4, 'Pattern Extraction', fontsize=10, 
            ha='center', va='center', color=colors['text'], style='italic')
    ax.text(9.5, embedding_y + 0.1, '[N, 16]', fontsize=10, 
            ha='center', va='center', color=colors['dimension'])
    
    
    concat_y = 8.5
    
    concat_box = FancyBboxPatch((4, concat_y), 4, 1, 
                                boxstyle="round,pad=0.1", 
                                facecolor=colors['feature'], 
                                edgecolor=colors['border'], linewidth=2)
    ax.add_patch(concat_box)
    ax.text(6, concat_y + 0.7, 'Feature Concatenation', fontsize=12, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    ax.text(6, concat_y + 0.4, 'torch.cat([text, geo, enhanced])', fontsize=10, 
            ha='center', va='center', color=colors['text'], style='italic')
    ax.text(6, concat_y + 0.1, '[N, 276]', fontsize=10, 
            ha='center', va='center', color=colors['dimension'])
    
    
    graph_y = 7
    
    graph_box = FancyBboxPatch((4, graph_y), 4, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['graph'], 
                               edgecolor=colors['border'], linewidth=2)
    ax.add_patch(graph_box)
    ax.text(6, graph_y + 0.7, 'Graph Construction', fontsize=12, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    ax.text(6, graph_y + 0.4, 'SpatialGraphConstruction(k=4)', fontsize=10, 
            ha='center', va='center', color=colors['text'], style='italic')
    ax.text(6, graph_y + 0.1, 'GraphData + Self-loops', fontsize=10, 
            ha='center', va='center', color=colors['dimension'])
    
    
    gnn_y = 5.5
    
    
    gnn_main_box = FancyBboxPatch((2, gnn_y-0.5), 8, 2, 
                                  boxstyle="round,pad=0.15", 
                                  facecolor=colors['gnn'], 
                                  edgecolor=colors['border'], linewidth=2)
    ax.add_patch(gnn_main_box)
    
    ax.text(6, gnn_y + 1.2, 'GNN Encoder', fontsize=14, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    
    
    gnn_models = [
        ('GAT', 'Graph Attention\n8 heads, 2 layers', '[N, 256]'),
        ('GCN', 'Graph Convolution\n2 layers', '[N, 256]'),
        ('GraphSAGE', 'Sampling & Aggregating\nmean aggregator', '[N, 256]'),
        ('GGNN', 'Gated Graph NN\n2 time steps', '[N, 256]')
    ]
    
    for i, (name, desc, dim) in enumerate(gnn_models):
        x_pos = 2.5 + i * 1.8
        model_box = Rectangle((x_pos-0.6, gnn_y-0.2), 1.2, 1.2, 
                             facecolor='white', edgecolor=colors['border'], linewidth=1)
        ax.add_patch(model_box)
        ax.text(x_pos, gnn_y + 0.6, name, fontsize=10, fontweight='bold', 
                ha='center', va='center', color=colors['text'])
        ax.text(x_pos, gnn_y + 0.2, desc, fontsize=8, 
                ha='center', va='center', color=colors['text'])
        ax.text(x_pos, gnn_y - 0.1, dim, fontsize=8, 
                ha='center', va='center', color=colors['dimension'])
    
    
    gat_highlight = Rectangle((1.9, gnn_y-0.2), 1.2, 1.2, 
                             facecolor='none', edgecolor=colors['arrow'], linewidth=3)
    ax.add_patch(gat_highlight)
    ax.text(2.5, gnn_y - 0.4, 'Principal', fontsize=8, fontweight='bold',
            ha='center', va='center', color=colors['arrow'])
    
    
    class_y = 3.5
    
    class_box = FancyBboxPatch((4, class_y), 4, 1.2, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['classifier'], 
                               edgecolor=colors['border'], linewidth=2)
    ax.add_patch(class_box)
    ax.text(6, class_y + 0.8, 'Node Classifier', fontsize=12, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    ax.text(6, class_y + 0.5, 'BiLSTMFeedForwardNN', fontsize=10, 
            ha='center', va='center', color=colors['text'], style='italic')
    ax.text(6, class_y + 0.2, 'input: [N, 512] → hidden: [N, 256]', fontsize=9, 
            ha='center', va='center', color=colors['text'])
    ax.text(6, class_y - 0.1, 'Dropout: 0.5', fontsize=9, 
            ha='center', va='center', color=colors['dimension'])
    
    
    output_y = 1.8
    
    output_box = FancyBboxPatch((4, output_y), 4, 1, 
                                boxstyle="round,pad=0.1", 
                                facecolor=colors['output'], 
                                edgecolor=colors['border'], linewidth=2)
    ax.add_patch(output_box)
    ax.text(6, output_y + 0.7, 'Output Logits', fontsize=12, fontweight='bold', 
            ha='center', va='center', color=colors['text'])
    ax.text(6, output_y + 0.4, '[N, 7] - 7 classes', fontsize=10, 
            ha='center', va='center', color=colors['text'])
    ax.text(6, output_y + 0.1, 'Prenom, Nom, Date_naissance, Date_expiration, CIN, Ville, Autre', 
            fontsize=8, ha='center', va='center', color=colors['dimension'])
    
    
    
    arrow1 = FancyArrowPatch((2.25, input_y), (2.5, embedding_y + 1),
                             arrowstyle='->', mutation_scale=15, 
                             color=colors['arrow'], linewidth=2)
    ax.add_patch(arrow1)
    
    arrow2 = FancyArrowPatch((5.75, input_y), (6, concat_y + 1),
                             arrowstyle='->', mutation_scale=15, 
                             color=colors['arrow'], linewidth=2)
    ax.add_patch(arrow2)
    
    arrow3 = FancyArrowPatch((9.25, input_y), (9.5, embedding_y + 1),
                             arrowstyle='->', mutation_scale=15, 
                             color=colors['arrow'], linewidth=2)
    ax.add_patch(arrow3)
    
    
    arrow4 = FancyArrowPatch((2.5, embedding_y), (5, concat_y + 0.5),
                             arrowstyle='->', mutation_scale=15, 
                             color=colors['arrow'], linewidth=2,
                             connectionstyle="arc3,rad=0.2")
    ax.add_patch(arrow4)
    
    arrow5 = FancyArrowPatch((9.5, embedding_y), (7, concat_y + 0.5),
                             arrowstyle='->', mutation_scale=15, 
                             color=colors['arrow'], linewidth=2,
                             connectionstyle="arc3,rad=-0.2")
    ax.add_patch(arrow5)
    
    
    arrow6 = FancyArrowPatch((6, concat_y), (6, graph_y + 1),
                             arrowstyle='->', mutation_scale=20, 
                             color=colors['arrow'], linewidth=3)
    ax.add_patch(arrow6)
    
    arrow7 = FancyArrowPatch((6, graph_y), (6, gnn_y + 1.5),
                             arrowstyle='->', mutation_scale=20, 
                             color=colors['arrow'], linewidth=3)
    ax.add_patch(arrow7)
    
    arrow8 = FancyArrowPatch((6, gnn_y - 0.5), (6, class_y + 1.2),
                             arrowstyle='->', mutation_scale=20, 
                             color=colors['arrow'], linewidth=3)
    ax.add_patch(arrow8)
    
    arrow9 = FancyArrowPatch((6, class_y), (6, output_y + 1),
                             arrowstyle='->', mutation_scale=20, 
                             color=colors['arrow'], linewidth=3)
    ax.add_patch(arrow9)
    
    
    ax.text(12, 9, 'Dimensions des Tenseurs:', fontsize=11, fontweight='bold', color=colors['text'])
    dimensions_info = [
        'N = Nombre de nœuds (tokens OCR)',
        'Text embedding: 256 dims',
        'Geometry features: 4 dims (cx, cy, w, h)',
        'Enhanced features: 16 dims',
        'GNN hidden: 128 dims',
        'GNN output: 256 dims (bi-directional)',
        'Classes: 7 (classification finale)'
    ]
    
    for i, info in enumerate(dimensions_info):
        ax.text(12, 8.7 - i*0.2, f'• {info}', fontsize=9, color=colors['text'])
    
    
    ax.text(12, 6.5, 'Paramètres Clés:', fontsize=11, fontweight='bold', color=colors['text'])
    params_info = [
        'k-NN: k=4 voisins spatiaux',
        'GAT: 8 têtes d\'attention',
        'Dropout: 0.5 (classification)',
        'Optimiseur: Adam (lr=0.0001)',
        'Perte: CrossEntropyLoss pondérée'
    ]
    
    for i, param in enumerate(params_info):
        ax.text(12, 6.2 - i*0.2, f'• {param}', fontsize=9, color=colors['text'])
    
    
    perf_box = FancyBboxPatch((0.5, 0.3), 11, 0.8, 
                              boxstyle="round,pad=0.1", 
                              facecolor='#E8F5E8', 
                              edgecolor='#4CAF50', linewidth=2)
    ax.add_patch(perf_box)
    
    ax.text(6, 0.9, '📊 Performance du Modèle', fontsize=12, fontweight='bold', 
            ha='center', color='#2E7D32')
    ax.text(6, 0.5, 'F1-Score: 97.93% • Accuracy: 97.85% • Convergence: 15 époques • Architecture optimale: GAT', 
            fontsize=10, ha='center', color=colors['text'])
    
    plt.tight_layout()
    plt.savefig('Figure_A_2_OcrGNN_Architecture.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.savefig('Figure_A_2_OcrGNN_Architecture.pdf', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    
    print("✅ Figure A.2 générée avec succès !")
    print("📁 Fichiers créés:")
    print("   - Figure_A_2_OcrGNN_Architecture.png")
    print("   - Figure_A_2_OcrGNN_Architecture.pdf")
    
    plt.show()

def create_detailed_gnn_flow():
    """Crée un diagramme détaillé du flux GNN uniquement"""
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
   
    ax.text(7, 7.5, 'Détail : Flux d\'Information dans les Couches GNN', 
            fontsize=16, fontweight='bold', ha='center')
    
    
    input_box = FancyBboxPatch((1, 6), 2, 1, boxstyle="round,pad=0.1", 
                               facecolor='#E3F2FD', edgecolor='black', linewidth=2)
    ax.add_patch(input_box)
    ax.text(2, 6.5, 'Node Features\n[N, 276]', fontsize=10, fontweight='bold', ha='center')
    
    
    gat1_box = FancyBboxPatch((4.5, 6), 2, 1, boxstyle="round,pad=0.1", 
                              facecolor='#FFEBEE', edgecolor='black', linewidth=2)
    ax.add_patch(gat1_box)
    ax.text(5.5, 6.5, 'GAT Layer 1\n[N, 128/8, 8]', fontsize=10, fontweight='bold', ha='center')
    
    
    gat2_box = FancyBboxPatch((8, 6), 2, 1, boxstyle="round,pad=0.1", 
                              facecolor='#FFEBEE', edgecolor='black', linewidth=2)
    ax.add_patch(gat2_box)
    ax.text(9, 6.5, 'GAT Layer 2\n[N, 256, 1]', fontsize=10, fontweight='bold', ha='center')
    
    
    bi_box = FancyBboxPatch((11.5, 6), 2, 1, boxstyle="round,pad=0.1", 
                            facecolor='#F3E5F5', edgecolor='black', linewidth=2)
    ax.add_patch(bi_box)
    ax.text(12.5, 6.5, 'Bi-directional\n[N, 512]', fontsize=10, fontweight='bold', ha='center')
    
    
    for x_start, x_end in [(3, 4.5), (6.5, 8), (10, 11.5)]:
        arrow = FancyArrowPatch((x_start, 6.5), (x_end, 6.5),
                               arrowstyle='->', mutation_scale=20, 
                               color='#1976D2', linewidth=2)
        ax.add_patch(arrow)
    
    
    ax.text(7, 4.5, 'Mécanisme d\'Attention GAT:', fontsize=12, fontweight='bold', ha='center')
    
    
    formulas = [
        'e_ij = LeakyReLU(a^T [W h_i || W h_j])',
        'α_ij = softmax_j(e_ij)',
        'h\'_i = σ(∑_j α_ij W h_j)'
    ]
    
    for i, formula in enumerate(formulas):
        ax.text(7, 4 - i*0.4, formula, fontsize=10, ha='center', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='#F5F5F5'))
    
   
    ax.text(2, 5.2, 'Self-loops ajoutés\npour stabilité', fontsize=9, ha='center', 
            style='italic', color='#666')
    
    plt.tight_layout()
    plt.savefig('Figure_A_2_GNN_Detail.png', dpi=300, bbox_inches='tight')
    print(" Détail GNN généré: Figure_A_2_GNN_Detail.png")
    plt.show()

if __name__ == "__main__":
    print(" Génération de la Figure A.2 - Architecture OcrGNN...")
    print("=" * 60)
    
    
    create_ocr_gnn_architecture()
    
    print("\n" + "="*60)
    
   
    create_detailed_gnn_flow()
    
    print("\n Utilisation:")
    print("- Figure_A_2_OcrGNN_Architecture.png : Architecture complète")
    print("- Figure_A_2_GNN_Detail.png : Détail des couches GNN")
    print("- Versions PDF disponibles pour LaTeX")